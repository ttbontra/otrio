#!/usr/bin/env python3
"""
otrio_mcts_mysql_rnn.py

One file that includes ALL upgrades suggested:
1) Faster MCTS with:
   - Zobrist hashing
   - Transposition table (node reuse across the tree)
2) MySQL storage designed for training:
   - Stores FULL fixed-length policy vector (27) from MCTS visit counts
   - Stores full legal-move mask vector (27)
   - Stores per-move value target filled after game ends
3) Dataset exporter (MySQL -> .npz):
   - Exports per-move state vectors + policy targets + value targets + masks
4) PyTorch RNN training (GRU):
   - Trains policy/value head on sequences (games) with padding & masking

Dependencies:
  pip install mysql-connector-python numpy torch

Env vars for MySQL:
  MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE

Examples:
  # 1) init schema
  python otrio_mcts_mysql_rnn.py initdb

  # 2) generate self-play
  python otrio_mcts_mysql_rnn.py selfplay --games 500 --sims 400 --c_puct 1.4

  # 3) export dataset
  python otrio_mcts_mysql_rnn.py export --out otrio_dataset.npz

  # 4) train GRU
  python otrio_mcts_mysql_rnn.py train --data otrio_dataset.npz --epochs 10 --batch 64
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import random
import time
import uuid
from typing import Dict, List, Optional, Tuple

import mysql.connector
import numpy as np

# Optional torch import for training subcommand
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None
    nn = None
    F = None


# ============================================================
# OTRIO ENV
# ============================================================

SIZES = (0, 1, 2)  # small, medium, large
BOARD_N = 3
ACTION_SIZE = BOARD_N * BOARD_N * len(SIZES)  # 27

# lines as ordered coordinates (order matters for ascending/descending rule)
LINES = [
    # rows
    [(0, 0), (0, 1), (0, 2)],
    [(1, 0), (1, 1), (1, 2)],
    [(2, 0), (2, 1), (2, 2)],
    # cols
    [(0, 0), (1, 0), (2, 0)],
    [(0, 1), (1, 1), (2, 1)],
    [(0, 2), (1, 2), (2, 2)],
    # diags
    [(0, 0), (1, 1), (2, 2)],
    [(0, 2), (1, 1), (2, 0)],
]

Player = int  # 1 or 2
Move = Tuple[int, int, int]  # (r,c,s)


def move_to_index(mv: Move) -> int:
    r, c, s = mv
    return (r * BOARD_N + c) * len(SIZES) + s


def index_to_move(a: int) -> Move:
    cell, s = divmod(a, len(SIZES))
    r, c = divmod(cell, BOARD_N)
    return (r, c, s)


@dataclasses.dataclass
class OtrioState:
    """
    board[r][c][s] = 0 empty, 1 player1, 2 player2
    remaining[p][s] in {0..3}
    current_player in {1,2}
    """

    board: List[List[List[int]]]
    remaining: Dict[Player, List[int]]
    current_player: Player
    turn: int = 0

    @staticmethod
    def new() -> "OtrioState":
        board = [[[0 for _ in SIZES] for _ in range(BOARD_N)] for _ in range(BOARD_N)]
        remaining = {1: [3, 3, 3], 2: [3, 3, 3]}
        return OtrioState(board=board, remaining=remaining, current_player=1, turn=0)

    def clone(self) -> "OtrioState":
        return OtrioState(
            board=copy.deepcopy(self.board),
            remaining={1: self.remaining[1][:], 2: self.remaining[2][:]},
            current_player=self.current_player,
            turn=self.turn,
        )

    def legal_mask(self) -> np.ndarray:
        """Length-27 mask where 1=legal, 0=illegal."""
        mask = np.zeros(ACTION_SIZE, dtype=np.int8)
        p = self.current_player
        for a in range(ACTION_SIZE):
            r, c, s = index_to_move(a)
            if self.board[r][c][s] == 0 and self.remaining[p][s] > 0:
                mask[a] = 1
        return mask

    def legal_moves(self) -> List[Move]:
        mask = self.legal_mask()
        return [index_to_move(i) for i in np.where(mask == 1)[0].tolist()]

    def apply_move(self, mv: Move) -> None:
        r, c, s = mv
        p = self.current_player
        if self.board[r][c][s] != 0:
            raise ValueError("Illegal move: slot occupied")
        if self.remaining[p][s] <= 0:
            raise ValueError("Illegal move: no remaining ring of that size")
        self.board[r][c][s] = p
        self.remaining[p][s] -= 1
        self.turn += 1
        self.current_player = 2 if p == 1 else 1

    def terminal_result_code(self) -> Optional[int]:
        """
        Returns:
          +1 : player1 wins
          -1 : player2 wins
           0 : draw
          None: not terminal
        """
        w1 = self.check_win(1)
        w2 = self.check_win(2)
        if w1 and w2:
            return 0
        if w1:
            return +1
        if w2:
            return -1
        if self.legal_mask().sum() == 0:
            return 0
        return None

    def check_win(self, player: Player) -> bool:
        # Condition: "Otrio" in one cell (all 3 sizes in same cell)
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                if all(self.board[r][c][s] == player for s in SIZES):
                    return True

        # Condition: same size 3-in-a-row
        for s in SIZES:
            for line in LINES:
                if all(self.board[r][c][s] == player for (r, c) in line):
                    return True

        # Condition: line can be {0,1,2} (any order) OR ascending/descending in line order
        for line in LINES:
            choices = []
            for (r, c) in line:
                sizes_here = [s for s in SIZES if self.board[r][c][s] == player]
                if not sizes_here:
                    choices = []
                    break
                choices.append(sizes_here)
            if not choices:
                continue

            for s0 in choices[0]:
                for s1 in choices[1]:
                    for s2 in choices[2]:
                        trip = (s0, s1, s2)
                        if set(trip) == {0, 1, 2}:
                            return True
                        if trip == (0, 1, 2) or trip == (2, 1, 0):
                            return True

        return False

    def to_jsonable(self) -> dict:
        return {
            "board": self.board,
            "remaining": {"1": self.remaining[1], "2": self.remaining[2]},
            "current_player": self.current_player,
            "turn": self.turn,
        }

    def encode_state_vector(self) -> np.ndarray:
        """
        Vector encoding (float32):
          - board one-hot for both players across 27 slots -> 54 dims
          - remaining counts (p1 sizes 3 + p2 sizes 3) normalized by 3 -> 6 dims
          - current player indicator (p1=1, p2=0) -> 1 dim
        Total: 61 dims
        """
        v = np.zeros(54 + 6 + 1, dtype=np.float32)

        # board one-hot
        # index for slot: a=0..26; player channel: p1 -> offset 0, p2 -> offset 27
        for a in range(ACTION_SIZE):
            r, c, s = index_to_move(a)
            occ = self.board[r][c][s]
            if occ == 1:
                v[a] = 1.0
            elif occ == 2:
                v[27 + a] = 1.0

        # remaining
        rem = np.array(self.remaining[1] + self.remaining[2], dtype=np.float32) / 3.0
        v[54:60] = rem

        # current player indicator
        v[60] = 1.0 if self.current_player == 1 else 0.0
        return v

    def encode_compact(self) -> str:
        flat = []
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                for s in SIZES:
                    flat.append(str(self.board[r][c][s]))
        rem = f"{''.join(map(str, self.remaining[1]))}{''.join(map(str, self.remaining[2]))}"
        return "".join(flat) + "|" + rem + "|" + str(self.current_player)


# ============================================================
# ZOBRIST HASHING (board + remaining + current player)
# ============================================================

class Zobrist:
    """
    64-bit Zobrist for:
      - board slot (27) * occupant (3 values 0/1/2) -> we only XOR when occ in {1,2}
      - remaining counts: for each player(2)*size(3)*count(0..3)
      - current player (2)
    """
    def __init__(self, seed: int = 12345):
        rng = random.Random(seed)

        # board keys: [a][player-1] where player in {1,2}
        self.board_keys = [[rng.getrandbits(64) for _ in range(2)] for _ in range(ACTION_SIZE)]

        # remaining keys: [player-1][size][count 0..3]
        self.rem_keys = [[[rng.getrandbits(64) for _ in range(4)] for _ in range(3)] for _ in range(2)]

        # current player key for player2 (xor if current_player == 2)
        self.cur_p2_key = rng.getrandbits(64)

    def hash(self, st: OtrioState) -> int:
        h = 0
        # board
        for a in range(ACTION_SIZE):
            r, c, s = index_to_move(a)
            occ = st.board[r][c][s]
            if occ == 1:
                h ^= self.board_keys[a][0]
            elif occ == 2:
                h ^= self.board_keys[a][1]

        # remaining
        for p in (1, 2):
            pi = p - 1
            for s in SIZES:
                cnt = st.remaining[p][s]
                h ^= self.rem_keys[pi][s][cnt]

        # current player
        if st.current_player == 2:
            h ^= self.cur_p2_key

        return h & ((1 << 64) - 1)


# ============================================================
# MCTS WITH TRANSPOSITION TABLE
# ============================================================

@dataclasses.dataclass
class TTNode:
    """
    Node reused via transposition table keyed by hash.
    We store:
      N: visit count
      W: total value (from root_player perspective at time of search)
      children: dict[action_index -> child_hash]
      expanded: whether we've generated legal actions list
      legal_actions: cached list of legal action indices
    """
    N: int = 0
    W: float = 0.0
    children: Dict[int, int] = dataclasses.field(default_factory=dict)
    expanded: bool = False
    legal_actions: Optional[List[int]] = None

    def Q(self) -> float:
        return 0.0 if self.N == 0 else self.W / self.N


def rollout_random(st: OtrioState, root_player: Player) -> float:
    """
    Random playout. Returns value from root_player perspective: +1/-1/0
    """
    s = st.clone()
    while True:
        res = s.terminal_result_code()
        if res is not None:
            # res: +1 if p1 wins, -1 if p2 wins, 0 draw
            return float(res) if root_player == 1 else float(-res)

        mask = s.legal_mask()
        legal = np.where(mask == 1)[0]
        if legal.size == 0:
            return 0.0
        a = int(legal[random.randrange(legal.size)])
        s.apply_move(index_to_move(a))


def mcts_search(
    root_state: OtrioState,
    zob: Zobrist,
    tt: Dict[int, TTNode],
    sims: int = 300,
    c_puct: float = 1.4,
) -> Tuple[int, np.ndarray, float]:
    """
    Returns:
      best_action_index
      policy_visits (length 27 int32) from root children visits
      root_value Q estimate
    """

    root_player = root_state.current_player
    root_hash = zob.hash(root_state)
    if root_hash not in tt:
        tt[root_hash] = TTNode()

    def ensure_expanded(state: OtrioState, h: int) -> None:
        node = tt[h]
        if node.expanded:
            return
        mask = state.legal_mask()
        node.legal_actions = np.where(mask == 1)[0].astype(int).tolist()
        node.expanded = True

    def select_action(parent_node: TTNode) -> int:
        """
        UCT over already-created children.
        If a legal action has no child yet, expansion will happen there.
        """
        assert parent_node.legal_actions is not None
        best_a = -1
        best_score = -1e18
        logN = math.log(parent_node.N + 1.0)

        for a in parent_node.legal_actions:
            if a in parent_node.children:
                ch = tt[parent_node.children[a]]
                q = ch.Q()
                u = c_puct * math.sqrt(logN / (ch.N + 1e-9))
                score = q + u
            else:
                # encourage trying unseen actions
                score = 1e9 + random.random()

            if score > best_score:
                best_score = score
                best_a = a
        return best_a

    for _ in range(sims):
        path: List[int] = []         # hashes along path
        actions: List[int] = []      # actions taken along path
        states: List[OtrioState] = []  # states along path (for expansion)

        st = root_state.clone()
        h = root_hash

        # Selection + Expansion
        while True:
            path.append(h)
            states.append(st.clone())

            res = st.terminal_result_code()
            if res is not None:
                # terminal leaf
                value = float(res) if root_player == 1 else float(-res)
                break

            if h not in tt:
                tt[h] = TTNode()

            node = tt[h]
            ensure_expanded(st, h)

            # pick action (possibly unseen child)
            a = select_action(node)
            actions.append(a)

            # step state
            st.apply_move(index_to_move(a))
            h2 = zob.hash(st)

            # create child node if missing
            if a not in node.children:
                node.children[a] = h2
                if h2 not in tt:
                    tt[h2] = TTNode()
                # rollout from new leaf
                value = rollout_random(st, root_player=root_player)
                path.append(h2)
                break
            else:
                h = node.children[a]

        # Backprop (value is from root_player perspective)
        for hh in path:
            n = tt[hh]
            n.N += 1
            n.W += value

    # Build policy vector from root children visit counts
    root_node = tt[root_hash]
    ensure_expanded(root_state, root_hash)

    visits = np.zeros(ACTION_SIZE, dtype=np.int32)
    for a, ch_h in root_node.children.items():
        visits[a] = tt[ch_h].N

    # Choose best by visits; if no child visits (shouldn't happen), choose random legal
    if visits.sum() == 0:
        legal = root_node.legal_actions or root_state.legal_moves()
        if isinstance(legal[0], int):
            best_a = int(random.choice(legal))
        else:
            best_a = move_to_index(random.choice(legal))  # fallback
    else:
        best_a = int(np.argmax(visits))

    return best_a, visits, float(root_node.Q())


# ============================================================
# MYSQL SCHEMA + STORAGE
# ============================================================

CREATE_SQL = [
    """
    CREATE TABLE IF NOT EXISTS otrio.otrio_games (
      game_id        VARCHAR(36) PRIMARY KEY,
      created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      mcts_sims      INT NOT NULL,
      c_puct         DOUBLE NOT NULL,
      winner         INT NULL,      -- 1,2, or 0 draw
      result_code    INT NULL,      -- +1 p1 win, -1 p2 win, 0 draw
      moves          INT NULL
    ) ENGINE=InnoDB;
    """,
    """
    CREATE TABLE IF NOT EXISTS otrio.otrio_moves (
      id             BIGINT AUTO_INCREMENT PRIMARY KEY,
      game_id        VARCHAR(36) NOT NULL,
      turn_idx       INT NOT NULL,
      player         INT NOT NULL,           -- player who MADE the move
      zobrist_hash   BIGINT UNSIGNED NOT NULL,
      state_compact  VARCHAR(64) NOT NULL,
      state_json     JSON NOT NULL,
      state_vec      JSON NOT NULL,          -- float vector (len 61)
      legal_mask     JSON NOT NULL,          -- int mask (len 27)
      action_idx     INT NOT NULL,           -- 0..26
      move_json      JSON NOT NULL,          -- {r,c,s}
      policy_visits  JSON NOT NULL,          -- int visits (len 27)
      mcts_value     DOUBLE NOT NULL,        -- root Q estimate
      terminal_after TINYINT NOT NULL DEFAULT 0,
      target_value   DOUBLE NULL,            -- +1/-1/0 from mover perspective
      created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      INDEX idx_game_turn (game_id, turn_idx),
      INDEX idx_game_player (game_id, player),
      INDEX idx_hash (zobrist_hash),
      CONSTRAINT fk_moves_game
        FOREIGN KEY (game_id) REFERENCES otrio_games(game_id)
        ON DELETE CASCADE
    ) ENGINE=InnoDB;
    """,
]

INSERT_GAME_SQL = """
INSERT INTO otrio.otrio_games (game_id, mcts_sims, c_puct)
VALUES (%s, %s, %s);
"""

INSERT_MOVE_SQL = """
INSERT INTO otrio.otrio_moves
(game_id, turn_idx, player, zobrist_hash, state_compact, state_json, state_vec, legal_mask,
 action_idx, move_json, policy_visits, mcts_value, terminal_after)
VALUES
(%s, %s, %s, %s, %s, %s, %s, %s,
 %s, %s, %s, %s, %s);
"""

UPDATE_GAME_RESULT_SQL = """
UPDATE otrio.otrio_games
SET winner=%s, result_code=%s, moves=%s
WHERE game_id=%s;
"""

UPDATE_TARGET_SQL = """
UPDATE otrio.otrio_moves
SET target_value=%s
WHERE game_id=%s AND turn_idx=%s;
"""


def mysql_connect_from_env():
    host = os.getenv("MYSQL_HOST", "127.0.0.1")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    user = os.getenv("MYSQL_USER", "root")
    password = os.getenv("MYSQL_PASSWORD", "NewPassword")
    database = os.getenv("MYSQL_DATABASE", "otrio")

    return mysql.connector.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
        autocommit=False,
    )


def mysql_init_schema(conn) -> None:
    cur = conn.cursor()
    for stmt in CREATE_SQL:
        cur.execute(stmt)
    conn.commit()
    cur.close()


# ============================================================
# SELF-PLAY -> MYSQL
# ============================================================

def play_one_game(
    conn,
    sims: int,
    c_puct: float,
    zob: Zobrist,
    seed: Optional[int] = None,
) -> str:
    """
    Self-play game using MCTS for both players.
    Stores each move with:
      - state vector (61)
      - legal mask (27)
      - policy visits (27)
      - action chosen (0..26)
    Then fills target_value after result.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))

    game_id = str(uuid.uuid4())
    st = OtrioState.new()

    tt: Dict[int, TTNode] = {}  # per-game TT; can be global if you want cross-game reuse

    cur = conn.cursor()
    cur.execute(INSERT_GAME_SQL, (game_id, sims, float(c_puct)))

    move_records: List[Tuple[int, int]] = []  # (turn_idx, mover_player)

    while True:
        res = st.terminal_result_code()
        if res is not None:
            winner = 0 if res == 0 else (1 if res == 1 else 2)
            total_moves = st.turn

            cur.execute(UPDATE_GAME_RESULT_SQL, (winner, int(res), total_moves, game_id))

            # Update per-move targets from mover perspective
            for turn_idx, mover in move_records:
                if res == 0:
                    tv = 0.0
                else:
                    winner_player = 1 if res == 1 else 2
                    tv = 1.0 if mover == winner_player else -1.0
                cur.execute(UPDATE_TARGET_SQL, (tv, game_id, turn_idx))

            conn.commit()
            cur.close()
            return game_id

        # record state BEFORE the move
        mover = st.current_player
        st_before = st.clone()
        h = zob.hash(st_before)

        legal_mask = st_before.legal_mask().astype(int)
        state_vec = st_before.encode_state_vector()

        # MCTS search
        best_a, visits, root_q = mcts_search(
            root_state=st_before,
            zob=zob,
            tt=tt,
            sims=sims,
            c_puct=c_puct,
        )

        mv = index_to_move(best_a)
        st.apply_move(mv)
        terminal_after = 1 if (st.terminal_result_code() is not None) else 0

        turn_idx = st_before.turn
        move_records.append((turn_idx, mover))

        cur.execute(
            INSERT_MOVE_SQL,
            (
                game_id,
                turn_idx,
                mover,
                int(h),
                st_before.encode_compact(),
                json.dumps(st_before.to_jsonable()),
                json.dumps(state_vec.tolist()),
                json.dumps(legal_mask.tolist()),
                int(best_a),
                json.dumps({"r": mv[0], "c": mv[1], "s": mv[2]}),
                json.dumps(visits.tolist()),
                float(root_q),
                int(terminal_after),
            ),
        )


def run_selfplay(conn, games: int, sims: int, c_puct: float, seed: Optional[int] = None) -> None:
    zob = Zobrist(seed=12345)
    start = time.time()
    for i in range(games):
        gid = play_one_game(conn, sims=sims, c_puct=c_puct, zob=zob, seed=(None if seed is None else seed + i))
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - start
            print(f"[{i+1}/{games}] saved game_id={gid} elapsed={elapsed:.1f}s")


# ============================================================
# EXPORTER (MYSQL -> NPZ)
# ============================================================

def export_dataset(conn, out_path: str, limit_games: Optional[int] = None) -> None:
    """
    Exports to NPZ as sequences per game:
      X: float32 [num_games, max_T, 61]
      PI: float32 [num_games, max_T, 27]   (normalized visit counts)
      V: float32 [num_games, max_T]        (target_value per move, padded)
      M: float32 [num_games, max_T, 27]    (legal mask)
      L: int32   [num_games]               (length per game)
    """
    cur = conn.cursor(dictionary=True)

    # Get game IDs (most recent first is usually fine)
    q_games = "SELECT game_id FROM otrio.otrio_games ORDER BY created_at DESC"
    if limit_games is not None:
        q_games += f" LIMIT {int(limit_games)}"
    cur.execute(q_games)
    game_ids = [row["game_id"] for row in cur.fetchall()]
    if not game_ids:
        raise RuntimeError("No games found in otrio_games")

    sequences = []
    max_len = 0

    for gid in game_ids:
        cur.execute(
            """
            SELECT turn_idx, state_vec, policy_visits, legal_mask, target_value
            FROM otrio_moves
            WHERE game_id=%s
            ORDER BY turn_idx ASC
            """,
            (gid,),
        )
        rows = cur.fetchall()
        if not rows:
            continue

        X = []
        PI = []
        M = []
        V = []

        for r in rows:
            state_vec = np.array(json.loads(r["state_vec"]), dtype=np.float32)
            visits = np.array(json.loads(r["policy_visits"]), dtype=np.float32)
            mask = np.array(json.loads(r["legal_mask"]), dtype=np.float32)
            tv = r["target_value"]
            if tv is None:
                # should not happen if targets were updated; skip move if missing
                continue
            tv = float(tv)

            # normalize visits to probability distribution over legal moves
            # keep zeros for illegal
            visits = visits * mask
            s = visits.sum()
            if s > 0:
                pi = visits / s
            else:
                # if no visits recorded (rare), fallback to uniform over legal
                legal = mask.sum()
                pi = (mask / legal) if legal > 0 else mask

            X.append(state_vec)
            PI.append(pi.astype(np.float32))
            M.append(mask.astype(np.float32))
            V.append(np.float32(tv))

        if not X:
            continue

        X = np.stack(X, axis=0)
        PI = np.stack(PI, axis=0)
        M = np.stack(M, axis=0)
        V = np.array(V, dtype=np.float32)

        max_len = max(max_len, X.shape[0])
        sequences.append((X, PI, V, M))

    cur.close()

    if not sequences:
        raise RuntimeError("No move sequences collected for export")

    num_games = len(sequences)
    X_out = np.zeros((num_games, max_len, 61), dtype=np.float32)
    PI_out = np.zeros((num_games, max_len, 27), dtype=np.float32)
    V_out = np.zeros((num_games, max_len), dtype=np.float32)
    M_out = np.zeros((num_games, max_len, 27), dtype=np.float32)
    L_out = np.zeros((num_games,), dtype=np.int32)

    for i, (X, PI, V, M) in enumerate(sequences):
        T = X.shape[0]
        X_out[i, :T] = X
        PI_out[i, :T] = PI
        V_out[i, :T] = V
        M_out[i, :T] = M
        L_out[i] = T

    np.savez_compressed(out_path, X=X_out, PI=PI_out, V=V_out, M=M_out, L=L_out)
    print(f"Exported {num_games} games to: {out_path}")
    print(f"Max sequence length: {max_len}")


# ============================================================
# RNN MODEL + TRAINING (PyTorch)
# ============================================================

class GRUPolicyValue(nn.Module):
    def __init__(self, input_dim: int = 61, hidden: int = 128, layers: int = 2, action_size: int = 27):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True)
        self.policy = nn.Linear(hidden, action_size)
        self.value = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        # x: [B,T,D]
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)  # [B,T,H]
        logits = self.policy(out)  # [B,T,A]
        value = torch.tanh(self.value(out)).squeeze(-1)  # [B,T]
        return logits, value


def train_rnn(npz_path: str, epochs: int, batch: int, lr: float, hidden: int, layers: int, device: str):
    if torch is None:
        raise RuntimeError("PyTorch not installed. Run: pip install torch")

    data = np.load(npz_path)
    X = data["X"]     # [G,T,61]
    PI = data["PI"]   # [G,T,27]
    V = data["V"]     # [G,T]
    M = data["M"]     # [G,T,27]
    L = data["L"]     # [G]

    G, T, D = X.shape
    print(f"Loaded dataset: games={G}, max_T={T}, dim={D}")

    # Convert to torch
    X_t = torch.from_numpy(X).to(torch.float32)
    PI_t = torch.from_numpy(PI).to(torch.float32)
    V_t = torch.from_numpy(V).to(torch.float32)
    M_t = torch.from_numpy(M).to(torch.float32)
    L_t = torch.from_numpy(L).to(torch.int64)

    dev = torch.device(device)
    model = GRUPolicyValue(input_dim=61, hidden=hidden, layers=layers, action_size=27).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    # Simple shuffle indices
    idx = np.arange(G)

    def make_batch(idxs: np.ndarray):
        xb = X_t[idxs].to(dev)
        pib = PI_t[idxs].to(dev)
        vb = V_t[idxs].to(dev)
        mb = M_t[idxs].to(dev)
        lb = L_t[idxs].to(dev)
        return xb, pib, vb, mb, lb

    for ep in range(1, epochs + 1):
        np.random.shuffle(idx)
        model.train()
        ep_loss = 0.0
        ep_pol = 0.0
        ep_val = 0.0
        steps = 0

        for start in range(0, G, batch):
            bidx = idx[start : start + batch]
            xb, pib, vb, mb, lb = make_batch(bidx)

            # forward
            logits, vhat = model(xb, lb)

            # Build padding mask [B,T] where True means valid timestep
            B = xb.shape[0]
            t_idx = torch.arange(logits.shape[1], device=dev).unsqueeze(0).expand(B, -1)
            valid = t_idx < lb.unsqueeze(1)  # [B,T]

            # Mask illegal moves in logits by subtracting big number
            # logits_illegal -> very negative, so softmax ignores
            logits = logits + (mb - 1.0) * 1e9  # mb is 1 legal, 0 illegal

            # Policy loss: cross entropy with soft targets pi
            # CE(p, q) = -sum p * log softmax(q)
            logp = F.log_softmax(logits, dim=-1)
            pol_loss_all = -(pib * logp).sum(dim=-1)  # [B,T]
            pol_loss = pol_loss_all[valid].mean()

            # Value loss (MSE)
            val_loss_all = (vhat - vb) ** 2  # [B,T]
            val_loss = val_loss_all[valid].mean()

            loss = pol_loss + val_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_loss += float(loss.detach().cpu())
            ep_pol += float(pol_loss.detach().cpu())
            ep_val += float(val_loss.detach().cpu())
            steps += 1

        print(f"Epoch {ep:02d} | loss={ep_loss/steps:.4f} | policy={ep_pol/steps:.4f} | value={ep_val/steps:.4f}")

    # Save model
    out = os.path.splitext(npz_path)[0] + f"_gru_h{hidden}_l{layers}.pt"
    torch.save(model.state_dict(), out)
    print(f"Saved model weights: {out}")


# ============================================================
# CLI
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub_init = sub.add_parser("initdb", help="Create/upgrade MySQL tables")

    sub_self = sub.add_parser("selfplay", help="Generate self-play games with MCTS and store in MySQL")
    sub_self.add_argument("--games", type=int, default=100)
    sub_self.add_argument("--sims", type=int, default=300)
    sub_self.add_argument("--c_puct", type=float, default=1.4)
    sub_self.add_argument("--seed", type=int, default=None)

    sub_exp = sub.add_parser("export", help="Export dataset from MySQL to NPZ (sequences per game)")
    sub_exp.add_argument("--out", type=str, default="otrio_dataset.npz")
    sub_exp.add_argument("--limit_games", type=int, default=None)

    sub_train = sub.add_parser("train", help="Train GRU policy/value model on exported NPZ")
    sub_train.add_argument("--data", type=str, default="otrio_dataset.npz")
    sub_train.add_argument("--epochs", type=int, default=10)
    sub_train.add_argument("--batch", type=int, default=64)
    sub_train.add_argument("--lr", type=float, default=3e-4)
    sub_train.add_argument("--hidden", type=int, default=128)
    sub_train.add_argument("--layers", type=int, default=2)
    sub_train.add_argument("--device", type=str, default="cuda" if (torch and torch.cuda.is_available()) else "cpu")

    args = ap.parse_args()

    if args.cmd in ("initdb", "selfplay", "export"):
        conn = mysql_connect_from_env()
        try:
            if args.cmd == "initdb":
                mysql_init_schema(conn)
                print("Schema created/verified.")
                return

            mysql_init_schema(conn)

            if args.cmd == "selfplay":
                run_selfplay(conn, games=args.games, sims=args.sims, c_puct=args.c_puct, seed=args.seed)
                return

            if args.cmd == "export":
                export_dataset(conn, out_path=args.out, limit_games=args.limit_games)
                return
        finally:
            conn.close()

    if args.cmd == "train":
        train_rnn(
            npz_path=args.data,
            epochs=args.epochs,
            batch=args.batch,
            lr=args.lr,
            hidden=args.hidden,
            layers=args.layers,
            device=args.device,
        )
        return


if __name__ == "__main__":
    main()
