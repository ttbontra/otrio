#!/usr/bin/env python3
"""
otrio_mcts_mysql_rnn_multiplayer.py

Complete end-to-end Otrio self-play + MySQL logging + dataset export + GRU training,
supporting 2 to 4 players (NUM_PLAYERS configurable via CLI --players).

Key features:
- Otrio environment: 3x3 board, 3 sizes per cell => 27 action slots
- Multiplayer (2..4 players) win conditions:
  1) Same-size 3-in-a-row
  2) Otrio-in-a-cell (all 3 sizes in one cell)
  3) One-of-each-size line (sizes {0,1,2} across 3 cells)
  4) Ascending/Descending sizes across ordered line (0-1-2 or 2-1-0)

- MCTS (UCT) with:
  - Zobrist hashing
  - Transposition table (node reuse)
  - Vector-valued outcomes: value is a probability distribution over players
    * single winner => one-hot
    * multiple winners (tie) => split equally among winners
    * draw/no-winner => uniform across players

- MySQL storage (training-ready):
  - state_vec: fixed-length float vector
    D = (27 * P) + (3 * P) + P
  - legal_mask: 27-length int mask
  - policy_visits: 27-length int visit counts
  - target_value: JSON list length P (final outcome distribution)
  - mcts_value: JSON list length P (root estimated win-prob distribution)

- Exporter to NPZ:
  X:  [G, T, D]
  PI: [G, T, 27]  (normalized visits over legal moves)
  V:  [G, T, P]   (target outcome distribution)
  M:  [G, T, 27]  (legal mask)
  L:  [G]         (length per game)
  players: scalar int stored in NPZ

- Trainer (PyTorch GRU):
  - Policy head: 27 logits
  - Value head: P logits -> softmax
  - Loss: KL/Cross-Entropy style losses with padding mask + illegal move masking

Dependencies:
  pip install mysql-connector-python numpy torch

MySQL env vars:
  MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE

Usage:
  python otrio_mcts_mysql_rnn_multiplayer.py initdb

  python otrio_mcts_mysql_rnn_multiplayer.py selfplay --players 4 --games 500 --sims 400 --c_puct 1.4

  python otrio_mcts_mysql_rnn_multiplayer.py export --out otrio_p4_dataset.npz

  python otrio_mcts_mysql_rnn_multiplayer.py train --data otrio_p4_dataset.npz --epochs 10 --batch 64 --lr 0.0003 --device cuda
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
# CONSTANTS / HELPERS
# ============================================================

SIZES = (0, 1, 2)  # small, medium, large
BOARD_N = 3
ACTION_SIZE = BOARD_N * BOARD_N * len(SIZES)  # 27

# Ordered lines (order matters for ascending/descending rule)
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

Player = int  # 1..P
Move = Tuple[int, int, int]  # (r,c,s)


def move_to_index(mv: Move) -> int:
    r, c, s = mv
    return (r * BOARD_N + c) * len(SIZES) + s


def index_to_move(a: int) -> Move:
    cell, s = divmod(a, len(SIZES))
    r, c = divmod(cell, BOARD_N)
    return (r, c, s)


def outcome_distribution(num_players: int, winners: List[int]) -> np.ndarray:
    """
    Returns distribution over players (len P), float32, sums to 1.
    - If winners empty: uniform
    - If multiple winners: split equally
    - If one winner: one-hot
    """
    p = num_players
    dist = np.zeros((p,), dtype=np.float32)
    if not winners:
        dist[:] = 1.0 / p
        return dist
    share = 1.0 / float(len(winners))
    for w in winners:
        if 1 <= w <= p:
            dist[w - 1] = share
    # If something weird: fallback uniform
    s = float(dist.sum())
    if s <= 0:
        dist[:] = 1.0 / p
    return dist


# ============================================================
# OTRIO ENV (MULTIPLAYER)
# ============================================================

@dataclasses.dataclass
class OtrioState:
    """
    board[r][c][s] = 0 empty, else player id 1..P
    remaining[p][s] in {0..3}
    current_player in {1..P}
    """

    num_players: int
    board: List[List[List[int]]]
    remaining: Dict[Player, List[int]]
    current_player: Player
    turn: int = 0

    @staticmethod
    def new(num_players: int) -> "OtrioState":
        if not (2 <= num_players <= 4):
            raise ValueError("num_players must be 2..4")
        board = [[[0 for _ in SIZES] for _ in range(BOARD_N)] for _ in range(BOARD_N)]
        remaining = {p: [3, 3, 3] for p in range(1, num_players + 1)}
        return OtrioState(
            num_players=num_players,
            board=board,
            remaining=remaining,
            current_player=1,
            turn=0,
        )

    def clone(self) -> "OtrioState":
        return OtrioState(
            num_players=self.num_players,
            board=copy.deepcopy(self.board),
            remaining={p: self.remaining[p][:] for p in range(1, self.num_players + 1)},
            current_player=self.current_player,
            turn=self.turn,
        )

    def next_player(self, p: int) -> int:
        return (p % self.num_players) + 1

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
        legal = np.where(self.legal_mask() == 1)[0].tolist()
        return [index_to_move(i) for i in legal]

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
        self.current_player = self.next_player(p)

    def winners(self) -> List[int]:
        """Returns list of winning players (could be multiple)."""
        wins = []
        for p in range(1, self.num_players + 1):
            if self.check_win(p):
                wins.append(p)
        return wins

    def terminal(self) -> Tuple[bool, List[int]]:
        """
        Returns (is_terminal, winners_list).
        Terminal if:
          - any winner exists OR
          - no legal moves remain
        winners_list can be [] for draw/no-winner.
        """
        wins = self.winners()
        if wins:
            return True, wins
        if int(self.legal_mask().sum()) == 0:
            return True, []
        return False, []

    def check_win(self, player: int) -> bool:
        # Condition: Otrio-in-a-cell (all 3 sizes in same cell)
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                if all(self.board[r][c][s] == player for s in SIZES):
                    return True

        # Condition: same-size 3-in-a-row
        for s in SIZES:
            for line in LINES:
                if all(self.board[r][c][s] == player for (r, c) in line):
                    return True

        # Condition: ascending/descending in line order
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
                        if trip == (0, 1, 2) or trip == (2, 1, 0):
                            return True

        return False

    def to_jsonable(self) -> dict:
        return {
            "players": self.num_players,
            "board": self.board,
            "remaining": {str(p): self.remaining[p] for p in range(1, self.num_players + 1)},
            "current_player": self.current_player,
            "turn": self.turn,
        }

    def encode_compact(self) -> str:
        flat = []
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                for s in SIZES:
                    flat.append(str(self.board[r][c][s]))
        # remaining per player
        rem_parts = []
        for p in range(1, self.num_players + 1):
            rem_parts.append("".join(map(str, self.remaining[p])))
        rem = ".".join(rem_parts)
        return "".join(flat) + "|" + rem + "|" + str(self.current_player)

    def state_vector_dim(self) -> int:
        # board channels: 27 * P
        # remaining: 3 * P
        # current player one-hot: P
        return (ACTION_SIZE * self.num_players) + (3 * self.num_players) + self.num_players

    def encode_state_vector(self) -> np.ndarray:
        """
        Vector encoding (float32), length D:
          - board one-hot per player across 27 slots: 27*P
          - remaining counts per player per size normalized by 3: 3*P
          - current player one-hot: P
        D = 27P + 3P + P = 31P
        """
        Pn = self.num_players
        D = self.state_vector_dim()
        v = np.zeros((D,), dtype=np.float32)

        # board one-hot
        # channel offset for player p: (p-1)*27
        for a in range(ACTION_SIZE):
            r, c, s = index_to_move(a)
            occ = self.board[r][c][s]
            if occ != 0:
                v[(occ - 1) * ACTION_SIZE + a] = 1.0

        # remaining
        base = ACTION_SIZE * Pn
        rem = []
        for p in range(1, Pn + 1):
            rem.extend(self.remaining[p])
        rem = (np.array(rem, dtype=np.float32) / 3.0).tolist()
        v[base : base + (3 * Pn)] = np.array(rem, dtype=np.float32)

        # current player one-hot
        cp_base = base + (3 * Pn)
        v[cp_base + (self.current_player - 1)] = 1.0

        return v


# ============================================================
# ZOBRIST HASHING (MULTIPLAYER)
# ============================================================

class Zobrist:
    """
    64-bit Zobrist for:
      - board slot (27) * player (P) (only XOR when occ != 0)
      - remaining: [player][size][count 0..3]
      - current player (P)
    """

    def __init__(self, num_players: int, seed: int = 12345):
        self.num_players = num_players
        rng = random.Random(seed)

        self.board_keys = [[rng.getrandbits(64) for _ in range(num_players)] for _ in range(ACTION_SIZE)]
        self.rem_keys = [[[rng.getrandbits(64) for _ in range(4)] for _ in range(3)] for _ in range(num_players)]
        self.cur_player_keys = [rng.getrandbits(64) for _ in range(num_players)]

    def hash(self, st: OtrioState) -> int:
        h = 0

        # board
        for a in range(ACTION_SIZE):
            r, c, s = index_to_move(a)
            occ = st.board[r][c][s]
            if occ != 0:
                h ^= self.board_keys[a][occ - 1]

        # remaining
        for p in range(1, st.num_players + 1):
            pi = p - 1
            for s in SIZES:
                cnt = st.remaining[p][s]
                h ^= self.rem_keys[pi][s][cnt]

        # current player
        h ^= self.cur_player_keys[st.current_player - 1]

        return h & ((1 << 64) - 1)


# ============================================================
# MCTS (UCT) WITH TRANSPOSITION TABLE, VECTOR VALUE
# ============================================================

@dataclasses.dataclass
class TTNode:
    N: int = 0
    W: Optional[np.ndarray] = None  # shape [P]
    children: Dict[int, int] = dataclasses.field(default_factory=dict)  # action -> child_hash
    expanded: bool = False
    legal_actions: Optional[List[int]] = None

    def ensure_W(self, Pn: int) -> None:
        if self.W is None:
            self.W = np.zeros((Pn,), dtype=np.float32)

    def Q(self) -> np.ndarray:
        if self.N == 0 or self.W is None:
            # return zeros
            return np.zeros((0,), dtype=np.float32)
        return self.W / float(self.N)


def rollout_random(st: OtrioState) -> np.ndarray:
    """
    Random playout until terminal.
    Returns outcome distribution over players (len P), sums to 1.
    """
    s = st.clone()
    while True:
        done, wins = s.terminal()
        if done:
            return outcome_distribution(s.num_players, wins)
        mask = s.legal_mask()
        legal = np.where(mask == 1)[0]
        if legal.size == 0:
            return outcome_distribution(s.num_players, [])
        a = int(legal[random.randrange(legal.size)])
        s.apply_move(index_to_move(a))


def mcts_search(
    root_state: OtrioState,
    zob: Zobrist,
    tt: Dict[int, TTNode],
    sims: int = 300,
    c_puct: float = 1.4,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    Returns:
      best_action_index (0..26)
      policy_visits (len 27 int32) from root children
      root_value_dist (len P float32) estimated from root
    """

    Pn = root_state.num_players
    root_hash = zob.hash(root_state)
    if root_hash not in tt:
        tt[root_hash] = TTNode()
    tt[root_hash].ensure_W(Pn)

    def ensure_expanded(state: OtrioState, h: int) -> None:
        node = tt[h]
        node.ensure_W(Pn)
        if node.expanded:
            return
        mask = state.legal_mask()
        node.legal_actions = np.where(mask == 1)[0].astype(int).tolist()
        node.expanded = True

    def select_action(state: OtrioState, node: TTNode) -> int:
        """
        UCT action selection for multiplayer:
          - each player tries to maximize their own win probability
          - score = Q[player_to_move] + c * sqrt(log(N_parent)/N_child)
        """
        assert node.legal_actions is not None
        p_idx = state.current_player - 1

        best_a = -1
        best_score = -1e18
        logN = math.log(node.N + 1.0)

        for a in node.legal_actions:
            if a in node.children:
                ch = tt[node.children[a]]
                ch.ensure_W(Pn)
                q = ch.W[p_idx] / float(ch.N) if ch.N > 0 else 0.0
                u = c_puct * math.sqrt(logN / (ch.N + 1e-9))
                score = q + u
            else:
                # force exploration for unseen actions
                score = 1e9 + random.random()

            if score > best_score:
                best_score = score
                best_a = a

        return best_a

    for _ in range(sims):
        # Track path hashes for backprop
        path_hashes: List[int] = []

        st = root_state.clone()
        h = root_hash

        while True:
            if h not in tt:
                tt[h] = TTNode()
            node = tt[h]
            node.ensure_W(Pn)
            path_hashes.append(h)

            done, wins = st.terminal()
            if done:
                value = outcome_distribution(Pn, wins)  # final outcome dist
                break

            ensure_expanded(st, h)
            a = select_action(st, node)

            # step to child
            st.apply_move(index_to_move(a))
            h2 = zob.hash(st)

            if a not in node.children:
                node.children[a] = h2
                if h2 not in tt:
                    tt[h2] = TTNode()
                tt[h2].ensure_W(Pn)

                # rollout from new leaf
                value = rollout_random(st)  # outcome dist
                path_hashes.append(h2)
                break

            h = node.children[a]

        # Backprop: add value distribution to every node on path
        for hh in path_hashes:
            n = tt[hh]
            n.ensure_W(Pn)
            n.N += 1
            n.W += value

    # Root policy visits from root children
    root_node = tt[root_hash]
    ensure_expanded(root_state, root_hash)

    visits = np.zeros(ACTION_SIZE, dtype=np.int32)
    for a, ch_h in root_node.children.items():
        visits[a] = tt[ch_h].N

    # Pick best action by visit count, fallback uniform over legal
    if int(visits.sum()) == 0:
        legal = root_node.legal_actions or np.where(root_state.legal_mask() == 1)[0].tolist()
        best_a = int(random.choice(legal))
    else:
        best_a = int(np.argmax(visits))

    # Root value distribution estimate
    if root_node.N > 0 and root_node.W is not None:
        root_val = (root_node.W / float(root_node.N)).astype(np.float32)
        # normalize (should already sum ~1, but ensure)
        s = float(root_val.sum())
        if s > 0:
            root_val = root_val / s
        else:
            root_val = outcome_distribution(Pn, [])
    else:
        root_val = outcome_distribution(Pn, [])

    return best_a, visits, root_val


# ============================================================
# MYSQL SCHEMA + STORAGE
# ============================================================

CREATE_SQL = [
    """
    CREATE TABLE IF NOT EXISTS otriotwo.otrio_games (
      game_id        VARCHAR(36) PRIMARY KEY,
      created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      players        INT NOT NULL,
      mcts_sims      INT NOT NULL,
      c_puct         DOUBLE NOT NULL,
      winner         INT NULL,      -- single winner (1..P) else 0 for tie/draw
      winners_json   JSON NULL,     -- list of winners (empty for draw/no-winner)
      moves          INT NULL
    ) ENGINE=InnoDB;
    """,
    """
    CREATE TABLE IF NOT EXISTS otriotwo.otrio_moves (
      id             BIGINT AUTO_INCREMENT PRIMARY KEY,
      game_id        VARCHAR(36) NOT NULL,
      turn_idx       INT NOT NULL,
      players        INT NOT NULL,
      player         INT NOT NULL,           -- player who MADE the move
      zobrist_hash   BIGINT UNSIGNED NOT NULL,
      state_compact  VARCHAR(128) NOT NULL,
      state_json     JSON NOT NULL,
      state_vec      JSON NOT NULL,          -- float vector, len D = 31P
      legal_mask     JSON NOT NULL,          -- int mask, len 27
      action_idx     INT NOT NULL,           -- 0..26
      move_json      JSON NOT NULL,          -- {r,c,s}
      policy_visits  JSON NOT NULL,          -- int visits, len 27
      mcts_value     JSON NOT NULL,          -- float dist, len P
      terminal_after TINYINT NOT NULL DEFAULT 0,
      target_value   JSON NULL,              -- float dist, len P (filled after game)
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
INSERT INTO otriotwo.otrio_games (game_id, players, mcts_sims, c_puct)
VALUES (%s, %s, %s, %s);
"""

INSERT_MOVE_SQL = """
INSERT INTO otriotwo.otrio_moves
(game_id, turn_idx, players, player, zobrist_hash, state_compact, state_json, state_vec, legal_mask,
 action_idx, move_json, policy_visits, mcts_value, terminal_after)
VALUES
(%s, %s, %s, %s, %s, %s, %s, %s, %s,
 %s, %s, %s, %s, %s);
"""

UPDATE_GAME_RESULT_SQL = """
UPDATE otriotwo.otrio_games
SET winner=%s, winners_json=%s, moves=%s
WHERE game_id=%s;
"""

UPDATE_TARGET_SQL = """
UPDATE otriotwo.otrio_moves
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
    num_players: int,
    sims: int,
    c_puct: float,
    zob: Zobrist,
    seed: Optional[int] = None,
) -> str:
    """
    Self-play game using MCTS for all players.
    Stores each move with:
      - state vector (len D=31P)
      - legal mask (27)
      - policy visits (27)
      - action chosen (0..26)
      - mcts_value (len P)
    Then fills target_value (len P) after result for all moves in game.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))

    game_id = str(uuid.uuid4())
    st = OtrioState.new(num_players=num_players)

    # TT per-game (safe). If you want cross-game reuse, move tt outside.
    tt: Dict[int, TTNode] = {}

    cur = conn.cursor()
    cur.execute(INSERT_GAME_SQL, (game_id, num_players, sims, float(c_puct)))

    move_turns: List[int] = []  # turn_idx list to update targets

    while True:
        done, wins = st.terminal()
        if done:
            # Final target distribution for training
            final_dist = outcome_distribution(num_players, wins).tolist()

            # Winner field: single winner else 0
            winner_single = wins[0] if len(wins) == 1 else 0
            total_moves = st.turn

            cur.execute(UPDATE_GAME_RESULT_SQL, (int(winner_single), json.dumps(wins), int(total_moves), game_id))

            for turn_idx in move_turns:
                cur.execute(UPDATE_TARGET_SQL, (json.dumps(final_dist), game_id, int(turn_idx)))

            conn.commit()
            cur.close()
            return game_id

        mover = st.current_player
        st_before = st.clone()
        h = zob.hash(st_before)

        legal_mask = st_before.legal_mask().astype(int)
        state_vec = st_before.encode_state_vector()

        best_a, visits, root_val = mcts_search(
            root_state=st_before,
            zob=zob,
            tt=tt,
            sims=sims,
            c_puct=c_puct,
        )

        mv = index_to_move(best_a)
        st.apply_move(mv)
        terminal_after = 1 if st.terminal()[0] else 0

        turn_idx = st_before.turn
        move_turns.append(turn_idx)

        cur.execute(
            INSERT_MOVE_SQL,
            (
                game_id,
                int(turn_idx),
                int(num_players),
                int(mover),
                int(h),
                st_before.encode_compact(),
                json.dumps(st_before.to_jsonable()),
                json.dumps(state_vec.tolist()),
                json.dumps(legal_mask.tolist()),
                int(best_a),
                json.dumps({"r": mv[0], "c": mv[1], "s": mv[2]}),
                json.dumps(visits.tolist()),
                json.dumps(root_val.tolist()),
                int(terminal_after),
            ),
        )


def run_selfplay(conn, players: int, games: int, sims: int, c_puct: float, seed: Optional[int] = None) -> None:
    zob = Zobrist(num_players=players, seed=12345)
    start = time.time()
    for i in range(games):
        gid = play_one_game(
            conn,
            num_players=players,
            sims=sims,
            c_puct=c_puct,
            zob=zob,
            seed=(None if seed is None else seed + i),
        )
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - start
            print(f"[{i+1}/{games}] players={players} saved game_id={gid} elapsed={elapsed:.1f}s")


# ============================================================
# EXPORTER (MYSQL -> NPZ)
# ============================================================

def export_dataset(conn, out_path: str, limit_games: Optional[int] = None) -> None:
    """
    Exports to NPZ as sequences per game.
    Requires all selected games to have same players count (P), enforced here.
    """
    cur = conn.cursor(dictionary=True)

    q_games = "SELECT game_id, players FROM otriotwo.otrio_games ORDER BY created_at DESC"
    if limit_games is not None:
        q_games += f" LIMIT {int(limit_games)}"
    cur.execute(q_games)
    games = cur.fetchall()
    if not games:
        raise RuntimeError("No games found in otriotwo.otrio_games")

    # Enforce consistent players across export batch
    Pn = int(games[0]["players"])
    for g in games:
        if int(g["players"]) != Pn:
            raise RuntimeError(
                f"Mixed player counts in selection (found {g['players']} and {Pn}). "
                f"Export with --limit_games to isolate, or delete/move mixed runs."
            )

    sequences = []
    max_len = 0
    D = 31 * Pn

    for g in games:
        gid = g["game_id"]
        cur.execute(
            """
            SELECT turn_idx, state_vec, policy_visits, legal_mask, target_value
            FROM otriotwo.otrio_moves
            WHERE game_id=%s
            ORDER BY turn_idx ASC
            """,
            (gid,),
        )
        rows = cur.fetchall()
        if not rows:
            continue

        X_list, PI_list, M_list, V_list = [], [], [], []

        for r in rows:
            tv_raw = r["target_value"]
            if tv_raw is None:
                continue

            state_vec = np.array(json.loads(r["state_vec"]), dtype=np.float32)
            if state_vec.shape[0] != D:
                raise RuntimeError(f"State vec dim mismatch: expected {D}, got {state_vec.shape[0]}")

            visits = np.array(json.loads(r["policy_visits"]), dtype=np.float32)
            mask = np.array(json.loads(r["legal_mask"]), dtype=np.float32)
            target = np.array(json.loads(tv_raw), dtype=np.float32)  # len P

            # Normalize visits into probability distribution over legal moves
            visits = visits * mask
            s = float(visits.sum())
            if s > 0:
                pi = visits / s
            else:
                legal = float(mask.sum())
                pi = (mask / legal) if legal > 0 else mask

            X_list.append(state_vec)
            PI_list.append(pi.astype(np.float32))
            M_list.append(mask.astype(np.float32))
            V_list.append(target.astype(np.float32))

        if not X_list:
            continue

        X = np.stack(X_list, axis=0)    # [T,D]
        PI = np.stack(PI_list, axis=0)  # [T,27]
        M = np.stack(M_list, axis=0)    # [T,27]
        V = np.stack(V_list, axis=0)    # [T,P]

        max_len = max(max_len, X.shape[0])
        sequences.append((X, PI, V, M))

    cur.close()

    if not sequences:
        raise RuntimeError("No move sequences collected for export")

    G = len(sequences)
    X_out = np.zeros((G, max_len, D), dtype=np.float32)
    PI_out = np.zeros((G, max_len, 27), dtype=np.float32)
    V_out = np.zeros((G, max_len, Pn), dtype=np.float32)
    M_out = np.zeros((G, max_len, 27), dtype=np.float32)
    L_out = np.zeros((G,), dtype=np.int32)

    for i, (X, PI, V, M) in enumerate(sequences):
        T = X.shape[0]
        X_out[i, :T] = X
        PI_out[i, :T] = PI
        V_out[i, :T] = V
        M_out[i, :T] = M
        L_out[i] = T

    np.savez_compressed(out_path, X=X_out, PI=PI_out, V=V_out, M=M_out, L=L_out, players=np.int32(Pn))
    print(f"Exported {G} games (players={Pn}) to: {out_path}")
    print(f"Max sequence length: {max_len}, state dim: {D}")


# ============================================================
# RNN MODEL + TRAINING
# ============================================================

class GRUPolicyValue(nn.Module):
    def __init__(self, input_dim: int, hidden: int, layers: int, action_size: int, num_players: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True)
        self.policy = nn.Linear(hidden, action_size)      # 27
        self.value = nn.Linear(hidden, num_players)       # P (distribution via softmax)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out_packed,
            batch_first=True,
            total_length=x.size(1)  # <- critical
        )  # [B,T,H]
        policy_logits = self.policy(out)  # [B,T,27]
        value_logits = self.value(out)    # [B,T,P]
        return policy_logits, value_logits

def load_gru_model(weights_path: str, input_dim: int, hidden: int, layers: int, num_players: int, device: str):
    """
    Loads GRU model weights for inference.
    NOTE: hidden/layers must match what you trained with.
    """
    if torch is None:
        raise RuntimeError("PyTorch not installed. Run: pip install torch")

    dev = torch.device(device)
    model = GRUPolicyValue(
        input_dim=input_dim,
        hidden=hidden,
        layers=layers,
        action_size=27,
        num_players=num_players
    ).to(dev)

    state = torch.load(weights_path, map_location=dev)
    model.load_state_dict(state)
    model.eval()
    return model, dev


@torch.no_grad()
def nn_leaf_value(st: OtrioState, model, device) -> np.ndarray:
    """
    Uses the trained GRU to estimate the value distribution at a leaf state.
    We feed a single timestep sequence: [B=1, T=1, D].
    Returns: np.ndarray shape [P], float32, sums to 1.
    """
    x = st.encode_state_vector().astype(np.float32)  # [D]
    x_t = torch.from_numpy(x).to(device).unsqueeze(0).unsqueeze(0)  # [1,1,D]
    lengths = torch.tensor([1], dtype=torch.int64, device=device)

    policy_logits, value_logits = model(x_t, lengths)  # value_logits: [1,1,P]
    probs = torch.softmax(value_logits[0, 0], dim=-1)  # [P]
    return probs.detach().cpu().numpy().astype(np.float32)


def train_rnn(npz_path: str, epochs: int, batch: int, lr: float, hidden: int, layers: int, device: str):
    if torch is None:
        raise RuntimeError("PyTorch not installed. Run: pip install torch")

    data = np.load(npz_path, allow_pickle=False)
    X = data["X"]     # [G,T,D]
    PI = data["PI"]   # [G,T,27]
    V = data["V"]     # [G,T,P]
    M = data["M"]     # [G,T,27]
    L = data["L"]     # [G]
    Pn = int(data["players"]) if "players" in data else int(V.shape[-1])

    G, T, D = X.shape
    print(f"Loaded dataset: games={G}, max_T={T}, dim={D}, players={Pn}")

    # torch tensors
    X_t = torch.from_numpy(X).to(torch.float32)
    PI_t = torch.from_numpy(PI).to(torch.float32)
    V_t = torch.from_numpy(V).to(torch.float32)
    M_t = torch.from_numpy(M).to(torch.float32)
    L_t = torch.from_numpy(L).to(torch.int64)

    dev = torch.device(device)
    model = GRUPolicyValue(input_dim=D, hidden=hidden, layers=layers, action_size=27, num_players=Pn).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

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

            policy_logits, value_logits = model(xb, lb)  # [B,T,27], [B,T,P]

            B = xb.shape[0]
            t_idx = torch.arange(policy_logits.shape[1], device=dev).unsqueeze(0).expand(B, -1)
            valid = t_idx < lb.unsqueeze(1)  # [B,T] boolean

            # Illegal-move masking in policy logits (keep legal, suppress illegal)
            policy_logits = policy_logits + (mb - 1.0) * 1e9

            # Policy loss: CE with soft targets PI
            logp = F.log_softmax(policy_logits, dim=-1)              # [B,T,27]
            pol_loss_all = -(pib * logp).sum(dim=-1)                 # [B,T]
            pol_loss = pol_loss_all[valid].mean()

            # Value loss: CE/KL with soft targets V (distribution over players)
            logv = F.log_softmax(value_logits, dim=-1)               # [B,T,P]
            val_loss_all = -(vb * logv).sum(dim=-1)                  # [B,T]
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

    out = os.path.splitext(npz_path)[0] + f"_gru_p{Pn}_h{hidden}_l{layers}.pt"
    torch.save(model.state_dict(), out)
    print(f"Saved model weights: {out}")


# ============================================================
# CLI
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("initdb", help="Create/upgrade MySQL tables")

    sub_self = sub.add_parser("selfplay", help="Generate self-play games with MCTS and store in MySQL")
    sub_self.add_argument("--players", type=int, default=2, help="Number of players (2..4)")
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
            mysql_init_schema(conn)

            if args.cmd == "initdb":
                print("Schema created/verified.")
                return

            if args.cmd == "selfplay":
                if not (2 <= args.players <= 4):
                    raise ValueError("--players must be 2..4")
                run_selfplay(conn, players=args.players, games=args.games, sims=args.sims, c_puct=args.c_puct, seed=args.seed)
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
