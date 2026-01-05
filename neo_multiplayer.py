#!/usr/bin/env python3
"""
otrio_neo4j_rnn.py

Otrio self-play + Neo4j storage + NPZ export + GRU training (2..4 players)

What it does:
- Self-play generates games using MCTS (UCT) with random rollouts (baseline) and stores:
  * Game node: :Game {game_id, players, created_at, mcts_sims, c_puct, winners}
  * Move nodes: :Move {game_id, turn, player, action_idx, state_vec, legal_mask, policy_visits, mcts_value, terminal_after, target_value}
  * Relationships:
      (g:Game)-[:HAS_MOVE]->(m:Move)
      (m_prev)-[:NEXT]->(m_next)

- Exporter reads games+moves from Neo4j and produces NPZ:
  X:  [G, T, D]
  PI: [G, T, 27]
  V:  [G, T, P]
  M:  [G, T, 27]
  L:  [G]
  players: scalar P

- Trainer fits a GRU with:
  policy head: 27 logits
  value head: P logits (softmax)
  Loss: policy CE to PI, value CE to V, both masked by sequence length and legal moves

Dependencies:
  pip install neo4j numpy torch

Neo4j env vars (recommended):
  NEO4J_URI=neo4j://localhost:7687
  NEO4J_USER=otrio
  NEO4J_PASSWORD=yourpassword
  NEO4J_DATABASE=neo4j   (optional; defaults to "neo4j")

Examples:
  python otrio_neo4j_rnn.py initdb

  python otrio_neo4j_rnn.py selfplay --players 4 --games 500 --sims 300 --c_puct 1.4

  python otrio_neo4j_rnn.py export --players 4 --out otrio_p4_dataset.npz --limit_games 500

  python otrio_neo4j_rnn.py train --data otrio_p4_dataset.npz --epochs 10 --batch 64 --device cuda
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import os
import random
import time
import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np
from neo4j import GraphDatabase

# Torch for training
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None
    nn = None
    F = None


# ============================================================
# GAME CONSTANTS / HELPERS
# ============================================================

SIZES = (0, 1, 2)  # small, medium, large
BOARD_N = 3
ACTION_SIZE = BOARD_N * BOARD_N * len(SIZES)  # 27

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
    Distribution over players (len P), sums to 1.
    - winners empty => uniform draw
    - multiple winners => split equally
    - one winner => one-hot
    """
    Pn = num_players
    dist = np.zeros((Pn,), dtype=np.float32)
    if not winners:
        dist[:] = 1.0 / Pn
        return dist
    share = 1.0 / float(len(winners))
    for w in winners:
        if 1 <= w <= Pn:
            dist[w - 1] = share
    s = float(dist.sum())
    if s <= 0:
        dist[:] = 1.0 / Pn
    return dist


# ============================================================
# OTRIO ENV (2..4 players)
# ============================================================

@dataclasses.dataclass
class OtrioState:
    num_players: int
    board: List[List[List[int]]]          # board[r][c][s] = 0 or player id
    remaining: Dict[Player, List[int]]    # remaining[player] = [s,m,l]
    current_player: Player
    turn: int = 0

    @staticmethod
    def new(num_players: int) -> "OtrioState":
        if not (2 <= num_players <= 4):
            raise ValueError("num_players must be 2..4")
        board = [[[0 for _ in SIZES] for _ in range(BOARD_N)] for _ in range(BOARD_N)]
        remaining = {p: [3, 3, 3] for p in range(1, num_players + 1)}
        return OtrioState(num_players=num_players, board=board, remaining=remaining, current_player=1, turn=0)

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
        mask = np.zeros(ACTION_SIZE, dtype=np.int8)
        p = self.current_player
        for a in range(ACTION_SIZE):
            r, c, s = index_to_move(a)
            if self.board[r][c][s] == 0 and self.remaining[p][s] > 0:
                mask[a] = 1
        return mask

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

    def check_win(self, player: int) -> bool:
        # Otrio-in-a-cell
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                if all(self.board[r][c][s] == player for s in SIZES):
                    return True

        # same-size 3-in-a-row
        for s in SIZES:
            for line in LINES:
                if all(self.board[r][c][s] == player for (r, c) in line):
                    return True

        # ascending/descending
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

            if any((s0, s1, s2) in ((0, 1, 2), (2, 1, 0))
                for s0 in choices[0] for s1 in choices[1] for s2 in choices[2]):
                return True
        return False

    def winners(self) -> List[int]:
        return [p for p in range(1, self.num_players + 1) if self.check_win(p)]

    def terminal(self) -> Tuple[bool, List[int]]:
        wins = self.winners()
        if wins:
            return True, wins
        if int(self.legal_mask().sum()) == 0:
            return True, []
        return False, []

    def state_vector_dim(self) -> int:
        # D = 27P + 3P + P = 31P
        return 31 * self.num_players

    def encode_state_vector(self) -> np.ndarray:
        """
        [27*P] board one-hot per player
        [3*P]  remaining (normalized /3)
        [P]    current player one-hot
        """
        Pn = self.num_players
        D = self.state_vector_dim()
        v = np.zeros((D,), dtype=np.float32)

        # board channels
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
        v[base : base + (3 * Pn)] = np.array(rem, dtype=np.float32) / 3.0

        # current player
        cp_base = base + (3 * Pn)
        v[cp_base + (self.current_player - 1)] = 1.0
        return v


# ============================================================
# MCTS (UCT) + Transposition Table (vector-valued)
# ============================================================

@dataclasses.dataclass
class TTNode:
    N: int = 0
    W: Optional[np.ndarray] = None               # shape [P]
    children: Dict[int, int] = dataclasses.field(default_factory=dict)  # action -> child_hash
    expanded: bool = False
    legal_actions: Optional[List[int]] = None

    def ensure(self, Pn: int):
        if self.W is None:
            self.W = np.zeros((Pn,), dtype=np.float32)

    def q_for(self, p_idx: int) -> float:
        if self.N <= 0 or self.W is None:
            return 0.0
        return float(self.W[p_idx] / float(self.N))


class Zobrist:
    def __init__(self, num_players: int, seed: int = 12345):
        self.num_players = num_players
        rng = random.Random(seed)
        self.board_keys = [[rng.getrandbits(64) for _ in range(num_players)] for _ in range(ACTION_SIZE)]
        self.rem_keys = [[[rng.getrandbits(64) for _ in range(4)] for _ in range(3)] for _ in range(num_players)]
        self.cur_keys = [rng.getrandbits(64) for _ in range(num_players)]

    def hash(self, st: OtrioState) -> int:
        h = 0
        for a in range(ACTION_SIZE):
            r, c, s = index_to_move(a)
            occ = st.board[r][c][s]
            if occ != 0:
                h ^= self.board_keys[a][occ - 1]
        for p in range(1, st.num_players + 1):
            pi = p - 1
            for s in SIZES:
                h ^= self.rem_keys[pi][s][st.remaining[p][s]]
        h ^= self.cur_keys[st.current_player - 1]
        return h & ((1 << 64) - 1)


def rollout_random(st: OtrioState) -> np.ndarray:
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
    sims: int,
    c_puct: float,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    Returns:
      best_action_index
      policy_visits [27] int32 (visits from root)
      root_value_dist [P] float32
    """
    Pn = root_state.num_players
    root_h = zob.hash(root_state)
    if root_h not in tt:
        tt[root_h] = TTNode()
    tt[root_h].ensure(Pn)

    def ensure_expanded(st: OtrioState, h: int):
        node = tt[h]
        node.ensure(Pn)
        if node.expanded:
            return
        mask = st.legal_mask()
        node.legal_actions = np.where(mask == 1)[0].astype(int).tolist()
        node.expanded = True

    def select_action(st: OtrioState, node: TTNode) -> int:
        # Each player maximizes their own win-prob component
        assert node.legal_actions is not None
        p_idx = st.current_player - 1
        best_a = -1
        best_score = -1e18
        logN = math.log(node.N + 1.0)

        for a in node.legal_actions:
            if a in node.children:
                ch = tt[node.children[a]]
                ch.ensure(Pn)
                q = ch.q_for(p_idx)
                u = c_puct * math.sqrt(logN / (ch.N + 1e-9))
                score = q + u
            else:
                score = 1e9 + random.random()
            if score > best_score:
                best_score = score
                best_a = a
        return best_a

    for _ in range(sims):
        st = root_state.clone()
        h = root_h
        path: List[int] = []

        while True:
            if h not in tt:
                tt[h] = TTNode()
            node = tt[h]
            node.ensure(Pn)
            path.append(h)

            done, wins = st.terminal()
            if done:
                value = outcome_distribution(Pn, wins)
                break

            ensure_expanded(st, h)
            a = select_action(st, node)

            st.apply_move(index_to_move(a))
            h2 = zob.hash(st)

            if a not in node.children:
                node.children[a] = h2
                if h2 not in tt:
                    tt[h2] = TTNode()
                tt[h2].ensure(Pn)

                value = rollout_random(st)  # baseline leaf eval
                path.append(h2)
                break

            h = node.children[a]

        # backprop
        for hh in path:
            n = tt[hh]
            n.ensure(Pn)
            n.N += 1
            n.W += value

    # root policy visits
    root_node = tt[root_h]
    ensure_expanded(root_state, root_h)

    visits = np.zeros((ACTION_SIZE,), dtype=np.int32)
    for a, ch_h in root_node.children.items():
        visits[a] = tt[ch_h].N

    if int(visits.sum()) == 0:
        legal = root_node.legal_actions or np.where(root_state.legal_mask() == 1)[0].tolist()
        best_a = int(random.choice(legal))
    else:
        best_a = int(np.argmax(visits))

    if root_node.N > 0 and root_node.W is not None:
        rv = (root_node.W / float(root_node.N)).astype(np.float32)
        s = float(rv.sum())
        rv = (rv / s) if s > 0 else outcome_distribution(Pn, [])
    else:
        rv = outcome_distribution(Pn, [])

    return best_a, visits, rv


# ============================================================
# NEO4J STORAGE
# ============================================================

def neo4j_driver_from_env():
    uri = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    pwd = os.getenv("NEO4J_PASSWORD", "NewPassword")
    db = os.getenv("NEO4J_DATABASE", "otriothreeplayer")
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    return driver, db


def init_schema(driver, database: str):
    """
    Creates constraints & indexes. Works on Neo4j 5+.
    """
    statements = [
        # Unique game_id
        "CREATE CONSTRAINT game_id_unique IF NOT EXISTS FOR (g:Game) REQUIRE g.game_id IS UNIQUE",
        # Unique move per (game_id, turn)
        "CREATE CONSTRAINT move_unique IF NOT EXISTS FOR (m:Move) REQUIRE (m.game_id, m.turn) IS UNIQUE",
        # Indexes
        "CREATE INDEX game_players_idx IF NOT EXISTS FOR (g:Game) ON (g.players)",
        "CREATE INDEX game_created_idx IF NOT EXISTS FOR (g:Game) ON (g.created_at)",
        "CREATE INDEX move_game_idx IF NOT EXISTS FOR (m:Move) ON (m.game_id)",
    ]
    with driver.session(database=database) as session:
        for s in statements:
            session.run(s)


def store_game_and_moves(
    driver,
    database: str,
    players: int,
    mcts_sims: int,
    c_puct: float,
    moves_payload: List[dict],
    winners: List[int],
):
    """
    Writes a full game + all move nodes in one transaction.

    moves_payload item keys:
      turn, player, action_idx, state_vec(list float), legal_mask(list int), policy_visits(list int),
      mcts_value(list float), terminal_after(int)
    """
    gid = str(uuid.uuid4())
    created_at = int(time.time() * 1000)

    final_dist = outcome_distribution(players, winners).astype(np.float32).tolist()
    winner_single = winners[0] if len(winners) == 1 else 0

    def tx_fn(tx):
        # create game
        tx.run(
            """
            CREATE (g:Game {
              game_id: $gid,
              players: $players,
              created_at: $created_at,
              mcts_sims: $mcts_sims,
              c_puct: $c_puct,
              winner: $winner_single,
              winners: $winners,
              target_value: $final_dist,
              moves: $move_count
            })
            """,
            gid=gid,
            players=players,
            created_at=created_at,
            mcts_sims=mcts_sims,
            c_puct=float(c_puct),
            winner_single=int(winner_single),
            winners=winners,
            final_dist=final_dist,
            move_count=len(moves_payload),
        )

        # create moves and link
        prev_turn = None
        for mp in moves_payload:
            tx.run(
                """
                MATCH (g:Game {game_id: $gid})
                CREATE (m:Move {
                  game_id: $gid,
                  turn: $turn,
                  players: $players,
                  player: $player,
                  action_idx: $action_idx,
                  state_vec: $state_vec,
                  legal_mask: $legal_mask,
                  policy_visits: $policy_visits,
                  mcts_value: $mcts_value,
                  terminal_after: $terminal_after,
                  target_value: $final_dist
                })
                CREATE (g)-[:HAS_MOVE]->(m)
                """,
                gid=gid,
                players=players,
                turn=int(mp["turn"]),
                player=int(mp["player"]),
                action_idx=int(mp["action_idx"]),
                state_vec=mp["state_vec"],
                legal_mask=mp["legal_mask"],
                policy_visits=mp["policy_visits"],
                mcts_value=mp["mcts_value"],
                terminal_after=int(mp["terminal_after"]),
                final_dist=final_dist,
            )

            if prev_turn is not None:
                tx.run(
                    """
                    MATCH (a:Move {game_id:$gid, turn:$t0})
                    MATCH (b:Move {game_id:$gid, turn:$t1})
                    MERGE (a)-[:NEXT]->(b)
                    """,
                    gid=gid,
                    t0=int(prev_turn),
                    t1=int(mp["turn"]),
                )
            prev_turn = mp["turn"]

    with driver.session(database=database) as session:
        session.execute_write(tx_fn)

    return gid


def fetch_recent_games(driver, database: str, players: int, limit_games: int) -> List[dict]:
    with driver.session(database=database) as session:
        res = session.run(
            """
            MATCH (g:Game {players:$players})
            RETURN g.game_id AS game_id, g.created_at AS created_at, g.winners AS winners, g.target_value AS target_value
            ORDER BY g.created_at DESC
            LIMIT $limit
            """,
            players=int(players),
            limit=int(limit_games),
        )
        return [r.data() for r in res]


def fetch_game_moves(driver, database: str, game_id: str) -> List[dict]:
    with driver.session(database=database) as session:
        res = session.run(
            """
            MATCH (g:Game {game_id:$gid})-[:HAS_MOVE]->(m:Move)
            RETURN m.turn AS turn,
                   m.state_vec AS state_vec,
                   m.legal_mask AS legal_mask,
                   m.policy_visits AS policy_visits,
                   m.target_value AS target_value
            ORDER BY m.turn ASC
            """,
            gid=game_id,
        )
        return [r.data() for r in res]


# ============================================================
# SELF-PLAY -> NEO4J
# ============================================================

def play_one_game_payload(players: int, sims: int, c_puct: float, seed: Optional[int] = None) -> Tuple[List[dict], List[int]]:
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))

    st = OtrioState.new(players)
    zob = Zobrist(players, seed=12345)
    tt: Dict[int, TTNode] = {}

    moves_payload: List[dict] = []

    while True:
        done, wins = st.terminal()
        if done:
            return moves_payload, wins

        mover = st.current_player
        st_before = st.clone()

        legal_mask = st_before.legal_mask().astype(int).tolist()
        state_vec = st_before.encode_state_vector().astype(np.float32).tolist()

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

        moves_payload.append(
            {
                "turn": st_before.turn,
                "player": mover,
                "action_idx": int(best_a),
                "state_vec": state_vec,
                "legal_mask": legal_mask,
                "policy_visits": visits.astype(int).tolist(),
                "mcts_value": root_val.astype(np.float32).tolist(),
                "terminal_after": terminal_after,
            }
        )


def run_selfplay_neo4j(
    driver,
    database: str,
    players: int,
    games: int,
    sims: int,
    c_puct: float,
    seed: Optional[int] = None,
):
    start = time.time()
    for i in range(games):
        payload, winners = play_one_game_payload(players=players, sims=sims, c_puct=c_puct, seed=(seed + i if seed is not None else None))
        gid = store_game_and_moves(
            driver=driver,
            database=database,
            players=players,
            mcts_sims=sims,
            c_puct=c_puct,
            moves_payload=payload,
            winners=winners,
        )
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - start
            print(f"[{i+1}/{games}] players={players} stored game_id={gid} elapsed={elapsed:.1f}s")


# ============================================================
# EXPORT -> NPZ
# ============================================================

def export_npz_from_neo4j(driver, database: str, players: int, out_path: str, limit_games: int):
    games = fetch_recent_games(driver, database, players=players, limit_games=limit_games)
    if not games:
        raise RuntimeError("No games found to export for the given player count.")

    Pn = players
    D = 31 * Pn

    sequences = []
    max_len = 0

    for g in games:
        gid = g["game_id"]
        # prefer per-move target_value if present; else use game target_value
        game_target = g.get("target_value")
        if game_target is None:
            winners = g.get("winners") or []
            game_target = outcome_distribution(Pn, winners).astype(np.float32).tolist()
        game_target = np.array(game_target, dtype=np.float32)

        rows = fetch_game_moves(driver, database, gid)
        if not rows:
            continue

        X_list, PI_list, V_list, M_list = [], [], [], []
        for r in rows:
            state_vec = np.array(r["state_vec"], dtype=np.float32)
            if state_vec.shape[0] != D:
                continue
            mask = np.array(r["legal_mask"], dtype=np.float32)
            visits = np.array(r["policy_visits"], dtype=np.float32)

            # normalize visits
            visits = visits * mask
            s = float(visits.sum())
            if s > 0:
                pi = visits / s
            else:
                legal = float(mask.sum())
                pi = (mask / legal) if legal > 0 else mask

            # target distribution
            tv = r.get("target_value")
            if tv is None:
                tv = game_target
            else:
                tv = np.array(tv, dtype=np.float32)

            X_list.append(state_vec)
            PI_list.append(pi.astype(np.float32))
            V_list.append(tv.astype(np.float32))
            M_list.append(mask.astype(np.float32))

        if not X_list:
            continue

        X = np.stack(X_list, axis=0)      # [T,D]
        PI = np.stack(PI_list, axis=0)    # [T,27]
        V = np.stack(V_list, axis=0)      # [T,P]
        M = np.stack(M_list, axis=0)      # [T,27]

        max_len = max(max_len, X.shape[0])
        sequences.append((X, PI, V, M))

    if not sequences:
        raise RuntimeError("No move sequences collected for export (no usable moves found).")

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
    print(f"Exported {G} games (players={Pn}) to {out_path}")
    print(f"Max T={max_len}, state dim D={D}")


# ============================================================
# TRAIN GRU
# ============================================================

class GRUPolicyValue(nn.Module):
    def __init__(self, input_dim: int, hidden: int, layers: int, num_players: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True)
        self.policy = nn.Linear(hidden, 27)
        self.value = nn.Linear(hidden, num_players)

    def forward(self, x, lengths):
    # Safety: lengths must be <= T
        lengths = torch.clamp(lengths, min=1, max=x.size(1))

        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.gru(packed)

        out, _ = nn.utils.rnn.pad_packed_sequence(
            out_packed, batch_first=True, total_length=x.size(1)
        )

        pol = self.policy(out)   # [B,T,27]
        val = self.value(out)    # [B,T,P]
        return pol, val


def train_gru(npz_path: str, epochs: int, batch: int, lr: float, hidden: int, layers: int, device: str):
    if torch is None:
        raise RuntimeError("PyTorch not installed. Run: pip install torch")

    data = np.load(npz_path, allow_pickle=False)
    X = data["X"]
    PI = data["PI"]
    V = data["V"]
    M = data["M"]
    L = data["L"]
    Pn = int(data["players"])

    G, T, D = X.shape
    print(f"Loaded: games={G} max_T={T} D={D} players={Pn}")

    X_t = torch.from_numpy(X).float()
    PI_t = torch.from_numpy(PI).float()
    V_t = torch.from_numpy(V).float()
    M_t = torch.from_numpy(M).float()
    L_t = torch.from_numpy(L).long()

    dev = torch.device(device)
    model = GRUPolicyValue(input_dim=D, hidden=hidden, layers=layers, num_players=Pn).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    idx = np.arange(G)

    for ep in range(1, epochs + 1):
        np.random.shuffle(idx)
        model.train()

        total_loss = 0.0
        total_pol = 0.0
        total_val = 0.0
        steps = 0

        for start in range(0, G, batch):
            bidx = idx[start : start + batch]
            xb = X_t[bidx].to(dev)
            pib = PI_t[bidx].to(dev)
            vb = V_t[bidx].to(dev)
            mb = M_t[bidx].to(dev)
            lb = L_t[bidx].to(dev)

            pol_logits, val_logits = model(xb, lb)

            B = xb.shape[0]
            t_idx = torch.arange(pol_logits.shape[1], device=dev).unsqueeze(0).expand(B, -1)
            valid = t_idx < lb.unsqueeze(1)  # [B,T]

            # mask illegal moves
            pol_logits = pol_logits + (mb - 1.0) * 1e9

            # policy loss: -sum(pi * log softmax)
            logp = F.log_softmax(pol_logits, dim=-1)
            pol_loss_all = -(pib * logp).sum(dim=-1)  # [B,T]
            pol_loss = pol_loss_all[valid].mean()

            # value loss: -sum(v * log softmax)
            logv = F.log_softmax(val_logits, dim=-1)
            val_loss_all = -(vb * logv).sum(dim=-1)  # [B,T]
            val_loss = val_loss_all[valid].mean()

            loss = pol_loss + val_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.detach().cpu())
            total_pol += float(pol_loss.detach().cpu())
            total_val += float(val_loss.detach().cpu())
            steps += 1

        print(f"Epoch {ep:02d} | loss={total_loss/steps:.4f} | policy={total_pol/steps:.4f} | value={total_val/steps:.4f}")

    out = os.path.splitext(npz_path)[0] + f"_gru_p{Pn}_h{hidden}_l{layers}.pt"
    torch.save(model.state_dict(), out)
    print(f"Saved weights: {out}")


# ============================================================
# CLI
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("initdb", help="Create Neo4j constraints/indexes")

    sp = sub.add_parser("selfplay", help="Generate self-play games and store in Neo4j")
    sp.add_argument("--players", type=int, default=4, help="2..4")
    sp.add_argument("--games", type=int, default=100)
    sp.add_argument("--sims", type=int, default=300)
    sp.add_argument("--c_puct", type=float, default=1.4)
    sp.add_argument("--seed", type=int, default=None)

    ex = sub.add_parser("export", help="Export NPZ dataset from Neo4j")
    ex.add_argument("--players", type=int, required=True, help="2..4 (export only one player-count at a time)")
    ex.add_argument("--out", type=str, default="dataset.npz")
    ex.add_argument("--limit_games", type=int, default=500)

    tr = sub.add_parser("train", help="Train GRU on exported NPZ")
    tr.add_argument("--data", type=str, default="dataset.npz")
    tr.add_argument("--epochs", type=int, default=10)
    tr.add_argument("--batch", type=int, default=64)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--hidden", type=int, default=128)
    tr.add_argument("--layers", type=int, default=2)
    tr.add_argument("--device", type=str, default=("cuda" if (torch and torch.cuda.is_available()) else "cpu"))

    args = ap.parse_args()

    driver, db = neo4j_driver_from_env()
    try:
        if args.cmd == "initdb":
            init_schema(driver, db)
            print("Neo4j schema initialized.")
            return

        if args.cmd == "selfplay":
            if not (2 <= args.players <= 4):
                raise ValueError("--players must be 2..4")
            init_schema(driver, db)
            run_selfplay_neo4j(
                driver=driver,
                database=db,
                players=args.players,
                games=args.games,
                sims=args.sims,
                c_puct=args.c_puct,
                seed=args.seed,
            )
            return

        if args.cmd == "export":
            if not (2 <= args.players <= 4):
                raise ValueError("--players must be 2..4")
            export_npz_from_neo4j(
                driver=driver,
                database=db,
                players=args.players,
                out_path=args.out,
                limit_games=args.limit_games,
            )
            return

        if args.cmd == "train":
            train_gru(
                npz_path=args.data,
                epochs=args.epochs,
                batch=args.batch,
                lr=args.lr,
                hidden=args.hidden,
                layers=args.layers,
                device=args.device,
            )
            return

    finally:
        driver.close()


if __name__ == "__main__":
    main()
