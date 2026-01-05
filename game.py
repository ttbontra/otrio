#!/usr/bin/env python3
"""
otrio_play_vs_bots_gru.py

Play Otrio in the terminal as 1 human vs 1–3 bots (2–4 total players).
Bots use NN-guided MCTS (PUCT) for strong play.
Human gets "best play recommendations" from the trained GRU (policy head probabilities).

Supports:
- Players: 2..4 (human is Player 1, bots are Players 2..P)
- Otrio rules (win if any true):
  1) Same-size 3-in-a-row
  2) Otrio-in-a-cell (all 3 sizes in one cell)
  3) One-of-each-size line (sizes {0,1,2} across 3 cells)
  4) Ascending/Descending sizes across ordered line (0-1-2 or 2-1-0)

Model:
- Uses the same GRU architecture as the earlier script:
  input_dim D = 31*P = (27*P) + (3*P) + P
  policy head: 27 logits
  value head: P logits (softmax -> win-prob distribution)

Bots:
- MCTS with NN priors + NN value (no random rollouts)
- Choose move by highest visit count at the root

Install:
  pip install numpy torch

Run:
  python otrio_play_vs_bots_gru.py --weights path/to/weights.pt --bots 3 --device cuda --sims 600

Controls:
- When it's your turn, enter move as:
    r c s
  where r,c in 1..3 and s in {s,m,l} or {0,1,2}
  Examples:
    2 3 m
    1 1 0
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONSTANTS / HELPERS
# ============================================================

SIZES = (0, 1, 2)  # s,m,l
SIZE_TO_CHAR = {0: "s", 1: "m", 2: "l"}
CHAR_TO_SIZE = {"s": 0, "m": 1, "l": 2, "0": 0, "1": 1, "2": 2}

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
    s = float(dist.sum())
    if s <= 0:
        dist[:] = 1.0 / p
    return dist


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - np.max(x)
    e = np.exp(x)
    s = np.sum(e)
    if s <= 0:
        return np.ones_like(x, dtype=np.float32) / float(len(x))
    return e / s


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
        wins = []
        for p in range(1, self.num_players + 1):
            if self.check_win(p):
                wins.append(p)
        return wins

    def terminal(self) -> Tuple[bool, List[int]]:
        wins = self.winners()
        if wins:
            return True, wins
        if int(self.legal_mask().sum()) == 0:
            return True, []
        return False, []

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

        # one-of-each-size OR ascending/descending in order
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

    def state_vector_dim(self) -> int:
        # D = 27P + 3P + P = 31P
        return 31 * self.num_players

    def encode_state_vector(self) -> np.ndarray:
        """
        Vector encoding (float32), length D:
          - board one-hot per player across 27 slots: 27*P
          - remaining counts per player per size normalized by 3: 3*P
          - current player one-hot: P
        """
        Pn = self.num_players
        D = self.state_vector_dim()
        v = np.zeros((D,), dtype=np.float32)

        # board one-hot
        for a in range(ACTION_SIZE):
            r, c, s = index_to_move(a)
            occ = self.board[r][c][s]
            if occ != 0:
                v[(occ - 1) * ACTION_SIZE + a] = 1.0

        # remaining normalized
        base = ACTION_SIZE * Pn
        rem = []
        for p in range(1, Pn + 1):
            rem.extend(self.remaining[p])
        v[base : base + (3 * Pn)] = (np.array(rem, dtype=np.float32) / 3.0)

        # current player one-hot
        cp_base = base + (3 * Pn)
        v[cp_base + (self.current_player - 1)] = 1.0

        return v


# ============================================================
# MODEL (GRU Policy + Value)
# ============================================================

class GRUPolicyValue(nn.Module):
    def __init__(self, input_dim: int, hidden: int, layers: int, action_size: int, num_players: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True)
        self.policy = nn.Linear(hidden, action_size)      # 27
        self.value = nn.Linear(hidden, num_players)       # P

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)  # [B,T,H]
        policy_logits = self.policy(out)  # [B,T,27]
        value_logits = self.value(out)    # [B,T,P]
        return policy_logits, value_logits


def load_gru(weights_path: str, players: int, hidden: int, layers: int, device: str):
    dev = torch.device(device)
    input_dim = 31 * players
    model = GRUPolicyValue(input_dim=input_dim, hidden=hidden, layers=layers, action_size=27, num_players=players).to(dev)
    state = torch.load(weights_path, map_location=dev)
    model.load_state_dict(state)
    model.eval()
    return model, dev


@torch.no_grad()
def nn_policy_value(st: OtrioState, model: GRUPolicyValue, device) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      policy_probs: [27] float32 (masked + renormalized over legal moves)
      value_probs:  [P]  float32 (softmax)
    """
    x = st.encode_state_vector().astype(np.float32)  # [D]
    x_t = torch.from_numpy(x).to(device).unsqueeze(0).unsqueeze(0)  # [1,1,D]
    lengths = torch.tensor([1], dtype=torch.int64, device=device)

    policy_logits, value_logits = model(x_t, lengths)
    pl = policy_logits[0, 0].detach().cpu().numpy().astype(np.float32)  # [27]
    vl = value_logits[0, 0]
    value = torch.softmax(vl, dim=-1).detach().cpu().numpy().astype(np.float32)  # [P]

    # mask illegal moves
    mask = st.legal_mask().astype(np.float32)
    pl = pl + (mask - 1.0) * 1e9  # illegal -> huge negative
    policy = softmax_np(pl)
    # ensure illegal exactly 0
    policy = policy * mask
    s = float(policy.sum())
    if s > 0:
        policy /= s
    else:
        # uniform over legal if something went wrong
        legal = float(mask.sum())
        policy = (mask / legal) if legal > 0 else mask

    return policy, value


# ============================================================
# ZOBRIST + MCTS (PUCT) USING NN PRIORS + VALUE
# ============================================================

class Zobrist:
    def __init__(self, num_players: int, seed: int = 12345):
        self.num_players = num_players
        rng = random.Random(seed)
        self.board_keys = [[rng.getrandbits(64) for _ in range(num_players)] for _ in range(ACTION_SIZE)]
        self.rem_keys = [[[rng.getrandbits(64) for _ in range(4)] for _ in range(3)] for _ in range(num_players)]
        self.cur_player_keys = [rng.getrandbits(64) for _ in range(num_players)]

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
        h ^= self.cur_player_keys[st.current_player - 1]
        return h & ((1 << 64) - 1)


@dataclasses.dataclass
class TTNode:
    N: int = 0
    W: Optional[np.ndarray] = None          # [P] accumulated
    P: Optional[np.ndarray] = None          # [27] priors (masked+norm)
    children: Dict[int, int] = dataclasses.field(default_factory=dict)  # action -> child_hash
    expanded: bool = False
    legal_actions: Optional[List[int]] = None

    def ensure_arrays(self, Pn: int):
        if self.W is None:
            self.W = np.zeros((Pn,), dtype=np.float32)
        if self.P is None:
            self.P = np.zeros((ACTION_SIZE,), dtype=np.float32)

    def q_for_player(self, p_idx: int) -> float:
        if self.N <= 0 or self.W is None:
            return 0.0
        return float(self.W[p_idx] / float(self.N))


def mcts_choose_action(
    root_state: OtrioState,
    model: GRUPolicyValue,
    device,
    sims: int = 400,
    c_puct: float = 1.5,
    zob_seed: int = 12345,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    NN-guided MCTS (PUCT).
    Returns:
      best_action_index
      visit_counts [27] int32
      root_value_dist [P] float32
    """
    Pn = root_state.num_players
    zob = Zobrist(num_players=Pn, seed=zob_seed)
    tt: Dict[int, TTNode] = {}

    root_hash = zob.hash(root_state)
    if root_hash not in tt:
        tt[root_hash] = TTNode()
    tt[root_hash].ensure_arrays(Pn)

    def expand_if_needed(st: OtrioState, h: int) -> np.ndarray:
        node = tt[h]
        node.ensure_arrays(Pn)
        if node.expanded:
            return node.P  # already set

        done, wins = st.terminal()
        if done:
            # terminal node: no priors needed
            node.legal_actions = []
            node.P[:] = 0.0
            node.expanded = True
            return node.P

        # compute priors + value using NN
        priors, _ = nn_policy_value(st, model, device)
        node.P = priors.astype(np.float32)

        mask = st.legal_mask()
        node.legal_actions = np.where(mask == 1)[0].astype(int).tolist()
        node.expanded = True
        return node.P

    def select_puct(st: OtrioState, h: int) -> int:
        node = tt[h]
        assert node.legal_actions is not None
        p_idx = st.current_player - 1
        sqrtN = math.sqrt(node.N + 1e-8)

        best_a = -1
        best_score = -1e18

        for a in node.legal_actions:
            prior = float(node.P[a]) if node.P is not None else 0.0
            if a in node.children:
                ch = tt[node.children[a]]
                ch.ensure_arrays(Pn)
                q = ch.q_for_player(p_idx)
                u = c_puct * prior * (sqrtN / (1.0 + ch.N))
                score = q + u
            else:
                # unseen child: Q=0, encourage exploration via prior
                u = c_puct * prior * sqrtN
                score = u + 1e-6 * random.random()

            if score > best_score:
                best_score = score
                best_a = a

        return best_a

    # --- MCTS simulations ---
    for _ in range(sims):
        st = root_state.clone()
        h = root_hash
        path: List[int] = []

        while True:
            if h not in tt:
                tt[h] = TTNode()
            node = tt[h]
            node.ensure_arrays(Pn)
            path.append(h)

            done, wins = st.terminal()
            if done:
                value = outcome_distribution(Pn, wins)
                break

            expand_if_needed(st, h)
            a = select_puct(st, h)

            # step
            st.apply_move(index_to_move(a))
            h2 = zob.hash(st)

            # create/link child
            if a not in node.children:
                node.children[a] = h2
                if h2 not in tt:
                    tt[h2] = TTNode()
                tt[h2].ensure_arrays(Pn)

                # leaf eval: NN value
                _, value = nn_policy_value(st, model, device)  # value distribution
                path.append(h2)
                break

            h = node.children[a]

        # backprop
        for hh in path:
            n = tt[hh]
            n.ensure_arrays(Pn)
            n.N += 1
            n.W += value

    # --- root output ---
    root_node = tt[root_hash]
    expand_if_needed(root_state, root_hash)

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
        if s > 0:
            rv /= s
        else:
            rv = outcome_distribution(Pn, [])
    else:
        rv = outcome_distribution(Pn, [])

    return best_a, visits, rv


# ============================================================
# TERMINAL UI
# ============================================================

def cell_str(st: OtrioState, r: int, c: int) -> str:
    """
    Render one cell like:
      s:1 m:. l:3  -> "1 . 3" compact as "1.3" but keep readable.
    We'll do: "[s1 m. l3]" with player numbers.
    """
    parts = []
    for s in SIZES:
        occ = st.board[r][c][s]
        parts.append(f"{SIZE_TO_CHAR[s]}{occ if occ != 0 else '.'}")
    return "[" + " ".join(parts) + "]"


def print_board(st: OtrioState) -> None:
    print("\nBoard (each cell shows s/m/l occupancy):")
    header = "     1             2             3"
    print(header)
    for r in range(BOARD_N):
        row_cells = [cell_str(st, r, c) for c in range(BOARD_N)]
        print(f" {r+1}  " + "  ".join(f"{x:<14}" for x in row_cells))
    print()


def print_remaining(st: OtrioState) -> None:
    print("Remaining rings:")
    for p in range(1, st.num_players + 1):
        rem = st.remaining[p]
        print(f"  P{p}: s={rem[0]} m={rem[1]} l={rem[2]}")
    print()


def format_move(mv: Move) -> str:
    r, c, s = mv
    return f"({r+1},{c+1},{SIZE_TO_CHAR[s]})"


def show_recommendations(st: OtrioState, model: GRUPolicyValue, device, topk: int = 5) -> None:
    policy, value = nn_policy_value(st, model, device)
    legal = np.where(st.legal_mask() == 1)[0]

    if legal.size == 0:
        print("No legal moves.")
        return

    # top-k among legal
    probs = policy[legal]
    order = np.argsort(-probs)[:topk]
    print("RNN recommendations (policy):")
    for i, idx in enumerate(order, start=1):
        a = int(legal[idx])
        mv = index_to_move(a)
        print(f"  {i}. {format_move(mv)}  p={float(policy[a]):.3f}")

    # show win-prob distribution
    vp = "  ".join([f"P{p+1}:{float(value[p]):.2f}" for p in range(len(value))])
    print("RNN value (win-prob est.):")
    print(" ", vp)
    print()


def parse_human_move(text: str) -> Optional[Move]:
    parts = text.strip().lower().split()
    if len(parts) != 3:
        return None
    try:
        r = int(parts[0]) - 1
        c = int(parts[1]) - 1
        s_raw = parts[2]
        if s_raw not in CHAR_TO_SIZE:
            return None
        s = CHAR_TO_SIZE[s_raw]
        if not (0 <= r < 3 and 0 <= c < 3 and s in SIZES):
            return None
        return (r, c, s)
    except Exception:
        return None


# ============================================================
# GAME LOOP
# ============================================================

def play_game(
    bots: int,
    weights: str,
    hidden: int,
    layers: int,
    device: str,
    sims: int,
    c_puct: float,
    topk: int,
    bot_think: bool,
    seed: Optional[int],
):
    if bots not in (1, 2, 3):
        raise ValueError("--bots must be 1..3")
    players = bots + 1

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)

    st = OtrioState.new(players)
    model, dev = load_gru(weights, players=players, hidden=hidden, layers=layers, device=device)

    print("\n=== OTRIO: Human (P1) vs Bots ===")
    print(f"Players: {players}  (You are P1, bots are P2..P{players})")
    print(f"Model: {weights}  | device={device} | GRU hidden={hidden} layers={layers}")
    print(f"Bots: NN-guided MCTS sims={sims} c_puct={c_puct}\n")

    while True:
        done, wins = st.terminal()
        if done:
            print_board(st)
            print_remaining(st)
            if wins:
                if len(wins) == 1:
                    w = wins[0]
                    if w == 1:
                        print("✅ Game over: YOU (P1) WIN!")
                    else:
                        print(f"❌ Game over: Bot Player P{w} WINS.")
                else:
                    winners = ", ".join([f"P{w}" for w in wins])
                    print(f"🤝 Game over: TIE between {winners}")
            else:
                print("🤝 Game over: DRAW (no legal moves).")
            return

        p = st.current_player
        print_board(st)
        print_remaining(st)
        print(f"Turn {st.turn + 1} | Current player: P{p}")

        if p == 1:
            # Human turn: show RNN recommendations
            show_recommendations(st, model, dev, topk=topk)

            while True:
                user_in = input("Enter your move (row col size) e.g. '2 3 m' (or 'q' to quit): ").strip()
                if user_in.lower() in ("q", "quit", "exit"):
                    print("Exiting.")
                    return
                mv = parse_human_move(user_in)
                if mv is None:
                    print("Invalid format. Use: row col size  (size in s/m/l or 0/1/2).")
                    continue
                r, c, s = mv
                if st.board[r][c][s] != 0:
                    print("Illegal: that size-slot in the cell is already occupied.")
                    continue
                if st.remaining[1][s] <= 0:
                    print("Illegal: you have no remaining rings of that size.")
                    continue
                st.apply_move(mv)
                break

        else:
            # Bot turn: choose with MCTS
            if bot_think:
                print(f"Bot P{p} thinking...")

            a, visits, rv = mcts_choose_action(
                root_state=st,
                model=model,
                device=dev,
                sims=sims,
                c_puct=c_puct,
            )
            mv = index_to_move(a)
            vp = "  ".join([f"P{i+1}:{float(rv[i]):.2f}" for i in range(len(rv))])
            print(f"Bot P{p} plays {format_move(mv)} | root win-prob est: {vp}\n")
            st.apply_move(mv)


# ============================================================
# CLI
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bots", type=int, default=1, help="Number of bots (1..3). Total players = bots+1.")
    ap.add_argument("--weights", type=str, required=True, help="Path to trained GRU weights .pt (must match players count).")
    ap.add_argument("--hidden", type=int, default=128, help="GRU hidden size (must match training).")
    ap.add_argument("--layers", type=int, default=2, help="GRU layer count (must match training).")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="cpu or cuda")
    ap.add_argument("--sims", type=int, default=500, help="Bot MCTS simulations per move (higher = stronger, slower).")
    ap.add_argument("--c_puct", type=float, default=1.6, help="PUCT exploration constant.")
    ap.add_argument("--topk", type=int, default=5, help="How many RNN move recommendations to show.")
    ap.add_argument("--no_bot_think", action="store_true", help="Hide 'thinking' message for bots.")
    ap.add_argument("--seed", type=int, default=None, help="Random seed (optional).")
    args = ap.parse_args()

    play_game(
        bots=args.bots,
        weights=args.weights,
        hidden=args.hidden,
        layers=args.layers,
        device=args.device,
        sims=args.sims,
        c_puct=args.c_puct,
        topk=args.topk,
        bot_think=not args.no_bot_think,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
