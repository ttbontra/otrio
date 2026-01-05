#!/usr/bin/env python3
"""
Otrio Web UI (Flask) with drag-and-drop rings + NN-guided MCTS bots + GRU recommendations.

Run:
  pip install flask numpy torch
  python otrio_web.py --weights_p4 "./dataset_gru_p4_h128_l2.pt" --device cuda

Open:
  http://127.0.0.1:5000
"""

from __future__ import annotations
import re
from pathlib import Path
import argparse
import copy
import dataclasses
import math
import os
import random
import threading
import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np
from flask import Flask, jsonify, render_template_string, request

import torch
import torch.nn as nn


# ============================================================
# GAME CONSTANTS / HELPERS
# ============================================================

SIZES = (0, 1, 2)  # s, m, l
SIZE_TO_CHAR = {0: "s", 1: "m", 2: "l"}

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

Player = int
Move = Tuple[int, int, int]  # (r,c,s)


def index_to_move(a: int) -> Move:
    cell, s = divmod(a, len(SIZES))
    r, c = divmod(cell, BOARD_N)
    return (r, c, s)


def move_to_index(mv: Move) -> int:
    r, c, s = mv
    return (r * BOARD_N + c) * len(SIZES) + s


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - np.max(x)
    e = np.exp(x)
    s = float(np.sum(e))
    if s <= 0:
        return np.ones_like(x, dtype=np.float32) / float(len(x))
    return e / s


def outcome_distribution(num_players: int, winners: List[int]) -> np.ndarray:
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


WEIGHTS_DIR = Path(os.getenv("OTRIO_WEIGHTS_DIR", "./weights"))
WEIGHT_RE = re.compile(r".*p(?P<p>[2-4]).*h(?P<h>\d+).*l(?P<l>\d+)\.pt$", re.IGNORECASE)

def _pick_latest(paths: list[Path]) -> Path:
    # prefer most recently modified
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[0]

def discover_weights_for_players(players: int) -> tuple[Path, int, int]:
    """
    Returns (weights_path, hidden, layers) for a given player count.
    Searches WEIGHTS_DIR recursively.

    Requires filename containing p{players}_h{hidden}_l{layers}.pt
    """
    if not WEIGHTS_DIR.exists():
        raise FileNotFoundError(
            f"WEIGHTS_DIR not found: {WEIGHTS_DIR}. "
            f"Set env OTRIO_WEIGHTS_DIR or create ./weights."
        )

    candidates: list[tuple[Path, int, int]] = []
    for p in WEIGHTS_DIR.rglob("*.pt"):
        m = WEIGHT_RE.match(p.name)
        if not m:
            continue
        if int(m.group("p")) != int(players):
            continue
        hidden = int(m.group("h"))
        layers = int(m.group("l"))
        candidates.append((p, hidden, layers))

    if not candidates:
        raise FileNotFoundError(
            f"No weights found for players={players} in {WEIGHTS_DIR}. "
            f"Expected filenames like: gru_p{players}_h128_l2.pt"
        )

    # choose latest modified among candidates
    best = _pick_latest([c[0] for c in candidates])
    for (path, h, l) in candidates:
        if path == best:
            return path, h, l

    # fallback (shouldn't happen)
    return candidates[0]

# ============================================================
# OTRIO STATE
# ============================================================

@dataclasses.dataclass
class OtrioState:
    num_players: int
    board: List[List[List[int]]]          # board[r][c][s] = 0 or player id
    remaining: Dict[Player, List[int]]    # remaining[p] = [s,m,l]
    current_player: Player
    turn: int = 0

    @staticmethod
    def new(num_players: int) -> "OtrioState":
        if not (2 <= num_players <= 4):
            raise ValueError("num_players must be 2..4")
        board = [[[0 for _ in SIZES] for _ in range(BOARD_N)] for _ in range(BOARD_N)]
        remaining = {p: [3, 3, 3] for p in range(1, num_players + 1)}
        return OtrioState(num_players, board, remaining, 1, 0)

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
        mask = np.zeros((ACTION_SIZE,), dtype=np.int8)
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

        # one-of-each-size OR ascending/descending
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
        Pn = self.num_players
        D = self.state_vector_dim()
        v = np.zeros((D,), dtype=np.float32)

        # board one-hot: [27*P]
        for a in range(ACTION_SIZE):
            r, c, s = index_to_move(a)
            occ = self.board[r][c][s]
            if occ != 0:
                v[(occ - 1) * ACTION_SIZE + a] = 1.0

        # remaining: [3*P] normalized
        base = ACTION_SIZE * Pn
        rem = []
        for p in range(1, Pn + 1):
            rem.extend(self.remaining[p])
        v[base : base + 3 * Pn] = np.array(rem, dtype=np.float32) / 3.0

        # current player: [P]
        cp_base = base + 3 * Pn
        v[cp_base + (self.current_player - 1)] = 1.0

        return v

    def to_dict(self) -> dict:
        return {
            "players": self.num_players,
            "board": self.board,
            "remaining": {str(p): self.remaining[p] for p in range(1, self.num_players + 1)},
            "current_player": self.current_player,
            "turn": self.turn,
        }

    @staticmethod
    def from_dict(d: dict) -> "OtrioState":
        players = int(d["players"])
        board = d["board"]
        remaining = {int(k): v for k, v in d["remaining"].items()}
        current_player = int(d["current_player"])
        turn = int(d["turn"])
        return OtrioState(players, board, remaining, current_player, turn)


# ============================================================
# GRU POLICY/VALUE MODEL
# ============================================================

class GRUPolicyValue(nn.Module):
    def __init__(self, input_dim: int, hidden: int, layers: int, action_size: int, num_players: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True)
        self.policy = nn.Linear(hidden, action_size)
        self.value = nn.Linear(hidden, num_players)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True, total_length=x.size(1))
        pol = self.policy(out)
        val = self.value(out)
        return pol, val


@torch.no_grad()
def nn_policy_value(st: OtrioState, model: GRUPolicyValue, device) -> Tuple[np.ndarray, np.ndarray]:
    x = st.encode_state_vector().astype(np.float32)
    x_t = torch.from_numpy(x).to(device).unsqueeze(0).unsqueeze(0)  # [1,1,D]
    lengths = torch.tensor([1], dtype=torch.int64, device=device)

    policy_logits, value_logits = model(x_t, lengths)
    pl = policy_logits[0, 0].detach().cpu().numpy().astype(np.float32)
    vl = value_logits[0, 0]
    value = torch.softmax(vl, dim=-1).detach().cpu().numpy().astype(np.float32)

    mask = st.legal_mask().astype(np.float32)
    pl = pl + (mask - 1.0) * 1e9
    policy = softmax_np(pl)
    policy *= mask
    s = float(policy.sum())
    if s > 0:
        policy /= s
    else:
        legal = float(mask.sum())
        policy = (mask / legal) if legal > 0 else mask

    return policy, value


# ============================================================
# NN-GUIDED MCTS (PUCT)
# ============================================================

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


@dataclasses.dataclass
class TTNode:
    N: int = 0
    W: Optional[np.ndarray] = None      # [P]
    P: Optional[np.ndarray] = None      # [27] priors
    children: Dict[int, int] = dataclasses.field(default_factory=dict)  # action -> child_hash
    expanded: bool = False
    legal_actions: Optional[List[int]] = None

    def ensure(self, Pn: int):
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
    sims: int,
    c_puct: float,
    zob_seed: int = 12345,
) -> Tuple[int, np.ndarray, np.ndarray]:
    Pn = root_state.num_players
    zob = Zobrist(Pn, seed=zob_seed)
    tt: Dict[int, TTNode] = {}

    root_h = zob.hash(root_state)
    tt.setdefault(root_h, TTNode())
    tt[root_h].ensure(Pn)

    def expand_if_needed(st: OtrioState, h: int):
        node = tt[h]
        node.ensure(Pn)
        if node.expanded:
            return

        done, _ = st.terminal()
        if done:
            node.legal_actions = []
            node.P[:] = 0.0
            node.expanded = True
            return

        priors, _ = nn_policy_value(st, model, device)
        node.P = priors.astype(np.float32)
        mask = st.legal_mask()
        node.legal_actions = np.where(mask == 1)[0].astype(int).tolist()
        node.expanded = True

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
                ch.ensure(Pn)
                q = ch.q_for_player(p_idx)
                u = c_puct * prior * (sqrtN / (1.0 + ch.N))
                score = q + u
            else:
                score = c_puct * prior * sqrtN + 1e-6 * random.random()

            if score > best_score:
                best_score = score
                best_a = a
        return best_a

    for _ in range(sims):
        st = root_state.clone()
        h = root_h
        path: List[int] = []

        while True:
            tt.setdefault(h, TTNode())
            node = tt[h]
            node.ensure(Pn)
            path.append(h)

            done, wins = st.terminal()
            if done:
                value = outcome_distribution(Pn, wins)
                break

            expand_if_needed(st, h)
            a = select_puct(st, h)

            st.apply_move(index_to_move(a))
            h2 = zob.hash(st)

            if a not in node.children:
                node.children[a] = h2
                tt.setdefault(h2, TTNode())
                tt[h2].ensure(Pn)

                # leaf eval via NN value
                _, value = nn_policy_value(st, model, device)
                path.append(h2)
                break

            h = node.children[a]

        for hh in path:
            n = tt[hh]
            n.ensure(Pn)
            n.N += 1
            n.W += value

    root_node = tt[root_h]
    expand_if_needed(root_state, root_h)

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
        rv = rv / s if s > 0 else outcome_distribution(Pn, [])
    else:
        rv = outcome_distribution(Pn, [])

    return best_a, visits, rv


# ============================================================
# SERVER STATE
# ============================================================

app = Flask(__name__)
GAMES: Dict[str, dict] = {}
LOCK = threading.Lock()

MODELS: Dict[int, Tuple[GRUPolicyValue, torch.device]] = {}  # players -> (model, device)

DEFAULT_TOPK = 5

# Difficulty presets -> MCTS sims for bots (and for hint by default)
DIFF_SIMS = {
    1: 120,   # easy
    2: 250,   # normal
    3: 500,   # hard
    4: 900,   # very hard
    5: 1400,  # brutal
}

# Nice-looking colors for up to 4 players
PLAYER_COLORS = {
    1: "#6aa6ff",  # blue
    2: "#ff6a6a",  # red
    3: "#4ee6a5",  # green
    4: "#f6c177",  # amber
}


def load_model_for_players(players: int, weights_path: str, hidden: int, layers: int, device_str: str):
    dev = torch.device(device_str)
    input_dim = 31 * players
    model = GRUPolicyValue(input_dim=input_dim, hidden=hidden, layers=layers, action_size=27, num_players=players).to(dev)
    state = torch.load(weights_path, map_location=dev)
    model.load_state_dict(state)
    model.eval()
    return model, dev


def ensure_model(players: int) -> Tuple[GRUPolicyValue, torch.device]:
    # already loaded
    if players in MODELS:
        return MODELS[players]

    # auto-discover weights for this player-count
    wpath, hidden, layers = discover_weights_for_players(players)

    # device: use your existing global/default logic
    device_str = os.getenv("OTRIO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    model, dev = load_model_for_players(
        players=players,
        weights_path=str(wpath),
        hidden=hidden,
        layers=layers,
        device_str=device_str,
    )
    MODELS[players] = (model, dev)
    print(f"[auto] Loaded p{players} weights: {wpath.name} (hidden={hidden}, layers={layers}, device={device_str})")
    return MODELS[players]


def get_recommendations(st: OtrioState, model, dev, topk: int = DEFAULT_TOPK):
    policy, value = nn_policy_value(st, model, dev)
    legal = np.where(st.legal_mask() == 1)[0]
    recs = []
    if legal.size > 0:
        probs = policy[legal]
        order = np.argsort(-probs)[:topk]
        for idx in order:
            a = int(legal[idx])
            r, c, s = index_to_move(a)
            recs.append({"r": r, "c": c, "s": s, "p": float(policy[a])})
    return recs, value.tolist()


def is_human_turn(st: OtrioState, humans: int) -> bool:
    return st.current_player <= humans


def step_bots_until_next_human(st: OtrioState, humans: int, model, dev, sims: int, c_puct: float):
    """
    If it's a bot's turn (player > humans), play bot moves until:
      - terminal, or
      - next human player turn
    """
    while True:
        done, _ = st.terminal()
        if done:
            return
        if is_human_turn(st, humans):
            return

        a, _, _ = mcts_choose_action(st, model, dev, sims=sims, c_puct=c_puct)
        st.apply_move(index_to_move(a))


def compute_payload(st: OtrioState, humans: int, model, dev, topk: int, hint: Optional[dict] = None):
    done, wins = st.terminal()
    result = {"done": done, "winners": wins}

    recs = []
    value = []

    if not done:
        # show recommendations only for the current human player
        if is_human_turn(st, humans):
            recs, value = get_recommendations(st, model, dev, topk=topk)
        else:
            _, v = nn_policy_value(st, model, dev)
            value = v.tolist()
    else:
        value = outcome_distribution(st.num_players, wins).tolist()

    return {
        "state": st.to_dict(),
        "result": result,
        "recs": recs,
        "value": value,
        "hint": hint or None,
        "colors": {str(k): v for k, v in PLAYER_COLORS.items()},
    }


# ============================================================
# UI HTML
# ============================================================

PAGE_HTML = r"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Otrio — Web UI</title>
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
  <style>
    :root{
      --bg:#0b0f17;
      --panel:#121a27;
      --panel2:#0f1622;
      --text:#e6ecff;
      --muted:#9aa8c7;
      --accent:#6aa6ff;
      --good:#4ee6a5;
      --bad:#ff6a6a;
      --ringStrokeEmpty: rgba(255,255,255,.22);
      --ringFill: rgba(255,255,255,.03);
      --cellBg: rgba(255,255,255,.05);
      --cellBorder: rgba(255,255,255,.10);
      --shadow: rgba(0,0,0,.35);
    }
    body{ margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial; background: var(--bg); color: var(--text); }
    .wrap{ max-width: 1180px; margin: 0 auto; padding: 16px; }
    .row{ display:flex; gap: 14px; flex-wrap: wrap; align-items: stretch; }
    .card{
      background: linear-gradient(180deg, var(--panel), var(--panel2));
      border: 1px solid rgba(255,255,255,.06);
      border-radius: 16px;
      padding: 14px;
      box-shadow: 0 10px 30px var(--shadow);
    }
    .left{ flex: 1 1 620px; }
    .right{ flex: 1 1 380px; min-width: 340px; }
    h1{ font-size: 18px; margin: 0 0 12px; }
    h2{ font-size: 14px; margin: 12px 0 8px; }
    .muted{ color: var(--muted); font-size: 13px; }
    .controls{ display:flex; gap:10px; flex-wrap: wrap; align-items: end; margin-bottom: 10px; }
    .group{ display:flex; gap:8px; align-items: center; }
    label{ font-size: 12px; color: var(--muted); }
    select, button, input{
      background: rgba(255,255,255,.06);
      color: var(--text);
      border: 1px solid rgba(255,255,255,.10);
      border-radius: 12px;
      padding: 10px 12px;
      font-size: 14px;
      outline: none;
    }
    input[type="range"]{ padding: 0; height: 28px; }
    button{ cursor:pointer; }
    button.primary{ background: rgba(106,166,255,.18); border-color: rgba(106,166,255,.35); }
    button.ghost{ background: rgba(255,255,255,.05); }
    button.danger{ background: rgba(255,106,106,.14); border-color: rgba(255,106,106,.25); }
    .board{ display:grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
    .cell{
      background: var(--cellBg);
      border: 1px solid var(--cellBorder);
      border-radius: 16px;
      height: 160px;
      position: relative;
      overflow: hidden;
      display:flex;
      align-items:center;
      justify-content:center;
      transition: transform .08s ease, border-color .12s ease, box-shadow .12s ease;
      user-select: none;
      touch-action: manipulation;
    }
    .cell:hover{ transform: translateY(-1px); border-color: rgba(106,166,255,.45); }
    .cell.drop{ outline: 2px dashed rgba(106,166,255,.75); outline-offset: -6px; }
    .cell.reco{ box-shadow: 0 0 0 2px rgba(78,230,165,.38), 0 14px 36px rgba(78,230,165,.10); }
    .cell.hint{ box-shadow: 0 0 0 2px rgba(246,193,119,.45), 0 14px 36px rgba(246,193,119,.10); }
    .overlay{
      position:absolute; inset: 10px;
      display:flex; flex-direction: column; gap: 6px;
      pointer-events:none;
    }
    .overlayTop{ display:flex; justify-content: space-between; align-items:center; }
    .badge{
      font-size: 11px;
      padding: 6px 9px;
      border-radius: 999px;
      border: 1px solid rgba(255,255,255,.10);
      background: rgba(255,255,255,.04);
    }
    .status{ display:flex; gap:10px; flex-wrap: wrap; align-items:center; margin-top: 10px; }
    .pill{
      font-size: 12px; padding: 7px 10px; border-radius: 999px;
      border: 1px solid rgba(255,255,255,.10); background: rgba(255,255,255,.05);
    }
    .pill.good{ border-color: rgba(78,230,165,.35); background: rgba(78,230,165,.10); }
    .pill.bad{ border-color: rgba(255,106,106,.30); background: rgba(255,106,106,.10); }
    .palette{ display:flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; }
    .piece{
      width: 110px;
      border-radius: 16px;
      border: 1px solid rgba(255,255,255,.12);
      background: rgba(255,255,255,.05);
      padding: 10px;
      display:flex;
      flex-direction: column;
      gap: 8px;
      align-items: center;
      user-select:none;
    }
    .draggable{
      border-radius: 999px;
      border: 2px solid rgba(106,166,255,.55);
      background: rgba(106,166,255,.14);
      display:flex;
      align-items:center;
      justify-content:center;
      font-weight: 800;
      cursor: grab;
      color: rgba(255,255,255,.9);
    }
    .draggable:active{ cursor: grabbing; }
    .draggable.s{ width: 40px; height: 40px; }
    .draggable.m{ width: 54px; height: 54px; }
    .draggable.l{ width: 70px; height: 70px; }
    .disabled{ opacity:.35; filter: grayscale(1); pointer-events:none; }
    .selected{
      box-shadow: 0 0 0 2px rgba(106,166,255,.55), 0 10px 24px rgba(106,166,255,.12);
      border-color: rgba(106,166,255,.55) !important;
    }
    .small{ font-size: 12px; color: var(--muted); }
    .toast{ margin-top: 10px; font-size: 13px; min-height: 18px; }
    .recs{ margin-top: 12px; }
    .recItem{
      display:flex; justify-content: space-between; gap:10px;
      padding: 8px 10px; border-radius: 12px;
      border: 1px solid rgba(255,255,255,.08); background: rgba(255,255,255,.04);
      margin-bottom: 8px;
    }
    .hintBox{
      padding: 10px; border-radius: 12px;
      border: 1px solid rgba(246,193,119,.25); background: rgba(246,193,119,.08);
      margin-top: 10px;
    }
    .kbd{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; padding: 2px 6px; border-radius: 6px; background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.10); }
  </style>
</head>
<body>
<div class="wrap">
  <div class="row">
    <div class="card left">
      <h1>Otrio Game of the Ages: Leveraging ML</h1>

      <div class="controls">
        <div class="group">
          <div>
            <label>Total Players</label><br/>
            <select id="playersSel">
              <option value="2">2</option>
              <option value="3">3</option>
              <option value="4" selected>4</option>
            </select>
          </div>
        </div>

        <div class="group">
          <div>
            <label>Human Players (hot-seat)</label><br/>
            <select id="humansSel">
              <option value="1" selected>1</option>
              <option value="2">2</option>
              <option value="3">3</option>
              <option value="4">4</option>
            </select>
          </div>
        </div>

        <div class="group">
          <div>
            <label>Difficulty</label><br/>
            <input id="diffInp" type="range" min="1" max="5" step="1" value="3"/>
          </div>
          <div class="small" id="diffLbl" style="min-width: 96px; margin-bottom: 4px;"></div>
        </div>

        <div class="group">
          <div>
            <label>c_puct</label><br/>
            <input id="cpuctInp" type="number" value="1.6" step="0.1" min="0.2" max="5.0" style="width: 92px;"/>
          </div>
        </div>

        <button class="primary" id="newBtn">New Game</button>
        <button class="ghost" id="hintBtn">Hint (MCTS)</button>
        <button class="danger" id="resetBtn">Reset</button>
      </div>

      <div class="board" id="board"></div>

      <div class="status" id="status"></div>

      <div class="palette" id="palette"></div>
      <div class="muted" style="margin-top:8px;">
        Desktop: drag a ring onto a cell. Mobile: tap a ring to select, then tap a cell.
        <span class="kbd">Hint</span> runs MCTS for the current human player.
      </div>
      <div class="toast" id="toast"></div>
    </div>

    <div class="card right">
      <h1>Recommendations (GRU)</h1>
      <div class="muted">Shown only when it’s a human’s turn. (Bots use NN-guided MCTS.)</div>

      <div class="recs">
        <h2>Top Moves</h2>
        <div id="recs"></div>
      </div>

      <div class="recs">
        <h2>Win Probabilities (GRU Value)</h2>
        <div id="valueProbs" class="small"></div>
      </div>

      <div class="hintBox" id="hintBox" style="display:none;">
        <b>Hint (MCTS)</b>
        <div class="small" id="hintText"></div>
      </div>
    </div>
  </div>
</div>

<script>
let GAME_ID = null;
let SELECTED_SIZE = null;  // for tap-to-place
let LAST_PAYLOAD = null;

function toast(msg, isBad=false){
  const el = document.getElementById("toast");
  el.textContent = msg || "";
  el.style.color = isBad ? "var(--bad)" : "var(--text)";
}

async function api(path, method="GET", body=null){
  const opts = {method, headers: {"Content-Type":"application/json"}};
  if(body) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  const data = await res.json();
  if(!res.ok){
    throw new Error(data.error || "Request failed");
  }
  return data;
}

function diffLabel(v){
  const map = {1:"Easy",2:"Normal",3:"Hard",4:"Very Hard",5:"Brutal"};
  return map[v] || "Hard";
}

function updateDiffLabel(){
  const v = parseInt(document.getElementById("diffInp").value, 10);
  document.getElementById("diffLbl").textContent = `${diffLabel(v)}`;
}

function svgCellRings(cell, colors, hintSize=null){
  // cell: [sOcc,mOcc,lOcc] each 0..P
  // hintSize: 0(s) 1(m) 2(l) or null
  const occS = cell[0], occM = cell[1], occL = cell[2];

  function col(p){
    if(!p) return "rgba(255,255,255,.22)";
    return colors[String(p)] || "#ffffff";
  }

  function ring(stroke, dash, r, w, isHint=false){
    const dashAttr = dash ? `stroke-dasharray="6 6"` : "";
    const hintAttr = isHint ? `filter="url(#glow)"` : "";
    const strokeWidth = isHint ? (w + 4) : w;
    const strokeColor = isHint ? "#f6c177" : stroke; // highlight color
    return `<circle cx="80" cy="80" r="${r}" fill="rgba(255,255,255,.02)"
                   stroke="${strokeColor}" stroke-width="${strokeWidth}"
                   ${dashAttr} ${hintAttr} />`;
  }

  const sStroke = col(occS);
  const mStroke = col(occM);
  const lStroke = col(occL);

  const sDash = occS===0;
  const mDash = occM===0;
  const lDash = occL===0;

  const hintS = (hintSize === 0);
  const hintM = (hintSize === 1);
  const hintL = (hintSize === 2);

  return `
    <svg width="100%" height="100%" viewBox="0 0 160 160" aria-hidden="true">
      <defs>
        <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
          <feGaussianBlur stdDeviation="3.5" result="blur"/>
          <feMerge>
            <feMergeNode in="blur"/>
            <feMergeNode in="SourceGraphic"/>
          </feMerge>
        </filter>
      </defs>

      ${ring(lStroke, lDash, 58, 8, hintL)}
      ${ring(mStroke, mDash, 42, 8, hintM)}
      ${ring(sStroke, sDash, 26, 8, hintS)}

      <text x="12" y="22" fill="rgba(255,255,255,.70)" font-size="12" font-weight="700">${occS?("P"+occS):""}</text>
      <text x="120" y="22" fill="rgba(255,255,255,.70)" font-size="12" font-weight="700">${occM?("P"+occM):""}</text>
      <text x="70" y="148" fill="rgba(255,255,255,.70)" font-size="12" font-weight="700">${occL?("P"+occL):""}</text>
    </svg>
  `;
}

function fmtMove(m){
  const s = ["s","m","l"][m.s];
  return `(${m.r+1},${m.c+1},${s})`;
}

function cellKey(r,c){ return `${r},${c}`; }
function moveKey(m){ return `${m.r},${m.c},${m.s}`; }

function renderBoard(payload){
  const state = payload.state;
  const recs = payload.recs || [];
  const hint = payload.hint || null;
  const colors = payload.colors || {};

  const recoCells = new Set(recs.map(r => cellKey(r.r, r.c)));
  const hintCell = hint ? cellKey(hint.r, hint.c) : null;

  const board = document.getElementById("board");
  board.innerHTML = "";

  for(let r=0;r<3;r++){
    for(let c=0;c<3;c++){
      const cell = document.createElement("div");
      cell.className = "cell";
      cell.dataset.r = r;
      cell.dataset.c = c;

      if(recoCells.has(cellKey(r,c))) cell.classList.add("reco");
      if(hintCell && hintCell === cellKey(r,c)) cell.classList.add("hint");

      cell.innerHTML = svgCellRings(state.board[r][c], colors);

      // Drag & drop
      cell.addEventListener("dragover", (ev)=>{ ev.preventDefault(); cell.classList.add("drop"); });
      cell.addEventListener("dragleave", ()=> cell.classList.remove("drop"));
      cell.addEventListener("drop", async (ev)=>{
        ev.preventDefault(); cell.classList.remove("drop");
        if(!GAME_ID) return;
        const size = parseInt(ev.dataTransfer.getData("text/plain"), 10);
        await tryMove(r,c,size);
      });

      // Tap/click-to-place fallback
      cell.addEventListener("click", async ()=>{
        if(SELECTED_SIZE === null) return;
        await tryMove(r,c,SELECTED_SIZE);
      });

      board.appendChild(cell);
    }
  }
}

function renderPalette(payload){
  const state = payload.state;
  const pal = document.getElementById("palette");
  pal.innerHTML = "";

  const current = state.current_player;
  const rem = state.remaining[String(current)]; // current player's remaining

  const items = [
    {size:0, label:"Small", count:rem[0]},
    {size:1, label:"Medium", count:rem[1]},
    {size:2, label:"Large", count:rem[2]},
  ];

  items.forEach(it=>{
    const wrap = document.createElement("div");
    wrap.className = "piece";
    wrap.innerHTML = `<div class="muted">${it.label} (P${current})</div>`;

    const ring = document.createElement("div");
    ring.className = `draggable ${["s","m","l"][it.size]} ${it.count<=0 ? "disabled":""}`;
    ring.draggable = it.count>0;
    ring.textContent = ["S","M","L"][it.size];

    // drag source
    ring.addEventListener("dragstart", (ev)=>{
      ev.dataTransfer.setData("text/plain", String(it.size));
    });

    // tap select
    ring.addEventListener("click", ()=>{
      if(it.count<=0) return;
      // toggle selection
      if(SELECTED_SIZE === it.size){
        SELECTED_SIZE = null;
      }else{
        SELECTED_SIZE = it.size;
      }
      // update UI selection classes
      [...pal.querySelectorAll(".draggable")].forEach(el=> el.classList.remove("selected"));
      if(SELECTED_SIZE !== null) ring.classList.add("selected");
      toast(SELECTED_SIZE !== null ? `Selected: ${it.label}. Tap a cell to place.` : "Selection cleared.");
    });

    const cnt = document.createElement("div");
    cnt.className = "small";
    cnt.textContent = `Remaining: ${it.count}`;

    wrap.appendChild(ring);
    wrap.appendChild(cnt);
    pal.appendChild(wrap);
  });
}

function renderStatus(payload){
  const state = payload.state;
  const result = payload.result;

  const st = document.getElementById("status");
  st.innerHTML = "";

  const pill = (txt, cls="pill") => {
    const d = document.createElement("div");
    d.className = cls;
    d.textContent = txt;
    return d;
  };

  st.appendChild(pill(`Turn: ${state.turn + 1}`));
  st.appendChild(pill(`Current: P${state.current_player}`));
  st.appendChild(pill(`Players: ${state.players}`));

  if(result && result.done){
    if(result.winners && result.winners.length){
      const wins = result.winners.map(w=>`P${w}`).join(", ");
      const youWin = result.winners.includes(1);
      st.appendChild(pill(result.winners.length===1 ? `Winner: ${wins}` : `Tie: ${wins}`, "pill " + (youWin ? "good" : "bad")));
    }else{
      st.appendChild(pill("Draw"));
    }
  }
}

function renderRecs(payload){
  const recs = payload.recs || [];
  const box = document.getElementById("recs");
  box.innerHTML = "";

  if(!recs.length){
    box.innerHTML = `<div class="small">No recommendations right now.</div>`;
    return;
  }

  recs.forEach((r,i)=>{
    const el = document.createElement("div");
    el.className = "recItem";
    el.innerHTML = `<div><b>${i+1}. ${fmtMove(r)}</b><div class="small">p=${r.p.toFixed(3)}</div></div>
                    <div class="small">Drop ${["small","medium","large"][r.s]} ring</div>`;
    box.appendChild(el);
  });
}

function renderValue(payload){
  const value = payload.value || [];
  const el = document.getElementById("valueProbs");
  if(!value.length){
    el.textContent = "";
    return;
  }
  el.textContent = value.map((v,i)=>`P${i+1}: ${(v*100).toFixed(1)}%`).join("  |  ");
}

function renderHint(payload){
  const hint = payload.hint || null;
  const box = document.getElementById("hintBox");
  const txt = document.getElementById("hintText");
  if(!hint){
    box.style.display = "none";
    txt.textContent = "";
    return;
  }
  box.style.display = "block";
  txt.textContent = `Best move: ${fmtMove(hint)} (visits=${hint.visits || 0}, p=${(hint.policy_p||0).toFixed(3)})`;
}

function renderAll(payload){
  LAST_PAYLOAD = payload;
  renderBoard(payload);
  renderPalette(payload);
  renderStatus(payload);
  renderRecs(payload);
  renderValue(payload);
  renderHint(payload);

  // If game is over, clear selection to avoid confusion
  if(payload.result && payload.result.done){
    SELECTED_SIZE = null;
    toast("Game over. Start a new game any time.");
  }else{
    // keep toast as-is
  }
}

async function tryMove(r,c,s){
  try{
    toast("");
    const data = await api(`/api/move/${GAME_ID}`, "POST", {r,c,s});
    // after a move, clear tap selection (reduces misclicks on mobile)
    SELECTED_SIZE = null;
    renderAll(data);
  }catch(e){
    toast(e.message, true);
  }
}

async function newGame(reset=false){
  const players = parseInt(document.getElementById("playersSel").value, 10);
  const humans = parseInt(document.getElementById("humansSel").value, 10);
  const diff = parseInt(document.getElementById("diffInp").value, 10);
  const c_puct = parseFloat(document.getElementById("cpuctInp").value);

  if(humans > players){
    toast("Humans cannot exceed total players.", true);
    return;
  }
  if(players < 2 || players > 4){
    toast("Players must be 2..4.", true);
    return;
  }

  try{
    toast("");
    const data = await api("/api/new", "POST", {players, humans, diff, c_puct, reset, game_id: GAME_ID});
    GAME_ID = data.game_id;
    SELECTED_SIZE = null;
    renderAll(data);
  }catch(e){
    toast(e.message, true);
  }
}

async function hint(){
  if(!GAME_ID) return;
  try{
    toast("Computing hint...");
    const data = await api(`/api/hint/${GAME_ID}`, "POST", {});
    toast("");
    renderAll(data);
  }catch(e){
    toast(e.message, true);
  }
}

document.getElementById("newBtn").addEventListener("click", ()=>newGame(false));
document.getElementById("resetBtn").addEventListener("click", ()=>newGame(true));
document.getElementById("hintBtn").addEventListener("click", ()=>hint());
document.getElementById("diffInp").addEventListener("input", updateDiffLabel);
document.getElementById("playersSel").addEventListener("change", ()=>{
  // clamp humans to players
  const players = parseInt(document.getElementById("playersSel").value, 10);
  const humansSel = document.getElementById("humansSel");
  const humans = parseInt(humansSel.value, 10);
  if(humans > players){
    humansSel.value = String(players);
  }
});
updateDiffLabel();

(async function init(){
  await newGame(false);
})();
</script>
</body>
</html>
"""


# ============================================================
# API ROUTES
# ============================================================

@app.route("/")
def home():
    return render_template_string(PAGE_HTML)


@app.route("/api/new", methods=["POST"])
def api_new():
    body = request.get_json(force=True)
    players = int(body.get("players", 4))
    humans = int(body.get("humans", 1))
    diff = int(body.get("diff", 3))
    c_puct = float(body.get("c_puct", 1.6))
    reset = bool(body.get("reset", False))
    old_id = body.get("game_id")

    if not (2 <= players <= 4):
        return jsonify({"error": "players must be 2..4"}), 400
    if not (1 <= humans <= 4):
        return jsonify({"error": "humans must be 1..4"}), 400
    if humans > players:
        return jsonify({"error": "humans cannot exceed players"}), 400
    if diff not in DIFF_SIMS:
        return jsonify({"error": "diff must be 1..5"}), 400

    try:
        model, dev = ensure_model(players)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    sims = int(DIFF_SIMS[diff])
    hint_sims = max(400, sims)  # hint should be at least decent

    with LOCK:
        gid = old_id if (reset and old_id and old_id in GAMES) else str(uuid.uuid4())
        st = OtrioState.new(players)

        # If player 1 is not human (edge case), force humans>=1 always includes P1.
        # We'll keep P1 as human by design: humans are players 1..humans.
        cfg = {
            "players": players,
            "humans": humans,
            "diff": diff,
            "sims": sims,
            "hint_sims": hint_sims,
            "c_puct": c_puct,
            "topk": DEFAULT_TOPK,
            "hint": None,
            "state": st.to_dict(),
        }
        GAMES[gid] = cfg

    payload = compute_payload(st, humans=humans, model=model, dev=dev, topk=DEFAULT_TOPK, hint=None)
    payload["game_id"] = gid
    payload["config"] = {"players": players, "humans": humans, "diff": diff, "sims": sims, "c_puct": c_puct}
    return jsonify(payload)


@app.route("/api/move/<game_id>", methods=["POST"])
def api_move(game_id: str):
    body = request.get_json(force=True)
    r = int(body.get("r"))
    c = int(body.get("c"))
    s = int(body.get("s"))

    if not (0 <= r < 3 and 0 <= c < 3 and s in (0, 1, 2)):
        return jsonify({"error": "Invalid move coordinates or size."}), 400

    with LOCK:
        g = GAMES.get(game_id)
    if not g:
        return jsonify({"error": "game not found"}), 404

    st = OtrioState.from_dict(g["state"])
    players = int(g["players"])
    humans = int(g["humans"])

    try:
        model, dev = ensure_model(players)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    done, _ = st.terminal()
    if done:
        payload = compute_payload(st, humans=humans, model=model, dev=dev, topk=g["topk"], hint=g.get("hint"))
        payload["game_id"] = game_id
        return jsonify(payload)

    if not is_human_turn(st, humans):
        return jsonify({"error": "Not a human player's turn (bots are playing)."}), 400

    # Apply human move for the CURRENT player (could be P1..Phumans)
    try:
        st.apply_move((r, c, s))
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    # Clear any previous hint after a move
    g["hint"] = None

    # Let bots play until next human
    step_bots_until_next_human(st, humans=humans, model=model, dev=dev, sims=g["sims"], c_puct=g["c_puct"])

    with LOCK:
        g["state"] = st.to_dict()
        GAMES[game_id] = g

    payload = compute_payload(st, humans=humans, model=model, dev=dev, topk=g["topk"], hint=g.get("hint"))
    payload["game_id"] = game_id
    return jsonify(payload)


@app.route("/api/hint/<game_id>", methods=["POST"])
def api_hint(game_id: str):
    with LOCK:
        g = GAMES.get(game_id)
    if not g:
        return jsonify({"error": "game not found"}), 404

    st = OtrioState.from_dict(g["state"])
    players = int(g["players"])
    humans = int(g["humans"])

    try:
        model, dev = ensure_model(players)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    done, _ = st.terminal()
    if done:
        payload = compute_payload(st, humans=humans, model=model, dev=dev, topk=g["topk"], hint=g.get("hint"))
        payload["game_id"] = game_id
        return jsonify(payload)

    if not is_human_turn(st, humans):
        return jsonify({"error": "Hint is only available on a human player's turn."}), 400

    # Run MCTS for the current player (human) using hint_sims
    a, visits, _ = mcts_choose_action(st, model, dev, sims=int(g["hint_sims"]), c_puct=float(g["c_puct"]))
    mv = index_to_move(int(a))

    # Also show GRU policy prob for that move (nice UX)
    policy, _ = nn_policy_value(st, model, dev)
    hint = {
        "r": mv[0],
        "c": mv[1],
        "s": mv[2],
        "visits": int(visits[int(a)]),
        "policy_p": float(policy[int(a)]),
    }

    g["hint"] = hint
    with LOCK:
        GAMES[game_id] = g

    payload = compute_payload(st, humans=humans, model=model, dev=dev, topk=g["topk"], hint=hint)
    payload["game_id"] = game_id
    return jsonify(payload)


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)

    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)

    #ap.add_argument("--weights_p2", type=str, default=None, help="Weights for 2 players")
    #ap.add_argument("--weights_p3", type=str, default=None, help="Weights for 3 players")
    #ap.add_argument("--weights_p4", type=str, default=None, help="Weights for 4 players")

    args = ap.parse_args()

    #def maybe_load(players: int, w: Optional[str]):
    #    if not w:
    #        return
    #    if not os.path.exists(w):
    #        raise FileNotFoundError(f"weights_p{players} not found: {w}")
    #    model, dev = load_model_for_players(players, w, hidden=args.hidden, layers=args.layers, device_str=args.device)
    #    MODELS[players] = (model, dev)
    #    print(f"Loaded model for {players} players from: {w} (device={args.device}, hidden={args.hidden}, layers={args.layers})")

    #maybe_load(2, args.weights_p2)
    #maybe_load(3, args.weights_p3)
    #maybe_load(4, args.weights_p4)

    #if not MODELS:
    #    raise SystemExit("Provide at least one of: --weights_p2 / --weights_p3 / --weights_p4")

    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()