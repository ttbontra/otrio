#!/usr/bin/env python3
"""
Otrio self-play simulator with MCTS that records training data into MySQL.

- Board: 3x3 cells, each cell has 3 size slots: 0=small, 1=medium, 2=large
- Each slot can hold at most one ring (nested per size).
- Each player has 3 rings of each size (9 total). Game length <= 18 turns.

Win conditions implemented (common Otrio rules):
1) "Same size" line: 3-in-a-row (row/col/diag) of the SAME size by a player.
2) "Otrio" in a single cell: player occupies all 3 sizes in ONE cell.
3) "One of each size" line: in a line, player can pick one of their rings per cell
   such that the sizes across the 3 cells are {0,1,2} in any order.
4) "Ascending/Descending" line: sizes across the 3 cells can be 0-1-2 or 2-1-0
   in line order (left->right, top->bottom, diag order).

Data stored per move:
- state_json (board + remaining pieces + current player)
- move_json (r,c,size)
- policy_json (MCTS visit counts over legal moves)
- mcts_value (root value estimate)
- target_value updated after game ends (+1 win / -1 loss / 0 draw from mover perspective)

Requires:
  pip install mysql-connector-python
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


# -----------------------------
# Otrio game environment
# -----------------------------

SIZES = (0, 1, 2)  # small, medium, large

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
Move = Tuple[int, int, int]  # (row, col, size)


@dataclasses.dataclass
class OtrioState:
    """
    board[r][c][size] = 0 empty, 1 player1 ring, 2 player2 ring
    remaining[player][size] = how many rings left of that size for player
    current_player = 1 or 2
    """

    board: List[List[List[int]]]
    remaining: Dict[Player, List[int]]
    current_player: Player
    turn: int = 0  # starts at 0

    @staticmethod
    def new() -> "OtrioState":
        board = [[[0 for _ in SIZES] for _ in range(3)] for _ in range(3)]
        remaining = {1: [3, 3, 3], 2: [3, 3, 3]}
        return OtrioState(board=board, remaining=remaining, current_player=1, turn=0)

    def clone(self) -> "OtrioState":
        return OtrioState(
            board=copy.deepcopy(self.board),
            remaining={1: self.remaining[1][:], 2: self.remaining[2][:]},
            current_player=self.current_player,
            turn=self.turn,
        )

    def legal_moves(self) -> List[Move]:
        p = self.current_player
        moves: List[Move] = []
        for r in range(3):
            for c in range(3):
                for s in SIZES:
                    if self.board[r][c][s] == 0 and self.remaining[p][s] > 0:
                        moves.append((r, c, s))
        return moves

    def apply_move(self, move: Move) -> None:
        r, c, s = move
        p = self.current_player
        if self.board[r][c][s] != 0:
            raise ValueError("Illegal move: slot already occupied")
        if self.remaining[p][s] <= 0:
            raise ValueError("Illegal move: no remaining ring of this size")

        self.board[r][c][s] = p
        self.remaining[p][s] -= 1
        self.turn += 1
        self.current_player = 2 if p == 1 else 1

    def is_full(self) -> bool:
        # max turns 18, but use board occupancy check
        for r in range(3):
            for c in range(3):
                for s in SIZES:
                    if self.board[r][c][s] == 0:
                        # might still be full if both players out of that size, but
                        # in Otrio with fixed counts, game ends when no legal moves remain.
                        return False
        return True

    def terminal_result(self) -> Optional[int]:
        """
        Returns:
          +1 if player 1 has won,
          -1 if player 2 has won,
           0 if draw,
          None if not terminal
        """
        w1 = self.check_win(1)
        w2 = self.check_win(2)

        if w1 and w2:
            # In standard play, simultaneous win shouldn't occur because only one move is placed,
            # but due to overlapping conditions, it can in theory. Treat as draw.
            return 0
        if w1:
            return +1
        if w2:
            return -1

        if len(self.legal_moves()) == 0:
            return 0
        return None

    def check_win(self, player: Player) -> bool:
        # Condition 2: "Otrio" in a single cell (all 3 sizes by same player)
        for r in range(3):
            for c in range(3):
                if all(self.board[r][c][s] == player for s in SIZES):
                    return True

        # Condition 1: same size line
        for s in SIZES:
            for line in LINES:
                if all(self.board[r][c][s] == player for (r, c) in line):
                    return True

        # Conditions 3 & 4: line using one chosen size per cell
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

            # Try all combinations (<= 27)
            for s0 in choices[0]:
                for s1 in choices[1]:
                    for s2 in choices[2]:
                        trip = (s0, s1, s2)

                        # Condition 3: one of each size (any order)
                        if set(trip) == {0, 1, 2}:
                            return True

                        # Condition 4: ascending/descending in line order
                        if trip == (0, 1, 2) or trip == (2, 1, 0):
                            return True

        return False

    def to_jsonable(self) -> dict:
        return {
            "board": self.board,
            "remaining": {
                "1": self.remaining[1],
                "2": self.remaining[2],
            },
            "current_player": self.current_player,
            "turn": self.turn,
        }

    def encode_compact(self) -> str:
        """
        Compact string encoding for storage/debugging.
        Format: 27 chars for board slots (0/1/2) + '|' + remaining + '|' + player
        """
        flat = []
        for r in range(3):
            for c in range(3):
                for s in SIZES:
                    flat.append(str(self.board[r][c][s]))
        rem = f"{''.join(map(str, self.remaining[1]))}{''.join(map(str, self.remaining[2]))}"
        return "".join(flat) + "|" + rem + "|" + str(self.current_player)


# -----------------------------
# MCTS (UCT)
# -----------------------------

class MCTSNode:
    __slots__ = ("state", "parent", "move", "children", "N", "W", "untried")

    def __init__(self, state: OtrioState, parent: Optional["MCTSNode"] = None, move: Optional[Move] = None):
        self.state = state
        self.parent = parent
        self.move = move
        self.children: Dict[Move, MCTSNode] = {}
        self.N = 0
        self.W = 0.0
        self.untried = state.legal_moves()

    def Q(self) -> float:
        return 0.0 if self.N == 0 else self.W / self.N


def rollout_random(state: OtrioState, root_player: Player) -> float:
    """
    Random playout until terminal.
    Returns value from root_player perspective: +1 win, 0 draw, -1 loss
    """
    st = state.clone()
    while True:
        res = st.terminal_result()
        if res is not None:
            # res is +1 if p1 wins, -1 if p2 wins
            if root_player == 1:
                return float(res)
            else:
                return float(-res)
        moves = st.legal_moves()
        if not moves:
            return 0.0
        st.apply_move(random.choice(moves))


def mcts_search(root_state: OtrioState, sims: int, c_puct: float, seed: Optional[int] = None) -> Tuple[Move, Dict[str, int], float]:
    """
    Returns:
      best_move
      policy_counts dict: move_key -> visit_count
      root_value estimate (mean)
    """
    if seed is not None:
        random.seed(seed)

    root = MCTSNode(root_state.clone())
    root_player = root_state.current_player

    def uct_select(node: MCTSNode) -> MCTSNode:
        best_score = -1e9
        best_child = None
        logN = math.log(node.N + 1)

        for mv, ch in node.children.items():
            # UCT: Q + c * sqrt(log(N_parent)/N_child)
            u = c_puct * math.sqrt(logN / (ch.N + 1e-9))
            score = ch.Q() + u
            if score > best_score:
                best_score = score
                best_child = ch
        return best_child

    for _ in range(sims):
        node = root

        # Selection
        while not node.untried and node.children:
            node = uct_select(node)

        # Expansion
        if node.untried:
            mv = node.untried.pop(random.randrange(len(node.untried)))
            next_state = node.state.clone()
            next_state.apply_move(mv)
            child = MCTSNode(next_state, parent=node, move=mv)
            node.children[mv] = child
            node = child

        # Simulation
        value = rollout_random(node.state, root_player=root_player)

        # Backprop
        while node is not None:
            node.N += 1
            # value always from root player's perspective
            node.W += value
            node = node.parent

    # Choose move by max visits
    if not root.children:
        # no legal moves
        raise RuntimeError("No children expanded; no legal moves?")

    best_move = max(root.children.items(), key=lambda kv: kv[1].N)[0]

    policy_counts: Dict[str, int] = {}
    for mv, ch in root.children.items():
        policy_counts[move_to_key(mv)] = ch.N

    root_value = root.Q()
    return best_move, policy_counts, root_value


def move_to_key(mv: Move) -> str:
    r, c, s = mv
    return f"{r},{c},{s}"


# -----------------------------
# MySQL storage
# -----------------------------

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
(game_id, turn_idx, player, state_compact, state_json, move_key, move_json, policy_json, mcts_value, terminal_after)
VALUES
(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
"""

UPDATE_GAME_RESULT_SQL = """
UPDATE otrio.otrio_games
SET winner=%s, result_code=%s, moves=%s
WHERE game_id=%s;
"""

UPDATE_TARGETS_SQL = """
UPDATE otrio.otrio_moves
SET target_value=%s
WHERE game_id=%s AND turn_idx=%s;
"""


def mysql_connect_from_env():
    """
    Uses env vars:
      MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE
    """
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


# -----------------------------
# Self-play loop
# -----------------------------

def play_one_game(conn, sims: int, c_puct: float, seed: Optional[int] = None) -> str:
    """
    Plays one self-play game (both sides MCTS) and writes:
      - otrio_games row
      - otrio_moves rows each turn
      - updates target_value for each move after result
      - updates game result
    Returns game_id
    """
    if seed is not None:
        random.seed(seed)

    game_id = str(uuid.uuid4())
    state = OtrioState.new()

    cur = conn.cursor()
    cur.execute(INSERT_GAME_SQL, (game_id, sims, float(c_puct)))

    # Keep turn records in memory so we can assign training targets at end
    move_records: List[Tuple[int, int]] = []  # (turn_idx, mover_player)

    while True:
        res = state.terminal_result()
        if res is not None:
            # finalize game
            # res: +1 p1 win, -1 p2 win, 0 draw
            if res == 0:
                winner = 0
            elif res == 1:
                winner = 1
            else:
                winner = 2

            total_moves = state.turn

            # update game row
            cur.execute(UPDATE_GAME_RESULT_SQL, (winner, int(res), total_moves, game_id))

            # update targets per move row
            # target_value from mover perspective:
            #   if draw => 0
            #   if mover is winner => +1 else -1
            for (turn_idx, mover) in move_records:
                if res == 0:
                    tv = 0.0
                else:
                    winner_player = 1 if res == 1 else 2
                    tv = 1.0 if mover == winner_player else -1.0
                cur.execute(UPDATE_TARGETS_SQL, (tv, game_id, turn_idx))

            conn.commit()
            cur.close()
            return game_id

        # It's current player's turn to choose a move (MCTS from this position)
        player_to_move = state.current_player
        state_before = state.clone()

        best_move, policy_counts, root_value = mcts_search(
            root_state=state,
            sims=sims,
            c_puct=c_puct,
            seed=None,
        )

        # apply chosen move
        state.apply_move(best_move)

        # After move, check if terminal (to store terminal_after flag)
        terminal_after = 1 if (state.terminal_result() is not None) else 0

        turn_idx = state_before.turn
        move_key = move_to_key(best_move)

        # Persist move row
        cur.execute(
            INSERT_MOVE_SQL,
            (
                game_id,
                turn_idx,
                player_to_move,
                state_before.encode_compact(),
                json.dumps(state_before.to_jsonable()),
                move_key,
                json.dumps({"r": best_move[0], "c": best_move[1], "s": best_move[2]}),
                json.dumps(policy_counts),
                float(root_value),
                int(terminal_after),
            ),
        )

        move_records.append((turn_idx, player_to_move))


def run_selfplay(conn, games: int, sims: int, c_puct: float, seed: Optional[int] = None) -> None:
    start = time.time()
    for i in range(games):
        gid = play_one_game(conn, sims=sims, c_puct=c_puct, seed=(None if seed is None else seed + i))
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - start
            print(f"[{i+1}/{games}] saved game_id={gid} elapsed={elapsed:.1f}s")


# -----------------------------
# CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100, help="number of self-play games to generate")
    ap.add_argument("--sims", type=int, default=300, help="MCTS simulations per move")
    ap.add_argument("--c_puct", type=float, default=1.4, help="UCT exploration constant")
    ap.add_argument("--seed", type=int, default=None, help="random seed (optional)")
    args = ap.parse_args()

    conn = mysql_connect_from_env()
    try:
        mysql_init_schema(conn)
        run_selfplay(conn, games=args.games, sims=args.sims, c_puct=args.c_puct, seed=args.seed)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
