"""Build the exact same observation + legal mask the simulator produces, from perceived state.

Perceived state (all in the player's frame, tile units, y=0 = enemy back line):
    elixir: float 0..10
    hand: [card_id x4]  (None if unknown)
    next_card: card_id or None
    time: seconds since battle start
    towers: {"my": [L, R, K], "enemy": [L, R, K]}  hp fractions, 0 = destroyed
    units: [{"card": card_id, "side": "my"|"enemy", "x": float, "y": float, "hp": 0..1}]
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_meta = json.loads((ROOT / "config" / "cards.json").read_text())
CARD_IDS: list[str] = _meta["card_ids"]
CARD_META: dict = _meta["card_meta"]
CARD_INDEX = {c: i + 1 for i, c in enumerate(CARD_IDS)}
PRINCESS_ID, KING_ID = len(CARD_IDS) + 1, len(CARD_IDS) + 2

COLS, ROWS, TILES, SLOTS = 18, 32, 576, 4
MAX_ENTITIES, ENT_FEATS, GLOBAL_FEATS = 64, 6, 15
OBS_DIM = MAX_ENTITIES * ENT_FEATS + GLOBAL_FEATS
N_ACTIONS = 1 + SLOTS * TILES
G = MAX_ENTITIES * ENT_FEATS

TOWER_POS = {  # player frame: my towers at the bottom
    "my": [(3.5, 25.5), (14.5, 25.5), (9.0, 29.5)],
    "enemy": [(3.5, 6.5), (14.5, 6.5), (9.0, 2.5)],
}
SIDES = ("my", "enemy")

# Game rules mirrored from the simulator (seconds / elixir units).
MAX_ELIXIR = 10.0
MATCH_SECONDS = 300.0
OVERTIME_START_S = 180.0
DOUBLE_ELIXIR_S = 120.0
TRIPLE_ELIXIR_S = 240.0
MAX_ELIXIR_MULT = 3
RIVER_Y = 16.0
KING_EXCLUSION_RADIUS = 4.5
PRINCESS_EXCLUSION_RADIUS = 3.0
COST_TOLERANCE = 1e-4


def elixir_mult(t: float) -> int:
    """Elixir generation multiplier at match time t (1x, then 2x, then 3x)."""
    if t >= TRIPLE_ELIXIR_S:
        return 3
    if t >= DOUBLE_ELIXIR_S:
        return 2
    return 1


def _finite(v: Any, lo: float, hi: float, default: float) -> float:
    """Coerce a perceived number to a finite float in [lo, hi]; screen reading can return junk."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return min(max(f, lo), hi)


def sanitize_state(p: dict[str, Any]) -> dict[str, Any]:
    """Validate and clamp a perceived state before it reaches the policy.

    Perception reads pixels, so every field is treated as untrusted: numbers are clamped to their
    legal range, unknown card ids and sides are dropped, and missing towers count as destroyed.
    """
    towers = p.get("towers") or {}
    clean_towers = {}
    for side in SIDES:
        hp = list(towers.get(side) or [])[:3]
        hp += [0.0] * (3 - len(hp))
        clean_towers[side] = [_finite(h, 0.0, 1.0, 0.0) for h in hp]
    hand = list(p.get("hand") or [])[:SLOTS]
    hand += [None] * (SLOTS - len(hand))
    units = []
    for u in p.get("units") or []:
        if not isinstance(u, dict) or u.get("card") not in CARD_INDEX or u.get("side") not in SIDES:
            continue
        units.append(
            {
                "card": u["card"],
                "side": u["side"],
                "x": _finite(u.get("x"), 0.0, COLS, COLS / 2),
                "y": _finite(u.get("y"), 0.0, ROWS, ROWS / 2),
                "hp": _finite(u.get("hp", 1.0), 0.0, 1.0, 1.0),
            }
        )
    next_card = p.get("next_card")
    return {
        "elixir": _finite(p.get("elixir"), 0.0, MAX_ELIXIR, 0.0),
        "time": _finite(p.get("time", 0.0), 0.0, MATCH_SECONDS, 0.0),
        "towers": clean_towers,
        "hand": [c if c in CARD_INDEX else None for c in hand],
        "next_card": next_card if next_card in CARD_INDEX else None,
        "units": units,
    }


def build_obs(p: dict[str, Any]) -> np.ndarray:
    """Encode a perceived state as the simulator's 399-float observation (see module docstring)."""
    p = sanitize_state(p)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    ents = []
    for side_name in SIDES:
        for k, hp in enumerate(p["towers"][side_name]):
            if hp > 0:
                x, y = TOWER_POS[side_name][k]
                ents.append((KING_ID if k == 2 else PRINCESS_ID, 0 if side_name == "my" else 1, x, y, hp))
    ents.extend((CARD_INDEX[u["card"]], 0 if u["side"] == "my" else 1, u["x"], u["y"], u["hp"]) for u in p["units"])
    for i, (t, s, x, y, hp) in enumerate(ents[:MAX_ENTITIES]):
        obs[i * ENT_FEATS : (i + 1) * ENT_FEATS] = (t, s, x / COLS, y / ROWS, hp, 1)
    t = p["time"]
    obs[G] = p["elixir"] / MAX_ELIXIR
    obs[G + 1] = t / MATCH_SECONDS
    obs[G + 2] = 1.0 if t >= OVERTIME_START_S else 0.0
    obs[G + 3] = elixir_mult(t) / MAX_ELIXIR_MULT
    obs[G + 4 : G + 7] = p["towers"]["my"]
    obs[G + 7 : G + 10] = p["towers"]["enemy"]
    for k in range(SLOTS):
        obs[G + 10 + k] = CARD_INDEX.get(p["hand"][k], 0) if p["hand"][k] else 0
    obs[G + 14] = CARD_INDEX.get(p["next_card"] or "", 0)
    return obs


def troop_grid(enemy_alive: list[bool]) -> np.ndarray:
    """Replicates canDeployTroopAt + nearEnemyTower from the sim (player side).
    enemy_alive: [left princess, right princess, king] booleans."""
    g = np.zeros((ROWS, COLS), dtype=bool)
    open_left, open_right = not enemy_alive[0], not enemy_alive[1]
    for row in range(ROWS):
        y = row + 0.5
        if abs(y - RIVER_Y) < 1:
            continue  # river
        for col in range(COLS):
            x = col + 0.5
            if y > RIVER_Y:
                g[row, col] = True
                continue
            if not (open_left if x < COLS / 2 else open_right):
                continue
            bad = False
            for k, (tx, ty) in enumerate(TOWER_POS["enemy"]):
                radius = KING_EXCLUSION_RADIUS if k == 2 else PRINCESS_EXCLUSION_RADIUS
                if enemy_alive[k] and np.hypot(tx - x, ty - y) < radius:
                    bad = True
            g[row, col] = not bad
    return g


def build_mask(obs: np.ndarray) -> np.ndarray:
    """Legal-action mask from an observation vector (same as the server's)."""
    m = np.zeros(N_ACTIONS, dtype=bool)
    m[0] = True
    elixir = obs[G] * MAX_ELIXIR
    alive = [obs[G + 7 + k] > 0 for k in range(3)]
    tg = troop_grid(alive).reshape(-1)
    for s in range(SLOTS):
        idx = int(obs[G + 10 + s])
        if idx < 1 or idx > len(CARD_IDS):
            continue
        meta = CARD_META[CARD_IDS[idx - 1]]
        if meta["cost"] > elixir + COST_TOLERANCE:
            continue
        m[1 + s * TILES : 1 + (s + 1) * TILES] = True if meta["kind"] == "spell" else tg
    return m


class DeckTracker:
    """Infers the next card from the 8-card deck and the cycle (played card -> back of queue)."""

    def __init__(self, deck: list[str]) -> None:
        self.deck = list(deck)
        self.hand: list[str | None] = [None] * 4
        self.queue: list[str] = []

    def update(self, hand: list[str | None]) -> str | None:
        """Record the current hand; returns the predicted next card (None until the cycle is known)."""
        if None in hand:
            return self.queue[0] if self.queue else None
        if self.hand == [None] * 4 or not self.queue:
            self.queue = [c for c in self.deck if c not in hand]
        else:
            for old, new in zip(self.hand, hand, strict=True):
                if old and new and old != new:
                    if new in self.queue:
                        self.queue.remove(new)
                    if old not in self.queue:
                        self.queue.append(old)
        self.hand = list(hand)
        return self.queue[0] if self.queue else None
