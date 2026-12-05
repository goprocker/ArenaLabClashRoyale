"""Real screen -> the same perceived state the simulator exposes.

  elixir : purple pixels along the calibrated bar -> 0..10
  hand   : template match of the 4 slot crops against templates/hand/<card_id>/*.png
  units  : YOLOv8n detector (models/units.pt, trained by live/train_yolo.py) -> tiles + side
  towers : rough HP from the width of the coloured health bar above each tower

The YOLO detector is a perception model (pixels -> boxes). It makes no gameplay decisions;
the policy is trained from random init in the simulator.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import numpy as np

from live.calibrate import COLS, ROWS, Calibration
from live.obs_builder import CARD_IDS, TOWER_POS, DeckTracker

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "templates" / "hand"
UNIT_MODEL = ROOT / "models" / "units.pt"
TPL_SIZE = (64, 80)

N_HAND_SLOTS = 4
# Elixir-purple hue band (OpenCV hue, 0..179); shared by the elixir reader and the HUD check.
ELIXIR_HUE_LO, ELIXIR_HUE_HI = 125, 170
# Tile row sampled for river water by screen_state (the river spans rows 15..17).
RIVER_ROW = 16.75
# A princess tower counts as destroyed once its roof colour stays below this fraction for
# ROOF_GONE_HOLD_S seconds (a single bad frame, e.g. a spell effect, must not kill it).
ROOF_GONE_FRAC = {"my": 0.05, "enemy": 0.02}
ROOF_GONE_HOLD_S = 1.5
# Badge fallback: cap on reported enemy troops, and the "bunched" test that decides whether a
# badge is reported as a spell-worthy troop (see Perceiver.__call__).
MAX_BADGE_UNITS = 40
BUNCH_RADIUS_TILES = 2.5
BUNCH_MIN_NEIGHBOURS = 4


# ------------------------------------------------------------------ elixir
def read_elixir(img: np.ndarray, cal: Calibration, n: int = 200) -> float:
    """Fraction of the bar (from the left) that is elixir-purple, x10."""
    (x0, y0), (x1, y1) = cal.elixir
    xs = np.linspace(x0, x1, n).astype(int).clip(0, img.shape[1] - 1)
    ys = np.linspace(y0, y1, n).astype(int).clip(0, img.shape[0] - 1)
    # sample a 3-px tall strip for robustness against the segment dividers
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    filled = np.zeros(n, dtype=bool)
    for dy in (-2, 0, 2):
        px = hsv[(ys + dy).clip(0, img.shape[0] - 1), xs]
        h, s, v = px[:, 0].astype(int), px[:, 1].astype(int), px[:, 2].astype(int)
        filled |= (h >= ELIXIR_HUE_LO) & (h <= ELIXIR_HUE_HI) & (s >= 70) & (v >= 90)
    # the bar fills left->right: take the last index where a mostly-filled run ends
    k = np.convolve(filled.astype(float), np.ones(5) / 5, mode="same") > 0.5
    idx = np.flatnonzero(k)
    frac = (idx[-1] + 1) / n if len(idx) else 0.0
    return round(min(10.0, frac * 10), 1)


# ------------------------------------------------------------------ hand
class HandMatcher:
    """Identify hand cards by template-matching slot crops against templates/hand/<card_id>/*.png."""

    def __init__(self, deck: list[str] | None = None, threshold: float = 0.55):
        self.threshold = threshold
        self.templates: list[tuple[str, np.ndarray]] = []
        if TEMPLATES.exists():
            for d in sorted(TEMPLATES.iterdir()):
                if d.is_dir() and (deck is None or d.name in deck):
                    for f in sorted(d.glob("*.png")):
                        self.templates.append((d.name, self._prep(cv2.imread(str(f)))))

    @staticmethod
    def _prep(crop):
        c = cv2.resize(crop, TPL_SIZE, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(c, (3, 3), 0).astype(np.float32)

    def match(self, crop: np.ndarray) -> tuple[str | None, float]:
        """Best (card_id, score); card_id is None if no template clears the threshold."""
        if not self.templates or crop.size == 0:
            return None, 0.0
        q = self._prep(crop)
        best, score = None, -1.0
        for name, t in self.templates:
            s = float(cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED)[0, 0])
            if s > score:
                best, score = name, s
        return (best, score) if score >= self.threshold else (None, score)


# ------------------------------------------------------------------ units
def norm_name(s: str) -> str:
    """Lower-case kebab form of a class name ("Mini P.E.K.K.A" -> "mini-p-e-k-k-a")."""
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


ALIASES = {
    "minipekka": "mini-pekka",
    "mini-p-e-k-k-a": "mini-pekka",
    "babydragon": "baby-dragon",
    "hogrider": "hog-rider",
    "skeletonarmy": "skeleton-army",
    "p-e-k-k-a": "pekka",
    "megaknight": "mega-knight",
    "royalgiant": "royal-giant",
    "electrowizard": "electro-wizard",
    "e-wiz": "electro-wizard",
    "icewizard": "ice-wizard",
    "magicarcher": "magic-archer",
    "elixircollector": "elixir-collector",
    "elixir-pump": "elixir-collector",
    "musk": "musketeer",
    "valk": "valkyrie",
}
SIDE_WORDS = {"my": ("ally", "friendly", "blue", "own", "player", "my"), "enemy": ("enemy", "opponent", "red", "opp")}


def class_to_card(name: str) -> tuple[str | None, str | None]:
    """Map a detector class name to (card_id | 'tower-*' | None, side | None)."""
    n = norm_name(name)
    side = None
    for sd, words in SIDE_WORDS.items():
        for w in words:
            if n.startswith(w + "-") or n.endswith("-" + w):
                side = sd
                n = re.sub(rf"(^{w}-|-{w}$)", "", n)
    if "tower" in n:
        return ("tower-king" if "king" in n else "tower-princess"), side
    n = ALIASES.get(n.replace("-", ""), ALIASES.get(n, n))
    return (n if n in CARD_IDS else None), side


def bar_side(img: np.ndarray, box) -> str:
    """Guess side from the health bar colour just above a box: blue = mine, red = enemy."""
    x0, y0, x1, y1 = map(int, box)
    h = max(4, (y1 - y0) // 4)
    roi = img[max(0, y0 - h) : y0 + h // 2, max(0, x0) : x1]
    if roi.size == 0:
        return "enemy"
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    strong = (s > 120) & (v > 120)
    blue = (strong & (hh >= 95) & (hh <= 125)).sum()
    red = (strong & ((hh <= 8) | (hh >= 170))).sum()
    return "my" if blue > red else "enemy"


class UnitDetector:
    """Optional YOLO unit detector; a no-op (``ok`` False) when models/units.pt is absent."""

    def __init__(self, path: str | Path = UNIT_MODEL, conf: float = 0.35):
        self.ok = Path(path).exists()
        self.conf = conf
        if self.ok:
            from ultralytics import YOLO

            self.model = YOLO(str(path))
            self.names = self.model.names

    def detect(self, img: np.ndarray, cal: Calibration) -> tuple[list[dict], list[dict]]:
        """Detect (units, towers) as dicts with card, side, tile x/y, hp, conf and pixel box."""
        if not self.ok:
            return [], []
        res = self.model.predict(img, conf=self.conf, imgsz=640, verbose=False)[0]
        units, towers = [], []
        boxes = res.boxes
        # All three are per-box columns of the same result, so their lengths always match.
        for box, c, cf in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy(), strict=True):
            card, side = class_to_card(self.names[int(c)])
            if card is None:
                continue
            side = side or bar_side(img, box)
            bx, by = (box[0] + box[2]) / 2, box[3] - (box[3] - box[1]) * 0.15  # near the feet
            tx, ty = cal.px_to_tile(bx, by)
            d = {
                "card": card,
                "side": side,
                "x": float(np.clip(tx, 0, COLS)),
                "y": float(np.clip(ty, 0, ROWS)),
                "hp": 1.0,
                "conf": float(cf),
                "box": box.tolist(),
            }
            (towers if card.startswith("tower") else units).append(d)
        return units, towers


# ------------------------------------------------------------------ towers
# Princess-tower HP bar geometry, in tiles relative to the tower centre: (x0, x1, y0, y1).
# Measured on a real 1080x2460 battle frame (bars are 136 px wide, anchored on the left).
TOWER_BAR = {"enemy": (-0.80, 1.56, -3.44, -2.92), "my": (-0.78, 1.52, -0.39, 0.0)}


def tower_bar_hp(img: np.ndarray, cal: Calibration, side: str, k: int) -> float | None:
    """Rough HP fraction of princess tower k (0 = left, 1 = right) from its coloured bar.
    Returns None when no clean, left-anchored bar is visible (covered by a dialog, or gone).
    King towers return None: their bar is hidden at full HP and its position is not measured yet."""
    if k == 2:
        return None
    x, y = TOWER_POS[side][k]
    bx0, bx1, by0, by1 = TOWER_BAR[side]
    (ax, ay), (bx, by) = cal.tile_to_px(x + bx0, y + by0), cal.tile_to_px(x + bx1, y + by1)
    roi = img[max(0, int(ay)) : int(by) + 1, max(0, int(ax)) : int(bx) + 1]
    if roi.shape[0] < 4 or roi.shape[1] < 20:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    strong = (s > 110) & (v > 110)
    col = strong & (((hh >= 95) & (hh <= 125)) if side == "my" else ((hh <= 8) | (hh >= 170)))
    cols = col.mean(0) > 0.4
    idx = np.flatnonzero(cols)
    w = roi.shape[1]
    # a real bar starts at the left edge and is one solid run
    if len(idx) < 3 or idx[0] > 0.08 * w or (idx[-1] - idx[0] + 1) - len(idx) > 0.15 * w:
        return None
    return float(np.clip((idx[-1] + 1) / w, 0, 1))


def tower_roof(img: np.ndarray, cal: Calibration, side: str, k: int) -> float:
    """Fraction of roof-coloured pixels (blue for us, red for the enemy) around tower k.
    Measured on real frames: about 0.16-0.20 (ours) / 0.10 (enemy) when standing, 0.0 for rubble."""
    x, y = TOWER_POS[side][k]
    (x0, y0), (x1, y1) = cal.tile_to_px(x - 1.3, y - 2.4), cal.tile_to_px(x + 1.3, y + 0.3)
    roi = img[max(0, int(y0)) : int(y1), max(0, int(x0)) : int(x1)]
    if roi.size == 0:
        return 1.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    col = (
        ((hh >= 100) & (hh <= 118) & (s > 120) & (v > 100))
        if side == "my"
        else (((hh >= 165) | (hh <= 6)) & (s > 120) & (v > 100))
    )
    return float(col.mean())


# ------------------------------------------------------------------ all together
class Perceiver:
    """Turn a captured frame into the perceived game state (elixir, hand, towers, units).

    Stateful across frames: it tracks the deck cycle and remembers destroyed towers."""

    def __init__(self, cal: Calibration, deck, unit_model: str | Path = UNIT_MODEL):
        self.cal = cal
        self.deck = list(deck)
        self.hand = HandMatcher(self.deck)
        self.units = UnitDetector(unit_model)
        self.tracker = DeckTracker(self.deck)
        self.towers = {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]}
        self.gone_since = {"my": [None, None], "enemy": [None, None]}
        self.unit_source = "detector" if self.units.ok else "badges"
        self.t_start = time.time()

    def reset_clock(self) -> None:
        """Reset match time, tower state and deck tracking for a new match."""
        self.t_start = time.time()
        self.towers = {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]}
        self.gone_since = {"my": [None, None], "enemy": [None, None]}
        self.tracker = DeckTracker(self.deck)

    @staticmethod
    def _badge_units(img: np.ndarray, cal: Calibration) -> list[dict]:
        """Enemy troops from their crimson level badges, used when no trained detector is available.

        The badge gives a position but not the troop type. Reported as Knights, any 3-4 troops look worth
        a Fireball and the policy burns ~30% of its elixir on spells against cheap goblins. So: report a
        cheap ground troop, unless 5+ are bunched within 2.5 tiles, where a spell really is a good trade.
        """
        units = [dict(u, label="enemy troop") for u in detect_badges(img, cal) if u["side"] == "enemy"]
        units = units[:MAX_BADGE_UNITS]
        if units:
            pts = np.array([(u["x"], u["y"]) for u in units])
            for u in units:
                close = int((np.hypot(pts[:, 0] - u["x"], pts[:, 1] - u["y"]) <= BUNCH_RADIUS_TILES).sum()) - 1
                u["card"] = "knight" if close >= BUNCH_MIN_NEIGHBOURS else "skeletons"
        return units

    def _update_towers_from_hud(self, img: np.ndarray, cal: Calibration) -> None:
        """Read tower HP bars and princess-tower roofs; a destroyed tower stays destroyed for the match."""
        now = time.time()
        for side in ("my", "enemy"):
            for k in range(3):
                if self.towers[side][k] <= 0:
                    continue
                hp = tower_bar_hp(img, cal, side, k)
                if hp is not None:
                    self.towers[side][k] = hp
                if k >= 2:  # only princess towers (0, 1) have a roof check
                    continue
                # princess tower gone? its roof colour disappears (must hold for a while)
                if tower_roof(img, cal, side, k) < ROOF_GONE_FRAC[side]:
                    self.gone_since[side][k] = self.gone_since[side][k] or now
                    if now - self.gone_since[side][k] > ROOF_GONE_HOLD_S:
                        self.towers[side][k] = 0.0
                else:
                    self.gone_since[side][k] = None

    def _update_towers_from_detector(self, towers_det: list[dict]) -> None:
        """A detector that sees towers can also tell us which ones are gone."""
        for side in ("my", "enemy"):
            for k, (tx, ty) in enumerate(TOWER_POS[side]):
                seen = any(np.hypot(d["x"] - tx, d["y"] - ty) < 2.5 for d in towers_det)
                if not seen and self.towers[side][k] < 0.25:
                    self.towers[side][k] = 0.0

    def __call__(self, img: np.ndarray) -> dict:
        """Perceive one frame; the result also carries the resolution-matched calibration as "cal"."""
        cal = (
            self.cal
            if tuple(self.cal.size) == (img.shape[1], img.shape[0])
            else self.cal.scaled_to(img.shape[1], img.shape[0])
        )
        t0 = time.perf_counter()
        elixir = read_elixir(img, cal)
        hand, scores = [], []
        for s in range(N_HAND_SLOTS):
            c, sc = self.hand.match(cal.hand_crop(img, s))
            hand.append(c)
            scores.append(sc)
        nxt = self.tracker.update(hand)
        units, towers_det = self.units.detect(img, cal)
        # Only trust arena readings while the battle HUD is on screen: result banners, menus and
        # tutorial dialogs otherwise produce junk tower values and phantom troops.
        hud = screen_state(img, cal)["hud"]
        if hud and not self.units.ok:
            units = self._badge_units(img, cal)
        if hud:
            self._update_towers_from_hud(img, cal)
        if towers_det:
            self._update_towers_from_detector(towers_det)
        return {
            "elixir": elixir,
            "hand": hand,
            "hand_scores": scores,
            "next_card": nxt,
            "time": time.time() - self.t_start,
            "towers": {k: list(v) for k, v in self.towers.items()},
            "units": units,
            "perceive_ms": (time.perf_counter() - t0) * 1000,
            "cal": cal,
        }


def draw_perception(img: np.ndarray, p: dict, fps: float | None = None) -> np.ndarray:
    """Debug overlay of a Perceiver result (units, hand matches, towers, timing) on a copy of ``img``."""
    out = img.copy()
    cal = p["cal"]
    for u in p["units"]:
        x0, y0, x1, y1 = map(int, u["box"])
        color = (255, 160, 0) if u["side"] == "my" else (0, 0, 255)
        if "label" in u:  # troop found by its level badge: bright ring on the badge, dot where it stands
            r = max(9, int(0.9 * (x1 - x0)))
            cv2.circle(out, ((x0 + x1) // 2, (y0 + y1) // 2), r, (0, 0, 0), 4)
            cv2.circle(out, ((x0 + x1) // 2, (y0 + y1) // 2), r, (0, 255, 255), 2)
            fx, fy = cal.tile_to_px(u["x"], u["y"])
            cv2.circle(out, (int(fx), int(fy)), 4, (0, 0, 255), -1)
            continue
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
        if "label" not in u:  # badge detections are just boxed; a trained detector also names the troop
            cv2.putText(
                out, f"{u['card']} ({u['x']:.0f},{u['y']:.0f})", (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
            )
    # Perceiver fills hand and hand_scores together, one entry per slot.
    for s, (c, sc) in enumerate(zip(p["hand"], p["hand_scores"], strict=True)):
        x, y = map(int, cal.hand[s])
        cv2.putText(
            out,
            f"{c or '?'} {sc:.2f}",
            (x - 40, y - int(cal.card_h / 2) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )
    lines = [
        f"elixir {p['elixir']:.1f}",
        f"next {p['next_card']}",
        f"t {p['time']:.0f}s",
        f"towers me {[f'{v:.2f}' for v in p['towers']['my']]}",
        f"enemy {[f'{v:.2f}' for v in p['towers']['enemy']]}",
        f"enemy troops seen {sum(u['side'] == 'enemy' for u in p['units'])}  perceive {p['perceive_ms']:.0f} ms",
    ]
    if fps is not None:
        lines.append(f"FPS {fps:.1f}")
    for i, ln in enumerate(lines):
        cv2.putText(out, ln, (10, 30 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, ln, (10, 30 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    return out


# ------------------------------------------------------------------ which screen is this?
def screen_state(img: np.ndarray, cal: Calibration, dialog_roi=None) -> dict:
    """Cheap colour checks, valid at any capture resolution (`cal` must match `img`).
      arena  : the river is visible where the calibration says it is -> we are on the battle screen
      hud    : the elixir bar (purple fill or its dark-blue track) is visible -> cards can be played
      dialog : a white tutorial speech bubble covers the lower arena (only meaningful when arena)
    The agent only acts when arena and hud are both true, so it can never tap in menus."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]
    pts = [cal.tile_to_px(x, RIVER_ROW) for x in np.linspace(5.2, 12.8, 40)]
    px = np.array([hsv[min(h - 1, int(y)), min(w - 1, int(x))] for x, y in pts]).astype(int)
    water = float(((px[:, 0] >= 88) & (px[:, 0] <= 105) & (px[:, 1] > 150) & (px[:, 2] > 150)).mean())
    (x0, y0), (x1, _y1) = cal.elixir
    xs = np.linspace(x0 + 0.014 * (x1 - x0), x1 - 0.014 * (x1 - x0), 80).astype(int).clip(0, w - 1)
    row = hsv[min(h - 1, int(y0)), xs].astype(int)
    bar = float(
        (
            ((row[:, 0] >= ELIXIR_HUE_LO) & (row[:, 0] <= ELIXIR_HUE_HI) & (row[:, 1] > 70))
            | ((row[:, 0] >= 100) & (row[:, 0] <= 120) & (row[:, 1] > 180) & (row[:, 2] < 190))
        ).mean()
    )
    bubble = 0.0
    if dialog_roi is not None:
        sx, sy = w / cal.d.get("device_size", cal.size)[0], h / cal.d.get("device_size", cal.size)[1]
        bx0, by0, bx1, by1 = dialog_roi
        b = hsv[int(by0 * sy) : int(by1 * sy), int(bx0 * sx) : int(bx1 * sx)]
        if b.size:
            bubble = float(((b[..., 1] < 35) & (b[..., 2] > 225)).mean())
    arena = water >= 0.8
    # the tutorial intro shows the bubble over a zoomed-out arena, so only part of the river lines up
    return {
        "arena": arena,
        "hud": bar >= 0.8,
        "dialog": bubble >= 0.7 and water >= 0.3,
        "water": water,
        "bar": bar,
        "bubble": bubble,
    }


# ------------------------------------------------------------------ troops from their level badges
def detect_badges(img: np.ndarray, cal: Calibration) -> list[dict]:
    """Find troops without a trained detector: every troop carries a small level badge, crimson for
    the enemy and blue for us. Returns unit dicts like UnitDetector (card type is unknown, so a
    generic ground troop is reported). Coarse on purpose: it gives the policy positions to react to."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    tile_w = abs(cal.tile_to_px(1, 16)[0] - cal.tile_to_px(0, 16)[0])
    lo, hi = 0.36 * tile_w, 0.80 * tile_w  # a badge is about 0.55 tile wide
    masks = {
        "enemy": ((hh >= 166) | (hh <= 3)) & (ss >= 150) & (vv >= 150),
        "my": (hh >= 100) & (hh <= 116) & (ss >= 150) & (vv >= 170),
    }
    # ignore the tower health bars and the towers themselves (same colours)
    blocked = np.zeros((h, w), bool)
    for side in ("my", "enemy"):
        for k, (tx, ty) in enumerate(TOWER_POS[side]):
            r = 2.1 if k < 2 else 2.6
            (x0, y0), (x1, y1) = (
                cal.tile_to_px(tx - r, ty - (3.9 if side == "enemy" else 2.6)),
                cal.tile_to_px(tx + r, ty + 1.6),
            )
            blocked[max(0, int(y0)) : int(y1), max(0, int(x0)) : int(x1)] = True
    units = []
    for side, mask in masks.items():
        m = (mask & ~blocked).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if not (lo <= bh <= hi) or bw < lo or area < 0.45 * lo * lo:
                continue
            if bw > hi:  # badge with its health bar attached: the badge is the left end
                bw = bh
            cx, cy = x + bw / 2, y + bh / 2
            tx, ty = cal.px_to_tile(cx, cy)
            ty += 1.3  # the badge floats above the troop's feet
            if not (0 <= tx <= COLS and 0.5 <= ty <= ROWS - 0.5):
                continue
            units.append(
                {
                    "card": "knight",
                    "side": side,
                    "x": float(tx),
                    "y": float(ty),
                    "hp": 1.0,
                    "conf": 0.5,
                    "box": [float(x), float(y), float(x + bw), float(y + bh)],
                }
            )
    return units
