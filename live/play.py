"""Stage 5: live play on the phone/emulator.

    python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run     # draw intent, never tap
    python -m live.play --ckpt checkpoints/ppo/final.pt               # tap for real

ONLY use Training Camp or Friendly Battles, on a secondary account.
Loop: capture -> perceive -> obs/mask (same encoding as the sim) -> policy -> (re-check elixir) ->
tap card slot, then tile. At most one action every --min-interval seconds (0.5 s).
Keys in the window: q quit, c reset battle clock (press at battle start), p pause/unpause tapping.
Every decision is logged to runs/live.jsonl (action, confidence, latency) for the dashboard.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch

from agent.common import EVAL_TEMPS, load_policy
from live.calibrate import Calibration
from live.device import Tapper, open_capture, pick_serial
from live.obs_builder import CARD_META, build_mask, build_obs
from live.perception import Perceiver, draw_perception, read_elixir, screen_state

ROOT = Path(__file__).resolve().parent.parent
LIVE_LOG = ROOT / "runs" / "live.jsonl"
LIVE_FRAME = ROOT / "runs" / "live_frame.jpg"  # latest annotated phone frame, for the dashboard
LIVE_STATE = ROOT / "runs" / "live_state.json"  # latest perception + model output, for the dashboard
UNLABELED = ROOT / "templates" / "unlabeled"  # crops of hand cards the matcher did not recognise
LIVE_PID = ROOT / "runs" / "live.pid"  # pid of the running agent (the launcher checks it)
LIVE_STOP = ROOT / "runs" / "live.stop"  # touch this file to stop a --no-window run
DEFAULT_DECK = "knight,archers,giant,fireball,musketeer,mini-pekka,baby-dragon,arrows"
TILES, COLS, ROWS = 576, 18, 32
VIEW_MAX_H = 900  # annotated frames are downscaled to at most this height for display/streaming
STREAM_FPS, MAP_FPS = 15, 6  # dashboard MJPEG rates for the phone view and the placement map
# A battle screen after this many seconds of menus is a new match: reset clock, towers and deck memory.
NEW_MATCH_GAP_S = 8
DISMISS_INTERVAL_S = 1.2  # min seconds between taps on tutorial speech bubbles
UNLABELED_INTERVAL_S, MAX_UNLABELED = 4, 60  # how often / how many unknown hand crops to save per run
MY_HALF_ROW = 16.5  # tile rows below this (larger y) are my side of the river
# --reserve is ignored in an emergency: an enemy this deep, this many enemies on my side, or elixir this full.
EMERGENCY_ROW, EMERGENCY_ENEMIES, EMERGENCY_ELIXIR = 21.0, 4, 9.5


def draw_intent(
    img: np.ndarray,
    cal: Calibration,
    action: int,
    p: np.ndarray,
    card: str | None,
    conf: float,
    lat_ms: float,
    dry: bool,
) -> np.ndarray:
    """Draw the chosen action (card slot -> tile arrow) or "wait" plus latency onto ``img`` in place."""
    out = img
    if action > 0:
        slot, t = (action - 1) // TILES, (action - 1) % TILES
        col, row = t % COLS, t // COLS
        sx, sy = map(int, cal.hand[slot])
        cv2.rectangle(
            out,
            (int(sx - cal.card_w / 2), int(sy - cal.card_h / 2)),
            (int(sx + cal.card_w / 2), int(sy + cal.card_h / 2)),
            (0, 255, 255),
            4,
        )
        corners = [cal.tile_to_px(col + dx, row + dy) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
        cv2.polylines(out, [np.int32(corners)], True, (0, 255, 255), 3)
        tx, ty = map(int, cal.tile_center_px(col, row))
        cv2.arrowedLine(out, (sx, int(sy - cal.card_h / 2)), (tx, ty), (0, 255, 255), 2, tipLength=0.04)
        label = f"{card} -> ({col},{row})  p_play {1 - p[0]:.2f} tile {conf:.2f}"
    else:
        label = f"wait  p_wait {p[0]:.2f}"
    label += f"  |  {lat_ms:.0f} ms  {'DRY-RUN' if dry else 'LIVE'}"
    y = out.shape[0] - 20
    cv2.putText(out, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
    cv2.putText(out, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


STREAM_PORT = 8502
# phone-deck card -> the training-deck card the policy should be shown in its place
HAND_ALIAS = {"minions": "baby-dragon"}


class Streamer:
    """Tiny MJPEG server (http://127.0.0.1:8502/phone and /map) so the dashboard shows smooth
    video straight from the agent instead of reloading a file once a second."""

    def __init__(self, port: int = STREAM_PORT):
        self.frames, self.seq, self.cond, self.ok = {}, {}, threading.Condition(), False
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                name = self.path.split("?")[0].strip("/")
                if name not in ("phone", "map"):
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with outer.cond:  # wait for a new frame; resend the last one every second as keep-alive
                            outer.cond.wait_for(lambda last=last: outer.seq.get(name, 0) != last, timeout=1.0)
                            data, last = outer.frames.get(name), outer.seq.get(name, 0)
                        if data is None:
                            continue
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(data)).encode()
                            + b"\r\n\r\n"
                            + data
                            + b"\r\n"
                        )
                except OSError:
                    pass  # viewer went away

        try:
            self.srv = ThreadingHTTPServer(("127.0.0.1", port), H)
            self.srv.daemon_threads = True
            threading.Thread(target=self.srv.serve_forever, daemon=True).start()
            self.ok = True
        except OSError as e:
            print(f"[stream] port {port} unavailable ({e}); the dashboard will fall back to snapshots", flush=True)

    def push(self, name: str, img: np.ndarray, quality: int = 78) -> None:
        """JPEG-encode ``img`` and hand it to every viewer of stream ``name``."""
        if not self.ok:
            return
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with self.cond:
                self.frames[name] = buf.tobytes()
                self.seq[name] = self.seq.get(name, 0) + 1
                self.cond.notify_all()


_BRIDGE_COLS = (2, 3, 4, 13, 14, 15)
_TOWERS = [  # (col0, row0, col1, row1, mine?)
    (2, 5, 5, 8, False),
    (13, 5, 16, 8, False),
    (7, 1, 11, 5, False),
    (2, 24, 5, 27, True),
    (13, 24, 16, 27, True),
    (7, 27, 11, 31, True),
]


def render_map(tile_probs=None, chosen: tuple[int, int] | None = None, enemies=(), cell: int = 14) -> np.ndarray:
    """Placement map as an image: 18x32 tiles, darker blue = more likely tile for the shown card.
    Colours are scaled to the most likely tile. Top = enemy side."""
    w, h = COLS * cell, ROWS * cell
    img = np.full((h, w, 3), (234, 243, 238), np.uint8)  # light arena background (BGR)
    if tile_probs is not None:
        pr = np.asarray(tile_probs, np.float32).reshape(ROWS, COLS)
        t = np.clip(pr / max(float(pr.max()), 1e-6), 0, 1) ** 0.6
        lo, hi = np.array([234, 243, 238], np.float32), np.array([156, 81, 8], np.float32)  # -> #08519c
        for r, c in zip(*np.nonzero(pr > 0.002), strict=True):  # row/col index arrays of equal length
            col = (lo + (hi - lo) * t[r, c]).astype(int).tolist()
            cv2.rectangle(img, (c * cell, r * cell), ((c + 1) * cell - 1, (r + 1) * cell - 1), col, -1)
    for r in (15, 16):  # river, with gaps at the bridges
        for c in range(COLS):
            if c not in _BRIDGE_COLS:
                roi = img[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
                roi[:] = (0.45 * roi + 0.55 * np.array([229, 178, 127])).astype(np.uint8)
    for k in range(1, COLS):
        cv2.line(img, (k * cell, 0), (k * cell, h), (215, 224, 219), 1)
    for k in range(1, ROWS):
        cv2.line(img, (0, k * cell), (w, k * cell), (215, 224, 219), 1)
    for c0, r0, c1, r1, mine in _TOWERS:
        cv2.rectangle(img, (c0 * cell, r0 * cell), (c1 * cell, r1 * cell), (224, 125, 37) if mine else (71, 70, 236), 2)
    for ex, ey in enemies:  # enemy troops the agent currently sees
        cv2.circle(img, (int(ex * cell), int(ey * cell)), 5, (255, 255, 255), -1)
        cv2.circle(img, (int(ex * cell), int(ey * cell)), 4, (60, 50, 225), -1)
    if chosen is not None:
        c, r = chosen
        cv2.rectangle(img, (c * cell - 2, r * cell - 2), ((c + 1) * cell + 1, (r + 1) * cell + 1), (0, 0, 0), 3)
        cv2.rectangle(img, (c * cell - 2, r * cell - 2), ((c + 1) * cell + 1, (r + 1) * cell + 1), (0, 220, 255), 1)
    return img


def publish(view: np.ndarray, state: dict) -> None:
    """Atomically write the annotated frame + model state for dashboard/app.py."""
    sc = min(1.0, VIEW_MAX_H / view.shape[0])
    tmp = LIVE_FRAME.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), cv2.resize(view, None, fx=sc, fy=sc), [cv2.IMWRITE_JPEG_QUALITY, 80])
    tmp.replace(LIVE_FRAME)
    tmp = LIVE_STATE.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(state))
    tmp.replace(LIVE_STATE)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for live play."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--dismiss-tutorial",
        action="store_true",
        help="tap away the tutorial King's speech bubbles during a battle (live mode only)",
    )
    ap.add_argument(
        "--no-window",
        action="store_true",
        help="headless: watch it in the dashboard instead; stop with `touch runs/live.stop`",
    )
    ap.add_argument("--publish-hz", type=float, default=4.0, help="how often the dashboard frame/state is refreshed")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--deck", default=DEFAULT_DECK, help="comma list, or 'auto' = every card that has templates")
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto")
    ap.add_argument("--min-interval", type=float, default=0.5)
    ap.add_argument("--tap-gap", type=float, default=0.08, help="seconds between the card tap and the tile tap")
    ap.add_argument(
        "--reserve",
        type=float,
        default=0.0,
        help="hand-written guard, not learned: keep this much elixir after a play unless it is an emergency "
        "(enemy within reach of my towers, 4+ enemies on my side, or elixir nearly full). 0 = off",
    )
    return ap


def _infer_action(
    policy: torch.nn.Module, p: dict
) -> tuple[int, np.ndarray, float, torch.Tensor | None, torch.Tensor | None]:
    """Run policy inference on perceived state, aliasing unseen cards to trained ones."""
    mask = build_mask(build_obs(p))
    seen = {c for c in p["hand"] if c}
    alias = {k: v for k, v in HAND_ALIAS.items() if v not in seen}
    obs = build_obs(
        dict(
            p,
            hand=[alias.get(c, c) for c in p["hand"]],
            next_card=alias.get(p["next_card"], p["next_card"]),
        )
    )
    obs_t, mask_t = torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]
    a_t, q, c = policy.act(obs_t, mask_t, **EVAL_TEMPS)
    return int(a_t[0]), q[0].numpy(), float(c[0]), obs_t, mask_t


def _commit_action(
    action: int,
    p: dict,
    a: argparse.Namespace,
    paused: bool,
    last_action_t: float,
    cap: object,
    cal: Calibration,
    cal0: Calibration,
    tapper: Tapper | None,
) -> tuple[bool, str | None, str | None, int, float]:
    """Evaluate reserve/interval guards and tap card+tile if not dry-run."""
    on_my_half = [u["y"] for u in p["units"] if u["side"] == "enemy" and u["y"] > MY_HALF_ROW]
    n_enemy_my_half, deepest_enemy = len(on_my_half), max(on_my_half, default=0.0)
    if action <= 0:
        return False, None, None, n_enemy_my_half, deepest_enemy

    slot, t = (action - 1) // TILES, (action - 1) % TILES
    card = p["hand"][slot]
    emergency = (
        deepest_enemy >= EMERGENCY_ROW or n_enemy_my_half >= EMERGENCY_ENEMIES or p["elixir"] >= EMERGENCY_ELIXIR
    )
    skip_reason = None
    tapped = False
    if a.reserve > 0 and not emergency and p["elixir"] - CARD_META[card]["cost"] < a.reserve:
        skip_reason = f"keeping {a.reserve:g} elixir in reserve"
    elif time.time() - last_action_t < a.min_interval:
        skip_reason = "min-interval"
    elif paused:
        skip_reason = "paused"
    elif not a.dry_run and tapper is not None:
        fresh = cap.grab()
        active_cal = (
            cal
            if tuple(cal.size) == (fresh.shape[1], fresh.shape[0])
            else cal0.scaled_to(fresh.shape[1], fresh.shape[0])
        )
        el = read_elixir(fresh, active_cal)
        if el + 0.05 < CARD_META[card]["cost"]:
            skip_reason = f"elixir {el:.1f} < {CARD_META[card]['cost']}"
        else:
            sx, sy = cal0.to_device(*cal0.hand[slot])
            tx, ty = cal0.to_device(*cal0.tile_center_px(t % COLS, t // COLS))
            tapper.tap(sx, sy)
            time.sleep(a.tap_gap)
            tapper.tap(tx, ty)
            tapped = True
    return tapped, skip_reason, card, n_enemy_my_half, deepest_enemy


def _build_log_row(
    p: dict,
    action: int,
    card: str | None,
    probs: np.ndarray,
    conf: float,
    tapped: bool,
    dry_run: bool,
    skip_reason: str | None,
    n_enemy_my_half: int,
    deepest_enemy: float,
    in_battle: bool,
    scr: dict[str, bool],
    timings: tuple[float, float, float, float, float],
) -> dict:
    """Build one JSONL decision record."""
    t0, t_cap, t_per, t_model, t_end = timings
    lat = (t_end - t0) * 1000
    screen_name = (
        "battle"
        if in_battle
        else "dialog"
        if scr["dialog"]
        else "arena, no cards"
        if scr["arena"]
        else "not in a battle"
    )
    return {
        "ts": time.time(),
        "battle_t": round(p["time"], 2),
        "action": action,
        "card": card,
        "tile": list(_tile_xy(action)) if action else None,
        "p_play": float(1 - probs[0]),
        "tile_conf": conf,
        "elixir": p["elixir"],
        "hand": p["hand"],
        "units": len(p["units"]),
        "tapped": tapped,
        "dry_run": dry_run,
        "skip": skip_reason,
        "enemy_my_half": n_enemy_my_half,
        "enemy_deepest_row": round(deepest_enemy, 1),
        "in_battle": in_battle,
        "screen": screen_name,
        "latency_ms": {
            "capture": (t_cap - t0) * 1000,
            "perceive": (t_per - t_cap) * 1000,
            "model": (t_model - t_per) * 1000,
            "act": (t_end - t_model) * 1000,
            "total": lat,
        },
    }


def _tile_xy(action: int) -> tuple[int, int] | None:
    """(column, row) of the tile an action places on, or None for no-op."""
    if action <= 0:
        return None
    t = (action - 1) % TILES
    return t % COLS, t // COLS


def _load_launcher_cfg() -> dict:
    """config/launcher.json, or {} if it is missing or unreadable (tutorial dismissal is then off)."""
    try:
        return json.loads((ROOT / "config" / "launcher.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


class _LiveLoop:  # pragma: no cover - needs a phone streaming frames over scrcpy/adb
    """The capture -> perceive -> policy -> tap loop and the per-frame state it carries."""

    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.policy, self.meta = load_policy(ROOT / a.ckpt, torch.device("cpu"))
        serial = pick_serial(a.serial)
        self.cap = open_capture(serial, a.capture)
        self.tapper = None if a.dry_run else Tapper(serial)
        self.cal0 = Calibration.load()
        from live.perception import TEMPLATES

        deck = sorted(d.name for d in TEMPLATES.iterdir() if d.is_dir()) if a.deck == "auto" else a.deck.split(",")
        self.per = Perceiver(self.cal0, deck)
        self.streamer = Streamer()
        lcfg = _load_launcher_cfg()
        self.dialog_roi, self.dialog_tap = lcfg.get("tutorial_dialog_roi"), lcfg.get("taps", {}).get("tutorial_dialog")
        self.paused, self.last_action_t, self.fps, self.last = False, 0.0, 0.0, time.time()
        self.last_frame_t = self.last_pub = self.last_dismiss = 0.0
        self.last_unl, self.n_unl, self.last_on_battle_screen = 0.0, 0, 0.0
        self.last_stream = self.last_map = 0.0
        self.map_probs, self.map_card, self.map_slot = None, None, None

    def _wait_for_new_frame(self) -> None:
        if self.cap.name != "scrcpy":
            return
        t_wait = time.time()
        while self.cap.frame_time == self.last_frame_t and time.time() - t_wait < 0.1:
            time.sleep(0.003)
        self.last_frame_t = self.cap.frame_time

    def _track_match(self, scr: dict, in_battle: bool, p: dict) -> None:
        """Reset the battle clock when a battle screen appears after a long gap (a new match)."""
        if scr["arena"] or scr["dialog"] or in_battle:
            if time.time() - self.last_on_battle_screen > NEW_MATCH_GAP_S:
                self.per.reset_clock()
                p["time"], p["towers"] = 0.0, {k: list(v) for k, v in self.per.towers.items()}
            self.last_on_battle_screen = time.time()

    def _dismiss_tutorial(self, scr: dict) -> None:
        if not (scr["dialog"] and self.a.dismiss_tutorial and self.tapper and self.dialog_tap):
            return
        if time.time() - self.last_dismiss > DISMISS_INTERVAL_S:
            self.tapper.tap(*self.dialog_tap)
            self.last_dismiss = time.time()

    def _save_unlabeled(self, p: dict, img: np.ndarray, cal: Calibration) -> None:
        """Save crops of unrecognised hand cards so they can be labelled as new templates."""
        if time.time() - self.last_unl <= UNLABELED_INTERVAL_S or self.n_unl >= MAX_UNLABELED:
            return
        for k_slot, c_name in enumerate(p["hand"]):
            if c_name is None:
                UNLABELED.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(UNLABELED / f"{int(time.time())}_{k_slot}.png"), cal.hand_crop(img, k_slot))
                self.n_unl += 1
        self.last_unl = time.time()

    def _update_map(self, action: int, probs: np.ndarray, obs_t, mask_t, p: dict) -> None:
        """Push the tile-probability map for the chosen (or most likely) card to the stream."""
        if action > 0:
            show_slot = (action - 1) // TILES
        elif obs_t is not None and float(probs[1:].max()) > 0:
            show_slot = int(probs[1:].argmax())
        else:
            show_slot = None
        if show_slot is not None:
            with torch.no_grad():
                _, _, ctx = self.policy(obs_t, mask_t)
                tl = self.policy.tile_logits(ctx, torch.tensor([show_slot]))
                self.map_probs = torch.softmax(tl.float() / EVAL_TEMPS["tile_temp"], 1)[0].numpy()
            self.map_card, self.map_slot = p["hand"][show_slot], show_slot
        elif time.time() - self.last_on_battle_screen > 5:
            self.map_probs, self.map_card, self.map_slot = None, None, None
        enemies = [(u["x"], u["y"]) for u in p["units"] if u["side"] == "enemy"]
        self.streamer.push("map", render_map(self.map_probs, _tile_xy(action), enemies), quality=90)

    def _state(self, row: dict, probs: np.ndarray, p: dict) -> dict:
        """The dashboard state: the decision row plus model, map and capture details."""
        mp = self.map_probs
        return {
            **row,
            "mode": "DRY-RUN" if self.a.dry_run else "LIVE",
            "paused": self.paused,
            "ckpt": self.a.ckpt,
            "ckpt_meta": self.meta,
            "probs": [float(v) for v in probs],
            "hand_scores": [float(v) for v in p["hand_scores"]],
            "next_card": p["next_card"],
            "towers": p["towers"],
            "tile_slot": self.map_slot,
            "tile_card": self.map_card,
            "tile_probs": None if mp is None else [round(float(v), 4) for v in mp],
            "tile_max": None if mp is None else float(mp.max()),
            "tile_best": None if mp is None else [int(mp.argmax()) % COLS, int(mp.argmax()) // COLS],
            "loop_fps": self.fps,
            "capture": self.cap.name,
            "unit_detector": self.per.units.ok,
            "unit_source": self.per.unit_source,
            "stream": f"http://127.0.0.1:{STREAM_PORT}" if self.streamer.ok else None,
            "pid": os.getpid(),
        }

    def _handle_window(self, view: np.ndarray) -> bool:
        """Show the local window and handle its keys; False means the user pressed q."""
        s = min(1.0, VIEW_MAX_H / view.shape[0])
        cv2.imshow("cr-agent live (q quit, c clock, p pause)", cv2.resize(view, None, fx=s, fy=s))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            return False
        if k == ord("c"):
            self.per.reset_clock()
            print("battle clock reset")
        if k == ord("p"):
            self.paused = not self.paused
        return True

    def step(self, log) -> bool:
        """Run one frame of the loop; False means stop."""
        if LIVE_STOP.exists():
            LIVE_STOP.unlink(missing_ok=True)
            return False
        a = self.a
        self._wait_for_new_frame()
        t0 = time.perf_counter()
        img = self.cap.grab()
        t_cap = time.perf_counter()
        p = self.per(img)
        cal = p["cal"]
        t_per = time.perf_counter()
        action, probs, conf = 0, np.array([1.0, 0, 0, 0, 0]), 0.0
        scr = screen_state(img, cal, self.dialog_roi)
        in_battle = scr["hud"] and (scr["arena"] or any(c is not None for c in p["hand"]))
        self._track_match(scr, in_battle, p)
        self._dismiss_tutorial(scr)
        if in_battle:
            self._save_unlabeled(p, img, cal)
        obs_t = mask_t = None
        if in_battle and any(c is not None for c in p["hand"]):
            action, probs, conf, obs_t, mask_t = _infer_action(self.policy, p)
        t_model = time.perf_counter()
        tapped, skip_reason, card, n_enemy, deepest = _commit_action(
            action, p, a, self.paused, self.last_action_t, self.cap, cal, self.cal0, self.tapper
        )
        if action > 0 and skip_reason is None:
            self.last_action_t = time.time()
        t_end = time.perf_counter()
        lat = (t_end - t0) * 1000
        row = _build_log_row(
            p, action, card, probs, conf, tapped, a.dry_run, skip_reason, n_enemy, deepest, in_battle, scr,
            (t0, t_cap, t_per, t_model, t_end),
        )  # fmt: skip
        log.write(json.dumps(row) + "\n")
        log.flush()
        if action > 0 and skip_reason is None:
            print(
                f"[{p['time']:6.1f}s] {'TAP' if tapped else 'DRY'} {card:>12s} -> tile {row['tile']}  "
                f"p_play {row['p_play']:.2f} conf {conf:.2f}  {lat:.0f} ms"
            )
        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(1e-3, now - self.last)
        self.last = now
        view = draw_perception(img, p, self.fps)
        shown = action if skip_reason in (None, "min-interval") else 0
        view = draw_intent(view, cal, shown, probs, card, conf, lat, a.dry_run)
        if self.paused:
            cv2.putText(view, "PAUSED (p)", (10, view.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        if now - self.last_stream >= 1 / STREAM_FPS:
            self.last_stream = now
            sc = min(1.0, VIEW_MAX_H / view.shape[0])
            self.streamer.push("phone", cv2.resize(view, None, fx=sc, fy=sc))
        if now - self.last_map >= 1 / MAP_FPS:
            self.last_map = now
            self._update_map(action, probs, obs_t, mask_t, p)
        if now - self.last_pub >= 1.0 / a.publish_hz:
            self.last_pub = now
            publish(view, self._state(row, probs, p))
        return a.no_window or self._handle_window(view)

    def close(self) -> None:
        LIVE_PID.unlink(missing_ok=True)
        self.cap.close()
        if self.tapper:
            self.tapper.close()
        cv2.destroyAllWindows()


def main() -> None:  # pragma: no cover - needs a phone streaming frames over scrcpy/adb
    """CLI entry point: run the capture -> perceive -> policy -> tap loop until stopped."""
    a = _build_arg_parser().parse_args()
    print(
        "REMINDER: Training Camp / Friendly Battles only, on a secondary account. Automation can break Supercell's ToS."
    )
    loop = _LiveLoop(a)
    LIVE_LOG.parent.mkdir(exist_ok=True)
    LIVE_PID.write_text(str(os.getpid()))
    loop.streamer.push("map", render_map())
    LIVE_STOP.unlink(missing_ok=True)
    print(
        f"policy {a.ckpt} ({loop.meta}), capture={loop.cap.name}, "
        f"mode={'DRY-RUN' if a.dry_run else 'LIVE'}; press c at battle start"
    )
    with LIVE_LOG.open("a") as log:
        try:
            while loop.step(log):
                pass
        finally:
            loop.close()


if __name__ == "__main__":
    main()
