"""Open Clash Royale on the device, start a TRAINING match, and hand over to the agent.

    python -m live.launcher [--serial ...] [--dry-run]

Used by the dashboard's "Start match" button. It only ever presses buttons it has positively
recognised (templates in templates/ui/, regions in config/launcher.json):
  * result screen  -> OK
  * home screen WITH the "Training Progress ... to unlock multiplayer battles" banner -> Battle
    (while that banner shows, Battle starts a tutorial training match)
  * home screen WITHOUT that banner -> menu -> Training Camp. It never presses Battle there,
    because Battle would start a multiplayer match.
As soon as the arena is on screen it starts `live.play` (live, headless) and exits.
Progress is written to runs/launcher_status.json for the dashboard.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from live.calibrate import Calibration
from live.device import CAPTURE_ERRORS, ScreencapCapture, adb, pick_serial
from live.perception import screen_state

ROOT = Path(__file__).resolve().parent.parent
STATUS = ROOT / "runs" / "launcher_status.json"
UI = ROOT / "templates" / "ui"


def status(state: str, msg: str) -> None:
    """Atomically publish launcher progress for the dashboard and echo it to stdout."""
    STATUS.parent.mkdir(exist_ok=True)
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps({"ts": time.time(), "state": state, "msg": msg}))
    tmp.replace(STATUS)
    print(f"[launcher] {state}: {msg}", flush=True)


class Matcher:
    """Template matcher for the menu/UI buttons the launcher is allowed to press."""

    def __init__(self, cfg: dict):
        self.regions = cfg["templates"]
        self.tpl = {k: cv2.imread(str(UI / f"{k}.png")) for k in self.regions}
        self.size = cfg["frame_size"]

    def score(self, img: np.ndarray, name: str, margin: int = 8) -> float:
        """Best normalised match score of template ``name`` around its configured region."""
        t = self.tpl.get(name)
        if t is None:
            return 0.0
        if [img.shape[1], img.shape[0]] != self.size:
            img = cv2.resize(img, tuple(self.size))
        x0, y0, x1, y1 = self.regions[name]
        roi = img[max(0, y0 - margin) : y1 + margin, max(0, x0 - margin) : x1 + margin]
        if roi.shape[0] < t.shape[0] or roi.shape[1] < t.shape[1]:
            return 0.0
        return float(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED).max())

    def has(self, img: np.ndarray, name: str, thr: float = 0.75) -> bool:
        """True if template ``name`` is visible at its configured region."""
        return self.score(img, name) >= thr

    def locate(self, img: np.ndarray, name: str, region: list[int]) -> tuple[float, tuple[int, int] | None]:
        """Best match of a template anywhere inside region (frame coords) -> (score, (cx, cy)) in frame coords.
        Used for menu buttons whose position shifts as the account unlocks more menu entries."""
        t = self.tpl.get(name)
        if t is None:
            return 0.0, None
        if [img.shape[1], img.shape[0]] != self.size:
            img = cv2.resize(img, tuple(self.size))
        x0, y0, x1, y1 = region
        roi = img[max(0, y0) : y1, max(0, x0) : x1]
        if roi.shape[0] < t.shape[0] or roi.shape[1] < t.shape[1]:
            return 0.0, None
        res = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
        _, best, _, (bx, by) = cv2.minMaxLoc(res)
        return float(best), (max(0, x0) + bx + t.shape[1] // 2, max(0, y0) + by + t.shape[0] // 2)


AGENT_PID = ROOT / "runs" / "live.pid"
LAUNCHER_PID = ROOT / "runs" / "launcher.pid"


def _alive(pidfile: Path) -> bool:
    try:
        os.kill(int(pidfile.read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


def agent_running() -> bool:
    """True if the live agent process recorded in runs/live.pid is alive."""
    return _alive(AGENT_PID)


def start_agent(cfg: dict, serial: str, dry_run: bool) -> str:
    """Start `live.play` detached (logging to logs/live_auto.log) and return the checkpoint it uses."""
    ckpt = cfg.get("ckpt", "checkpoints/ppo/final.pt")
    if not (ROOT / ckpt).exists():
        ckpt = "checkpoints/bc/final.pt"
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "live.play",
        "--ckpt",
        ckpt,
        "--no-window",
        "--serial",
        serial,
        "--deck",
        cfg.get("deck", "auto"),
        "--dismiss-tutorial",
        "--reserve",
        str(cfg.get("reserve", 0)),
    ] + (["--dry-run"] if dry_run else [])
    (ROOT / "logs").mkdir(exist_ok=True)
    # Kept open on purpose: the detached agent inherits it as stdout and outlives this process.
    log = (ROOT / "logs" / "live_auto.log").open("a")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    AGENT_PID.write_text(str(proc.pid))  # mark it running at once, so a second click cannot start a duplicate
    return ckpt


def main() -> int:
    """CLI entry point; returns the process exit code."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial")
    ap.add_argument("--dry-run", action="store_true", help="start the agent in dry-run (no card taps)")
    ap.add_argument("--timeout", type=float, default=150)
    ap.add_argument(
        "--restart-agent",
        action="store_true",
        help="restart a running agent (needed after labelling new card templates)",
    )
    a = ap.parse_args()
    try:
        cfg = json.loads((ROOT / "config" / "launcher.json").read_text())
        serial = a.serial or cfg.get("serial") or pick_serial()
    except SystemExit as e:
        status("error", str(e))
        return 1
    cal = Calibration.load()
    m = Matcher(cfg)
    taps = cfg["taps"]

    def tap(name: str) -> None:
        adb("shell", "input", "tap", str(taps[name][0]), str(taps[name][1]), serial=serial)

    cap = ScreencapCapture(serial)

    # Only one Start match at a time: a second click must not fight the first.
    if _alive(LAUNCHER_PID) and int(LAUNCHER_PID.read_text()) != os.getpid():
        print("[launcher] another Start match is already in progress; leaving it alone", flush=True)
        return 0
    LAUNCHER_PID.write_text(str(os.getpid()))
    try:
        return run(a, cfg, serial, cal, m, tap, cap)
    finally:
        LAUNCHER_PID.unlink(missing_ok=True)


# Return values of the per-screen handlers below: CONTINUE = handled, grab the next frame;
# NOT_MINE = this handler does not apply to the screen; any int >= 0 = exit code, stop now.
CONTINUE, NOT_MINE = -1, None


@dataclass
class _Nav:
    """Menu-navigation state carried across frames by `run`."""

    a: argparse.Namespace
    cfg: dict
    serial: str
    m: Matcher
    tap: Callable[[str], None]
    ckpt: str
    tried_camp: int = 0
    battle_presses: int = 0
    menu_tapped: bool = False
    camp_scores: tuple[float, float] = (0.0, 0.0)

    def back(self) -> None:
        adb("shell", "input", "keyevent", "KEYCODE_BACK", serial=self.serial)


def _restart_or_start_agent(a, cfg, serial) -> str:
    """Stop a running agent if asked to, then make sure one is running; return the checkpoint in use."""
    # The agent is also the dashboard's live feed, so keep it running through the menus. It only
    # taps while a battle is on screen, so it cannot interfere with the launcher's menu taps.
    if a.restart_agent and agent_running():
        (ROOT / "runs" / "live.stop").touch()
        t_stop = time.time()
        while agent_running() and time.time() - t_stop < 5:
            time.sleep(0.2)
    if agent_running():
        return cfg.get("ckpt", "?")
    return start_agent(cfg, serial, a.dry_run)


def _on_battle_screen(nav: _Nav, scr: dict) -> int | None:
    # on the battle screen: river visible, or a tutorial dialog over it, or the elixir bar showing
    # (the agent re-checks every frame before it taps, so starting it early is harmless)
    if not (scr["arena"] or scr["dialog"] or scr["hud"]):
        return NOT_MINE
    if not agent_running():
        nav.ckpt = start_agent(nav.cfg, nav.serial, nav.a.dry_run)
    status(
        "in_battle",
        f"Match started. The agent ({nav.ckpt}) is playing" + (" in dry-run (no taps)." if nav.a.dry_run else "."),
    )
    return 0


def _on_dialogs(nav: _Nav, img: np.ndarray) -> int | None:
    if nav.m.has(img, "result_ok"):
        status("menu", "Closing the last match's result screen")
        nav.tap("result_ok")
        time.sleep(3)
        return CONTINUE
    if nav.m.has(img, "training_confirm", 0.85):
        status("menu", "Training Camp asks 'start a training match?': pressing OK (no rewards, not multiplayer)")
        nav.tap("training_confirm_ok")
        time.sleep(4)
        return CONTINUE
    return NOT_MINE


def _on_side_menu(nav: _Nav, img: np.ndarray) -> int | None:
    # The Training Camp entry moves down the side menu as the account unlocks more entries, so search the
    # whole menu panel instead of one fixed strip, and tap where it was found.
    panel = nav.cfg.get("menu_panel", [0, 250, nav.cfg["frame_size"][0], 2300])
    camp_on, camp_xy = nav.m.locate(img, "menu_training_camp", panel)
    camp_off, _ = nav.m.locate(img, "menu_training_camp_locked", panel)
    nav.camp_scores = (camp_on, camp_off)
    if max(camp_on, camp_off) < 0.8:  # side menu not open (the two button states score ~0.87 on each other)
        return NOT_MINE
    nav.menu_tapped = False
    if camp_off > camp_on:
        status(
            "error",
            "Training Camp is still locked in the menu. Not pressing Battle (it would start a multiplayer match).",
        )
        nav.back()
        return 2
    sx, sy = img.shape[1] / nav.cfg["frame_size"][0], img.shape[0] / nav.cfg["frame_size"][1]
    status("menu", f"Side menu open: pressing Training Camp at ({camp_xy[0]}, {camp_xy[1]})")
    adb("shell", "input", "tap", str(int(camp_xy[0] * sx)), str(int(camp_xy[1] * sy)), serial=nav.serial)
    time.sleep(2.5)
    return CONTINUE


def _on_menu_not_found(nav: _Nav, img: np.ndarray) -> int | None:
    if not nav.menu_tapped:
        return NOT_MINE
    # We pressed the menu button last time and still cannot find Training Camp. Pressing the menu button
    # again would close the menu (open/close/open/close), so save what the open menu looks like instead.
    nav.menu_tapped = False
    cv2.imwrite(str(ROOT / "runs" / "launcher_menu_debug.png"), img)
    nav.back()  # close whatever opened
    if nav.tried_camp >= 2:
        camp_on, camp_off = nav.camp_scores
        status(
            "error",
            "Opened the side menu but could not find the Training Camp entry "
            f"(best scores: camp {camp_on:.2f}, locked {camp_off:.2f}). Not pressing Battle. "
            "What the menu looked like: runs/launcher_menu_debug.png",
        )
        return 2
    time.sleep(1.5)  # then retry
    return CONTINUE


def _on_home(nav: _Nav, img: np.ndarray) -> int | None:
    if not nav.m.has(img, "home_nav"):
        return NOT_MINE
    if nav.m.has(img, "training_banner"):
        if nav.battle_presses >= 3:
            status(
                "error",
                "Pressed Battle 3 times and no match started. "
                "The game's tutorial probably wants another step first "
                "(follow the pointing hand on the phone, e.g. upgrade a card), then press Start match again.",
            )
            return 2
        nav.battle_presses += 1
        status("menu", "Home screen with the Training Progress banner: pressing Battle (a training match)")
        nav.tap("battle_button")
        time.sleep(4)
        return CONTINUE
    # Tutorial finished: Battle now means multiplayer. Use Training Camp from the menu instead.
    if nav.tried_camp >= 4:
        cv2.imwrite(str(ROOT / "runs" / "launcher_debug.png"), img)
        camp_on, camp_off = nav.camp_scores
        status(
            "error",
            "Opened the menu 4 times but no training match started. Not pressing Battle. Check the phone "
            f"(scores: camp {camp_on:.2f}, locked {camp_off:.2f}; screenshot in runs/launcher_debug.png).",
        )
        return 2
    nav.tried_camp += 1
    status("menu", "No training banner, so not pressing Battle. Opening the side menu for Training Camp")
    nav.tap("menu_button")
    nav.menu_tapped = True
    time.sleep(2)
    return CONTINUE


def _on_other_tab(nav: _Nav, img: np.ndarray) -> int | None:
    if not nav.m.has(img, "nav_battle_tab", 0.8):
        return NOT_MINE
    status("menu", "Another menu tab is open: switching to the Battle tab (the home screen)")
    nav.tap("nav_battle_tab")
    time.sleep(2.5)
    return CONTINUE


def run(a, cfg, serial, cal, m, tap, cap) -> int:
    """Drive the menus until a training match is on screen; returns the process exit code."""
    nav = _Nav(a=a, cfg=cfg, serial=serial, m=m, tap=tap, ckpt=_restart_or_start_agent(a, cfg, serial))
    status("opening", "Opening Clash Royale on the phone")
    adb("shell", "input", "keyevent", "KEYCODE_WAKEUP", serial=serial)
    adb("shell", "am", "start", "-n", cfg["activity"], serial=serial)
    handlers = (_on_dialogs, _on_side_menu, _on_menu_not_found, _on_home, _on_other_tab)
    t_end = time.time() + a.timeout
    img = None
    while time.time() < t_end:
        try:
            img = cap.grab()
        except CAPTURE_ERRORS as e:
            status("waiting", f"Could not read the screen yet ({e})")
            time.sleep(1)
            continue
        c = cal if tuple(cal.size) == (img.shape[1], img.shape[0]) else cal.scaled_to(img.shape[1], img.shape[0])
        result = _on_battle_screen(nav, screen_state(img, c, cfg.get("tutorial_dialog_roi")))
        for handler in handlers:
            if result is not NOT_MINE:
                break
            result = handler(nav, img)
        if result is NOT_MINE:
            status("waiting", "Waiting for a screen I recognise (loading, or a pop-up I won't press)")
            time.sleep(1)
        elif result != CONTINUE:
            return result
    if img is not None:  # the debug screenshot is optional
        with contextlib.suppress(cv2.error):
            cv2.imwrite(str(ROOT / "runs" / "launcher_debug.png"), img)
    status(
        "error",
        "Timed out on a screen I don't recognise (saved to runs/launcher_debug.png). "
        "Clear it on the phone, then press Start match again.",
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
