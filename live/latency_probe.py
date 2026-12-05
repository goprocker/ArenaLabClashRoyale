"""Measure end-to-end visual latency: issue a screen change over adb (open/close the
notification shade) and time until the captured frame reflects it. Includes the adb
command, device render, encode/transfer and decode. Also reports stream fps during motion."""

import argparse
import subprocess
import time

import numpy as np

from live.device import ADB, open_capture, pick_serial


def small(im: np.ndarray) -> np.ndarray:
    """Cheap 1/8-scale signed copy, so frame differences don't wrap around uint8."""
    return im[::8, ::8].astype(np.int16)


def main() -> None:
    """Run the probe on the connected device and print latency statistics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto")
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    serial = pick_serial(a.serial)
    cap = open_capture(serial, a.capture)
    sh = subprocess.Popen([ADB, "-s", serial, "shell"], stdin=subprocess.PIPE, text=True, bufsize=1)
    res, frames = [], set()
    for i in range(a.n):
        cmd = "expand-notifications" if i % 2 == 0 else "collapse"
        time.sleep(1.2)
        ref = small(cap.grab())
        t0 = time.time()
        sh.stdin.write(f"cmd statusbar {cmd}\n")
        sh.stdin.flush()
        while time.time() - t0 < 5:
            im = cap.grab()
            if cap.name == "scrcpy":
                frames.add(cap.frame_time)
            if np.abs(small(im) - ref).mean() > 6:
                res.append((time.time() - t0) * 1000)
                break
            if cap.name == "scrcpy":
                time.sleep(0.003)
    sh.stdin.write("cmd statusbar collapse\nexit\n")
    sh.stdin.flush()
    cap.close()
    print(
        f"capture={cap.name}: change-to-frame latency median {np.median(res):.0f} ms "
        f"(min {min(res):.0f}, max {max(res):.0f}, n={len(res)})"
    )


if __name__ == "__main__":
    main()
