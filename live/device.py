"""ADB device access: screen capture (scrcpy stream if available, else screencap) and taps.

python -m live.device            # list devices, measure capture latency, save a frame
"""

from __future__ import annotations

import contextlib
import shutil
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ADB = shutil.which("adb") or str(Path.home() / "Library/Android/sdk/platform-tools/adb")

# What a failed frame grab can raise: empty/short screencap (RuntimeError), adb timeout
# (SubprocessError), a truncated buffer (ValueError, struct.error) or a bad colour conversion (cv2.error).
CAPTURE_ERRORS = (RuntimeError, OSError, ValueError, struct.error, cv2.error, subprocess.SubprocessError)


def adb(*args: str, serial: str | None = None, timeout: float = 10, binary: bool = False) -> str | bytes:
    """Run one adb command and return its stdout (decoded text, or raw bytes if ``binary``)."""
    cmd = [ADB] + (["-s", serial] if serial else []) + list(args)
    out = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)  # callers inspect stdout
    return out.stdout if binary else out.stdout.decode(errors="replace")


def list_devices() -> list[dict[str, str]]:
    """Parse `adb devices -l` into dicts with serial, state and description."""
    lines = adb("devices", "-l").strip().splitlines()[1:]
    devs = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 2:
            devs.append({"serial": parts[0], "state": parts[1], "desc": " ".join(parts[2:])})
    return devs


def pick_serial(serial: str | None = None) -> str:
    """Return ``serial`` if given, else the first connected device; exit with a hint if none."""
    devs = [d for d in list_devices() if d["state"] == "device"]
    if serial:
        return serial
    if not devs:
        raise SystemExit(
            "No ADB device in 'device' state. Run `adb devices`: 'unauthorized' means accept the "
            "USB-debugging prompt on the phone; empty means check the cable / emulator ADB setting."
        )
    return devs[0]["serial"]


class ScreencapCapture:
    """Fallback: `adb exec-out screencap` (raw RGBA, skips PNG encoding on the phone)."""

    name = "screencap"

    def __init__(self, serial: str):
        self.serial = serial

    def grab(self) -> np.ndarray:
        """Capture one BGR frame."""
        raw = adb("exec-out", "screencap", serial=self.serial, binary=True, timeout=10)
        if len(raw) < 16:
            raise RuntimeError("screencap returned nothing")
        w, h, _fmt = struct.unpack("<III", raw[:12])
        hdr = len(raw) - w * h * 4
        img = np.frombuffer(raw[hdr:], dtype=np.uint8).reshape(h, w, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

    def close(self) -> None:
        """Nothing to release; present for interface parity with ScrcpyCapture."""


class ScrcpyCapture:
    """Fast path: run the scrcpy server (from a local scrcpy install) and decode its raw H.264
    stream with PyAV in a background thread. grab() returns the latest decoded frame."""

    name = "scrcpy"

    def __init__(self, serial: str, max_size: int = 1024, port: int = 27199):
        import av  # noqa: F401  (pip install av)

        server = self._find_server()
        if not server:
            raise RuntimeError("scrcpy-server not found (brew install scrcpy)")
        version = subprocess.run(["scrcpy", "--version"], capture_output=True, text=True, check=True).stdout.split()[1]
        self.serial = serial
        adb("push", server, "/data/local/tmp/scrcpy-server.jar", serial=serial)
        adb("forward", f"tcp:{port}", "localabstract:scrcpy", serial=serial)
        self.proc = subprocess.Popen(
            [
                ADB,
                "-s",
                serial,
                "shell",
                "CLASSPATH=/data/local/tmp/scrcpy-server.jar",
                "app_process",
                "/",
                "com.genymobile.scrcpy.Server",
                version,
                "tunnel_forward=true",
                "audio=false",
                "control=false",
                "raw_stream=true",
                f"max_size={max_size}",
                "max_fps=30",
                "video_codec=h264",
                "cleanup=true",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # `adb forward` accepts the TCP connection even before the server listens, then
        # closes it; retry until the first real bytes of the stream arrive.
        self.sock, self.first = None, b""
        for _ in range(60):
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=2)
                s.settimeout(2)
                data = s.recv(1 << 16)
                if data:
                    s.settimeout(None)
                    self.sock, self.first = s, data
                    break
                s.close()
            except OSError:
                pass
            time.sleep(0.15)
        if self.sock is None:
            self.proc.kill()
            raise RuntimeError("could not connect to scrcpy server")
        self.frame = None
        self.frame_time = 0.0
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < 5:
            time.sleep(0.02)
        if self.frame is None:
            self.close()
            raise RuntimeError("scrcpy produced no frames")

    @staticmethod
    def _find_server():
        for p in [
            "/opt/homebrew/share/scrcpy/scrcpy-server",
            "/usr/local/share/scrcpy/scrcpy-server",
            "/usr/share/scrcpy/scrcpy-server",
        ]:
            if Path(p).exists():
                return p
        return None

    def _loop(self):
        import av

        codec = av.CodecContext.create("h264", "r")
        data = self.first
        while self.running:
            if not data:
                try:
                    data = self.sock.recv(1 << 16)
                except OSError:
                    break
                if not data:
                    break
            for pkt in codec.parse(data):
                for fr in codec.decode(pkt):
                    self.frame = fr.to_ndarray(format="bgr24")
                    self.frame_time = time.time()
            data = b""

    def grab(self) -> np.ndarray:
        """Return a copy of the most recently decoded frame."""
        return self.frame.copy()

    def close(self) -> None:
        """Stop the decoder thread and the on-device server (best effort)."""
        self.running = False
        # Socket may already be closed by the peer and the process may have exited.
        with contextlib.suppress(OSError):
            self.sock.close()
        with contextlib.suppress(OSError):
            self.proc.kill()


def open_capture(serial: str, prefer: str = "auto") -> ScrcpyCapture | ScreencapCapture:
    """Open the fastest available capture backend (scrcpy if allowed and working, else screencap)."""
    if prefer in ("auto", "scrcpy") and shutil.which("scrcpy"):
        try:
            return ScrcpyCapture(serial)
        # Fall back, but say why. ImportError: PyAV missing; IndexError: odd `scrcpy --version` output.
        except (RuntimeError, OSError, ImportError, IndexError, ValueError, subprocess.SubprocessError) as e:
            print(f"[capture] scrcpy unavailable ({e}); falling back to adb screencap")
    return ScreencapCapture(serial)


class Tapper:
    """Persistent `adb shell` so each tap doesn't pay process start-up."""

    def __init__(self, serial: str):
        self.p = subprocess.Popen([ADB, "-s", serial, "shell"], stdin=subprocess.PIPE, text=True, bufsize=1)

    def tap(self, x: float, y: float) -> None:
        """Tap device coordinates (x, y)."""
        self.p.stdin.write(f"input tap {int(x)} {int(y)}\n")
        self.p.stdin.flush()

    def close(self) -> None:
        """Exit the shell, killing it if it does not exit promptly."""
        try:
            self.p.stdin.write("exit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=2)
        except (OSError, ValueError, subprocess.TimeoutExpired):  # pipe gone or shell hung
            self.p.kill()


def screen_size(serial: str) -> tuple[int, int]:
    """Device screen size (w, h) in pixels, preferring the override size if one is set."""
    out = adb("shell", "wm", "size", serial=serial)
    nums = [ln.split(":")[-1].strip() for ln in out.splitlines() if "size" in ln]
    w, h = map(int, nums[-1].split("x"))
    return w, h


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto", choices=["auto", "scrcpy", "screencap"])
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    print("adb devices:")
    for d in list_devices():
        print(f"  {d['serial']:24s} {d['state']:12s} {d['desc']}")
    serial = pick_serial(a.serial)
    print(f"using {serial}, screen {screen_size(serial)}")
    cap = open_capture(serial, a.capture)
    lat = []
    for _ in range(a.n):
        t0 = time.time()
        img = cap.grab()
        lat.append((time.time() - t0) * 1000)
        if cap.name == "scrcpy":
            time.sleep(1 / 30)
    if cap.name == "scrcpy":
        # grab() just copies the latest decoded frame; report delivered fps and frame age instead
        seen, ages, t_end = set(), [], time.time() + 3
        while time.time() < t_end:
            seen.add(cap.frame_time)
            ages.append((time.time() - cap.frame_time) * 1000)
            time.sleep(0.005)
        print(
            f"capture={cap.name}: grab {np.median(lat):.1f} ms, "
            f"stream {len(seen) / 3:.0f} fps (static screens send fewer), "
            f"decoded-frame age median {np.median(ages):.0f} ms (+ encoder/transport delay on the device)"
        )
    else:
        print(
            f"capture={cap.name}: median {np.median(lat):.0f} ms, "
            f"min {min(lat):.0f}, max {max(lat):.0f} over {a.n} grabs"
        )
    out = ROOT / "config" / "last_frame.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"frame {img.shape[1]}x{img.shape[0]} saved to {out}")
    cap.close()
