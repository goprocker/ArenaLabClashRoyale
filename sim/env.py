"""Vectorized Python wrapper around sim/server.ts (Node subprocesses speaking JSON lines).

    env = CREnv(num_envs=64, num_workers=8)
    obs, mask = env.reset(seeds=range(64))
    obs, mask, rew, done, infos = env.step(actions)

`obs` is float32 [N, OBS_DIM]; `mask` is bool [N, N_ACTIONS]. Envs auto-reset when done
(the returned obs is then the first obs of the next game; `infos[i]` holds the result).
With enemy="policy" the enemy's (mirrored) obs/mask are in `env.enemy_obs` / `env.enemy_mask`
and `step()` takes `enemy_actions`. With teacher=True, `env.teacher` holds the built-in
bot's action for the player side (used for behaviour cloning).
"""

from __future__ import annotations

import base64
import contextlib
import itertools
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "sim" / "server.ts"
# tsx's own entry point, run with `node` directly: node_modules/.bin/tsx is a shell script that
# Windows cannot execute, while `node cli.mjs` works the same on every OS.
TSX = ROOT / "node_modules" / "tsx" / "dist" / "cli.mjs"
SIM_DIR = ROOT / "vendor" / "sim"
STDERR_TAIL_BYTES = 4000  # how much of a dead worker's stderr is quoted in the error

# Observation / action contract shared with sim/server.ts, live/obs_builder.py and agent/model.py.
OBS_DIM = 399
N_ACTIONS = 2305
MAX_ENTITIES = 64
ENT_FEATS = 6
GLOBAL_FEATS = 15
COLS, ROWS, TILES, SLOTS = 18, 32, 576, 4

ENEMY_MODES = ("bot", "policy")
WORKER_CLOSE_TIMEOUT_S = 2.0


class SimulatorNotInstalledError(RuntimeError):
    """Raised when vendor/sim or the tsx runner is missing."""


def decode_action(a: int) -> tuple[int, int, int] | None:
    """Map an action index to (slot, col, row); 0 (wait) maps to None."""
    if a <= 0:
        return None
    k = a - 1
    return k // TILES, (k % TILES) % COLS, (k % TILES) // COLS


def encode_action(slot: int, col: int, row: int) -> int:
    """Inverse of `decode_action`: (slot, col, row) -> action index in 1..N_ACTIONS-1."""
    if not (0 <= slot < SLOTS and 0 <= col < COLS and 0 <= row < ROWS):
        raise ValueError(f"action out of range: slot={slot} col={col} row={row}")
    return 1 + slot * TILES + row * COLS + col


def check_simulator_installed() -> None:
    """Fail early, with the fix, if the third-party simulator or tsx is missing."""
    if not SIM_DIR.exists():
        raise SimulatorNotInstalledError(f"{SIM_DIR} not found. Fetch the simulator with: bash scripts/setup_sim.sh")
    if not TSX.exists():
        raise SimulatorNotInstalledError(f"{TSX} not found. Install the simulator runner with: npm ci")
    if shutil.which("node") is None:
        raise SimulatorNotInstalledError("node not found on PATH. Install Node.js 20+ (https://nodejs.org)")


def simulator_installed() -> bool:
    """True if the simulator, its runner and Node are all available (used to skip simulator tests)."""
    try:
        check_simulator_installed()
    except SimulatorNotInstalledError:
        return False
    return True


def _flatten(chunks: Iterable[Iterable[Any]]) -> list[Any]:
    """Concatenate per-worker lists in linear time."""
    return list(itertools.chain.from_iterable(chunks))


def _validate_actions(actions: Iterable[int], n: int, name: str) -> list[int]:
    out = [int(a) for a in actions]
    if len(out) != n:
        raise ValueError(f"{name}: expected {n} actions, got {len(out)}")
    bad = [a for a in out if not 0 <= a < N_ACTIONS]
    if bad:
        raise ValueError(f"{name}: action indices must be in [0, {N_ACTIONS}), got {bad[:5]}")
    return out


class _Worker:
    """One Node process running sim/server.ts; talks newline-delimited JSON over stdin/stdout."""

    def __init__(self) -> None:
        node_bin = shutil.which("node") or "node"
        env = dict(os.environ)
        env["PATH"] = str(Path(node_bin).parent) + os.pathsep + env.get("PATH", "")
        # stderr goes to an unnamed temporary file, not a pipe: nobody reads a pipe while the
        # worker runs, so a chatty worker could fill it and block (deadlock). The file is only
        # read if the worker dies, to explain why.
        self.stderr = tempfile.TemporaryFile()  # noqa: SIM115 - closed in close()
        self.p = subprocess.Popen(
            [node_bin, str(TSX), str(SERVER)],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            bufsize=1,
            env=env,
        )

    def send(self, msg: dict[str, Any]) -> None:
        """Write one JSON command to the worker."""
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def stderr_tail(self) -> str:
        """The last few KB the worker wrote to stderr (for error messages)."""
        try:
            self.stderr.seek(0, os.SEEK_END)
            self.stderr.seek(max(0, self.stderr.tell() - STDERR_TAIL_BYTES))
            return self.stderr.read().decode(errors="replace")
        except (OSError, ValueError):
            return ""

    def recv(self) -> dict[str, Any]:
        """Read one JSON reply; raise RuntimeError if the worker died or reported an error."""
        line = self.p.stdout.readline()
        if not line:
            self.p.poll()
            raise RuntimeError(f"sim server died (exit code {self.p.returncode}):\n{self.stderr_tail()}")
        r = json.loads(line)
        if not r.get("ok"):
            raise RuntimeError("sim server error: " + str(r.get("error")))
        return r

    def close(self) -> None:
        """Ask the worker to exit, force-kill it if it does not, and release its stderr file."""
        # The process may already have exited; closing is best effort, then we force-kill.
        with contextlib.suppress(OSError, ValueError):
            self.send({"cmd": "close"})
        try:
            self.p.wait(timeout=WORKER_CLOSE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait(timeout=WORKER_CLOSE_TIMEOUT_S)
        for stream in (self.p.stdin, self.p.stdout):
            with contextlib.suppress(OSError):
                stream.close()
        self.stderr.close()


def _f32(s: str, n: int) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).reshape(n, OBS_DIM)


def _mask(s: str, n: int) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.uint8).reshape(n, N_ACTIONS).astype(bool)


class CREnv:
    """`num_envs` parallel games split across `num_workers` Node processes."""

    def __init__(
        self,
        num_envs: int = 8,
        num_workers: int = 1,
        player_deck: str = "default",
        enemy_deck: str = "default",
        enemy: str = "bot",
        teacher: bool = False,
        shaping: float = 0.5,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if enemy not in ENEMY_MODES:
            raise ValueError(f"enemy must be one of {ENEMY_MODES}, got {enemy!r}")
        check_simulator_installed()
        num_workers = max(1, min(num_workers, num_envs))
        self.num_envs = num_envs
        self.enemy = enemy
        self.teacher_on = teacher
        base, extra = divmod(num_envs, num_workers)
        self.sizes = [base + (1 if i < extra else 0) for i in range(num_workers)]
        self.workers = [_Worker() for _ in range(num_workers)]
        self.enemy_obs: np.ndarray | None = None
        self.enemy_mask: np.ndarray | None = None
        self.teacher: np.ndarray | None = None
        self.played = np.zeros(num_envs, dtype=bool)
        for w, n in zip(self.workers, self.sizes, strict=True):
            w.send(
                {
                    "cmd": "init",
                    "n": n,
                    "player_deck": player_deck,
                    "enemy_deck": enemy_deck,
                    "enemy": enemy,
                    "teacher": teacher,
                    "shaping": shaping,
                }
            )
        infos = [w.recv() for w in self.workers]
        self.card_ids = infos[0]["card_ids"]
        self.vocab = infos[0]["vocab"]
        if infos[0]["obs_dim"] != OBS_DIM or infos[0]["n_actions"] != N_ACTIONS:
            self.close()
            raise RuntimeError(
                f"simulator contract mismatch: obs_dim={infos[0]['obs_dim']} n_actions={infos[0]['n_actions']}, "
                f"expected {OBS_DIM} / {N_ACTIONS}"
            )

    def _split(self, xs: Sequence[Any]) -> list[list[Any]]:
        out, i = [], 0
        for n in self.sizes:
            out.append(list(xs[i : i + n]))
            i += n
        return out

    def _gather(self, replies: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        pairs = list(zip(replies, self.sizes, strict=True))
        obs = np.concatenate([_f32(r["obs"], n) for r, n in pairs])
        mask = np.concatenate([_mask(r["mask"], n) for r, n in pairs])
        if self.enemy == "policy":
            self.enemy_obs = np.concatenate([_f32(r["enemy_obs"], n) for r, n in pairs])
            self.enemy_mask = np.concatenate([_mask(r["enemy_mask"], n) for r, n in pairs])
        if self.teacher_on:
            self.teacher = np.array(_flatten(r["teacher"] for r in replies), dtype=np.int64)
        return obs, mask

    def reset(self, seeds: Iterable[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Start one game per env with the given seeds; returns (obs, mask)."""
        seeds = list(range(self.num_envs)) if seeds is None else [int(s) for s in seeds]
        if len(seeds) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} seeds, got {len(seeds)}")
        for w, s in zip(self.workers, self._split(seeds), strict=True):
            w.send({"cmd": "reset", "seeds": s})
        return self._gather([w.recv() for w in self.workers])

    def step(
        self, actions: Iterable[int], enemy_actions: Iterable[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Advance every game by one 0.5 s decision step; returns (obs, mask, reward, done, infos)."""
        acts = _validate_actions(actions, self.num_envs, "actions")
        if enemy_actions is not None:
            if self.enemy != "policy":
                raise ValueError('enemy_actions given but the env was created with enemy="bot"')
            ea = self._split(_validate_actions(enemy_actions, self.num_envs, "enemy_actions"))
        else:
            ea = [None] * len(self.workers)
        for w, a, e in zip(self.workers, self._split(acts), ea, strict=True):
            msg: dict[str, Any] = {"cmd": "step", "actions": a}
            if e is not None:
                msg["enemy_actions"] = e
            w.send(msg)
        replies = [w.recv() for w in self.workers]
        obs, mask = self._gather(replies)
        rew = np.array(_flatten(r["rewards"] for r in replies), dtype=np.float32)
        done = np.array(_flatten(r["dones"] for r in replies), dtype=bool)
        infos = _flatten(r["infos"] for r in replies)
        self.played = np.array(_flatten(r["played"] for r in replies), dtype=bool)
        return obs, mask, rew, done, infos

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def __enter__(self) -> CREnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def random_masked_actions(mask: np.ndarray, rng: np.random.Generator, p_wait: float = 0.0) -> np.ndarray:
    """Uniform over legal actions per row (optionally forcing wait with probability p_wait)."""
    acts = np.zeros(len(mask), dtype=np.int64)
    for i, m in enumerate(mask):
        if rng.random() < p_wait:
            continue
        legal = np.flatnonzero(m)
        acts[i] = rng.choice(legal)
    return acts
