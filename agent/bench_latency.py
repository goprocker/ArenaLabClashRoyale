"""Time one model decision (batch of 1) of the shipped policy on CPU. Writes runs/<--out>.

This is model inference only (`Policy.act` on a prepared observation): no screen capture, no
screen reading and no taps. The live loop's end-to-end time is logged separately in runs/live.jsonl.

    .venv/bin/python -m agent.bench_latency                                # runs/latency.json
    .venv/bin/python -m agent.bench_latency --out latency_x86_64.json      # another machine
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agent.common import EVAL_TEMPS, RUNS, load_policy
from agent.model import N_ACTIONS, OBS_DIM

WARMUP_DECISIONS = 50


def main(ckpt: str = "checkpoints/ppo/final.pt", n: int = 1000, out: str = "latency.json") -> dict[str, Any]:
    """Time `n` single decisions on one CPU thread, write runs/<out> and return the report."""
    if Path(out).name != out or not out.endswith(".json"):
        raise ValueError("out must be a plain .json file name; results are always written under runs/")
    torch.set_num_threads(1)
    policy, _ = load_policy(ckpt, dev=torch.device("cpu"))
    obs = torch.zeros(1, OBS_DIM)
    # Every card action legal and "wait" illegal, so each timed decision plays a card and runs the
    # 576-tile head too: the slowest path (a "wait" decision skips the tile head).
    mask = torch.ones(1, N_ACTIONS, dtype=torch.bool)
    mask[:, 0] = False
    with torch.no_grad():
        for _ in range(WARMUP_DECISIONS):
            policy.act(obs, mask, **EVAL_TEMPS)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            policy.act(obs, mask, **EVAL_TEMPS)
            ts.append((time.perf_counter() - t0) * 1000)
    report = {
        "checkpoint": ckpt,
        "measures": "model inference only (Policy.act, batch of 1, a card-playing decision); "
        "no capture, screen reading or taps",
        "device": "cpu",
        "threads": 1,
        "decisions": n,
        "ms_mean": round(float(np.mean(ts)), 3),
        "ms_p50": round(float(np.median(ts)), 3),
        "ms_p95": round(float(np.percentile(ts, 95)), 3),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "os": platform.system(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    RUNS.mkdir(exist_ok=True)
    (RUNS / out).write_text(json.dumps(report, indent=1) + "\n")
    print(report)
    return report


def cli() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default="checkpoints/ppo/final.pt")
    ap.add_argument("--n", type=int, default=1000, help="decisions to time")
    ap.add_argument("--out", default="latency.json", help="file name under runs/")
    a = ap.parse_args()
    try:
        main(a.ckpt, a.n, a.out)
    except ValueError as e:
        ap.error(str(e))


if __name__ == "__main__":
    cli()
