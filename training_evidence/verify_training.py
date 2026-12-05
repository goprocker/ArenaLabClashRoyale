#!/usr/bin/env python
"""Quick check a judge can run: is this model really ours, and did training change it?

    .venv/bin/python training_evidence/verify_training.py        # run from the repo root, about a minute

It prints: the size of a freshly built Policy, file hashes of the two shipped checkpoints, how the
checkpoints relate to a random start, and four QUICK 100-game matches-vs-the-built-in-bot checks.
100 games is a small sample (roughly +/-10 points). The real result is the 1,000-game evaluation in
runs/final_eval.json. Nothing is trained or written by this script; it needs vendor/sim (the
third-party simulator) to be present for the game checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from agent.common import EVAL_SEED0, evaluate, load_checkpoint, load_policy  # noqa: E402
from agent.model import Policy, device, param_count  # noqa: E402
from sim.env import CREnv, random_masked_actions  # noqa: E402

GAMES, WORKERS = 100, 4
BC, PPO = "checkpoints/bc/final.pt", "checkpoints/ppo/final.pt"
T0 = time.time()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def state(path):
    """Model state dict of a checkpoint, loaded with the repo's safe (weights-only) loader."""
    return load_checkpoint(path)["model"]


def flat(sd, keys):
    return torch.cat([sd[k].flatten().float() for k in keys])


def quick_eval(label, policy):
    t = time.time()
    r = evaluate(policy, n_games=GAMES, workers=WORKERS)
    wins = round(r["win_rate"] * GAMES)
    print(
        f"  {label:<38} {wins:>3} wins / {GAMES}  = {r['win_rate']:.0%}   "
        f"crowns {r['crowns_for']:.2f}-{r['crowns_against']:.2f}"
        f"   cards/game {r['cards_per_game']:.1f}   ({time.time() - t:.0f}s)",
        flush=True,
    )


print("=== 1. The model, freshly built by our code (agent/model.py) ===")
dev = device()
print(f"torch {torch.__version__}, device {dev}")
print(f"Policy() parameters: {param_count(Policy()):,}")

print("\n=== 2. File hashes of the shipped checkpoints (SHA-256) ===")
manifest = json.loads((ROOT / "training_evidence/manifest.json").read_text())
known = {e["path"]: e["sha256"] for e in manifest["checkpoints"]}
for p in (BC, PPO):
    h = sha256(ROOT / p)
    print(f"{p}\n  {h}   matches manifest.json: {h == known.get(p)}")

print("\n=== 3. Where the checkpoints come from (weights only, no games) ===")
bc, ppo = state(ROOT / BC), state(ROOT / PPO)
keys = sorted(bc)
print(f"tensors {len(keys)}, parameters in {BC}: {sum(v.numel() for v in bc.values()):,}")
for final, epoch, ref in (("bc/final.pt", "bc/epoch04.pt", bc), ("ppo/final.pt", "ppo/epoch14.pt", ppo)):
    f = ROOT / "checkpoints" / epoch
    if f.exists():
        e = state(f)
        print(f"{final} weights identical to {epoch}:".ljust(50), all(torch.equal(ref[k], e[k]) for k in keys))
    else:  # per-epoch checkpoints are not committed (size); their training-run hashes are in manifest.json
        print(f"{final} vs {epoch}: skipped ({epoch} is not shipped in the repo)")
print("L2 distance from bc/final.pt to a fresh random Policy built with torch.manual_seed(s):")
for s in range(4):
    torch.manual_seed(s)
    init = Policy().state_dict()
    d = torch.norm(flat(bc, keys) - flat(init, keys)).item()
    note = "   <- seed 0 is the seed agent/train_bc.py sets before building the model" if s == 0 else ""
    print(f"  seed {s}: {d:7.2f}{note}")
    if s == 0:
        vh = [k for k in keys if k.startswith("value_head.")]
        same_vh = all(torch.equal(bc[k], init[k]) for k in vh)
        n_vh = sum(bc[k].numel() for k in vh)
        changed = sum(int((bc[k] != init[k]).sum()) for k in keys)
        total = sum(bc[k].numel() for k in keys)
print(f"value head ({n_vh:,} parameters, not trained by imitation) bit-identical to the seed-0 random init: {same_vh}")
print(f"parameters that differ between the seed-0 random init and bc/final.pt: {changed:,} of {total:,}")
print(f"L2 distance bc/final.pt -> ppo/final.pt: {torch.norm(flat(ppo, keys) - flat(bc, keys)).item():.3f}")

print(f"\n=== 4. QUICK checks: {GAMES} games each vs the simulator's built-in bot, same deck, {WORKERS} workers ===")
print("(small sample, roughly +/-10 points; policy sampling is random, so repeat runs differ by a few games)")
seed = int(time.time()) % 100000
torch.manual_seed(seed)
quick_eval(f"fresh random-init Policy (seed {seed})", Policy().to(dev))
quick_eval("after imitation  (bc/final.pt)", load_policy(ROOT / BC, dev)[0])
quick_eval("after PPO        (ppo/final.pt)", load_policy(ROOT / PPO, dev)[0])

t = time.time()
rng = np.random.default_rng(0)
results = [None] * GAMES
with CREnv(GAMES, WORKERS) as env:
    obs, mask = env.reset(seeds=[EVAL_SEED0 + i for i in range(GAMES)])
    while any(r is None for r in results):
        obs, mask, _, done, infos = env.step(random_masked_actions(mask, rng))
        for i in np.flatnonzero(done):
            if results[i] is None:
                results[i] = infos[i]
w = sum(r["winner"] == "player" for r in results)
print(
    f"  {'no model: uniformly random legal moves':<38} {w:>3} wins / {GAMES}  = {w / GAMES:.0%}   "
    f"({time.time() - t:.0f}s)"
)

print("\n=== 5. The real result: 1,000 games per number (runs/final_eval.json, logs/final_eval.log) ===")
fe = json.loads((ROOT / "runs/final_eval.json").read_text())
for k in ("bc_epoch4|default", "ppo_final|default", "bc_epoch4|random", "ppo_final|random"):
    who, deck = k.split("|")
    print(f"  {who:<10} bot deck = {deck:<8} {fe[k]:.1%}")
print(f"\ndone in {time.time() - T0:.0f}s")
