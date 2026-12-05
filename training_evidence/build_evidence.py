#!/usr/bin/env python
"""Rebuild training_evidence/manifest.json and the chart PNGs from the repo's own logs,
metrics and checkpoints. Reads everything else in the repo, writes only inside training_evidence/.

    .venv/bin/python training_evidence/build_evidence.py      # run from the repo root
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from numpy.lib import format as npformat

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
CHARTS = OUT / "charts"
CHARTS.mkdir(exist_ok=True)

import matplotlib  # noqa: E402

from agent.common import load_checkpoint  # noqa: E402
from agent.model import Policy, param_count  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ------------------------------------------------------------------ helpers
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
plt.rcParams.update(
    {
        "font.size": 15,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_entry(rel: str) -> dict:
    p = ROOT / rel
    st = p.stat()
    return {
        "path": rel,
        "size_bytes": st.st_size,
        "mtime": datetime.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds"),
        "sha256": sha256(p),
    }


def load_sd(rel: str):
    """(state dict, meta) of a repo checkpoint, via the safe weights-only loader."""
    ck = load_checkpoint(ROOT / rel)
    return ck["model"], ck.get("meta", {})


def flat(sd, keys):
    return torch.cat([sd[k].flatten().float() for k in keys])


def wilson(p: float, n: int, z: float = 1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def finish(fig, name: str, caption: str):
    import textwrap

    fig.text(
        0.012,
        0.015,
        textwrap.fill(" ".join(caption.split()), 132),
        fontsize=11.5,
        color=INK2,
        ha="left",
        va="bottom",
        linespacing=1.35,
    )
    fig.savefig(CHARTS / name, dpi=150)
    plt.close(fig)
    print("wrote", (CHARTS / name).relative_to(ROOT))


# ------------------------------------------------------------------ manifest
print("hashing files (the dataset is 1.5 GB, this takes a few seconds)...")
ds = file_entry("data/bc_20000.npz")
arrays = []
with zipfile.ZipFile(ROOT / "data/bc_20000.npz") as z:  # read .npy headers only, no array is loaded
    for info in z.infolist():
        with z.open(info) as f:
            ver = npformat.read_magic(f)
            shape, _, dtype = npformat.read_array_header_1_0(f) if ver == (1, 0) else npformat.read_array_header_2_0(f)
        arrays.append({"name": info.filename[:-4], "shape": list(shape), "dtype": str(dtype), "bytes": info.file_size})
act = np.load(ROOT / "data/bc_20000.npz")["act"]  # 11 MB; the only array read in full
ds.update(arrays=arrays, samples=len(act), card_plays=int((act > 0).sum()), wait_samples=int((act == 0).sum()))

ck_paths = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "checkpoints").glob("*/*.pt"))
sds, checkpoints = {}, []
for rel in ck_paths:
    sd, meta = load_sd(rel)
    sds[rel] = sd
    e = file_entry(rel)
    e.update(meta=meta, tensors=len(sd), parameters=int(sum(v.numel() for v in sd.values())))
    checkpoints.append(e)
KEYS = sorted(sds["checkpoints/bc/final.pt"])


def same(a, b):
    return all(torch.equal(sds[a][k], sds[b][k]) for k in KEYS)


for e in checkpoints:
    if e["path"].endswith("final.pt"):
        folder = e["path"].rsplit("/", 1)[0]
        e["weights_identical_to"] = [
            p for p in ck_paths if p.startswith(folder) and p != e["path"] and same(e["path"], p)
        ]

logs = [
    file_entry(r)
    for r in (
        "logs/train_bc.log",
        "logs/train_ppo.log",
        "logs/final_eval.log",
        "runs/metrics.jsonl",
        "runs/final_eval.json",
    )
]

# weight checks ---------------------------------------------------------------
bc, ppo = sds["checkpoints/bc/final.pt"], sds["checkpoints/ppo/final.pt"]
fingerprint = []
inits = {}
for seed in range(6):
    torch.manual_seed(seed)
    m = Policy()
    inits[seed] = m.state_dict()
    i, c = flat(inits[seed], KEYS), flat(bc, KEYS)
    corr = float(np.corrcoef(i.numpy(), c.numpy())[0, 1])
    fingerprint.append(
        {
            "seed": seed,
            "l2_init_to_bc_final": round(float(torch.norm(c - i)), 3),
            "l2_init_to_ppo_final": round(float(torch.norm(flat(ppo, KEYS) - i)), 3),
            "correlation_with_bc_final": round(corr, 4),
            "init_l2_norm": round(float(torch.norm(i)), 3),
        }
    )
init0 = inits[0]
GROUPS = [
    (
        "Embeddings (cards, sides, slots, tiles)",
        ("type_emb.", "card_emb.", "side_emb.", "slot_emb.", "tok_type.", "cls", "tile_pos"),
    ),
    ("Input layers", ("unit_in.", "afford_in.", "state_in.")),
    ("Transformer layer 1", ("encoder.layers.0.",)),
    ("Transformer layer 2", ("encoder.layers.1.",)),
    ("Transformer layer 3", ("encoder.layers.2.",)),
    ("Card / wait head (+ final norm)", ("norm.", "wait_head.", "card_query.")),
    ("Tile head", ("tile_ctx.", "tile_attn.", "tile_norm.", "tile_out.")),
    ("Value head", ("value_head.",)),
]
assigned = {k: [g for g, pre in GROUPS if any(k == p or k.startswith(p) for p in pre)] for k in KEYS}
assert all(len(v) == 1 for v in assigned.values()), [k for k, v in assigned.items() if len(v) != 1]
groups = []
for g, _ in GROUPS:
    ks = [k for k in KEYS if assigned[k] == [g]]
    i, b, p = flat(init0, ks), flat(bc, ks), flat(ppo, ks)
    groups.append(
        {
            "group": g,
            "parameters": int(i.numel()),
            "init_to_bc_pct": round(100 * float(torch.norm(b - i) / torch.norm(i)), 2),
            "bc_to_ppo_pct": round(100 * float(torch.norm(p - b) / torch.norm(b)), 3),
        }
    )
ppo1 = sds["checkpoints/ppo/epoch01.pt"]
vh = [k for k in KEYS if k.startswith("value_head.")]
weight_checks = {
    "fresh_policy_parameters": param_count(Policy()),
    "value_head_parameters": int(sum(bc[k].numel() for k in vh)),
    "l2_between_fresh_inits_seed1_seed2": round(float(torch.norm(flat(inits[1], KEYS) - flat(inits[2], KEYS))), 3),
    "value_head_bit_identical_seed0_init_vs_bc_final": bool(all(torch.equal(bc[k], init0[k]) for k in vh)),
    "parameters_differing_seed0_init_vs_bc_final": int(sum(int((bc[k] != init0[k]).sum()) for k in KEYS)),
    "init_note": "init = torch.manual_seed(s); Policy() on CPU. "
    "train_bc.py calls torch.manual_seed(0) before Policy(). "
    "The epoch-0 weights were not saved, so seed 0 is a reconstruction of the starting point, not a saved file.",
    "seed_fingerprint": fingerprint,
    "per_group_relative_change": groups,
    "l2_bc_final_to_ppo_final": round(float(torch.norm(flat(ppo, KEYS) - flat(bc, KEYS))), 3),
    "tensors_changed_in_ppo_epoch01_vs_bc_final": [k for k in KEYS if not torch.equal(ppo1[k], bc[k])],
}
manifest = {
    "generated": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "note": "Paths are relative to the repo root. mtime is local time. SHA-256 of the full file. "
    "File times can be changed by anyone with access to the machine; they are supporting detail, not proof.",
    "torch_version": torch.__version__,
    "dataset": ds,
    "checkpoints": checkpoints,
    "logs": logs,
    "weight_checks": weight_checks,
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
print("wrote training_evidence/manifest.json")

# readable table (pasted into EVIDENCE.md)
rows = [
    "| File | Bytes | Modified (local) | SHA-256 (first 16 hex; full value in manifest.json) |",
    "|---|---:|---|---|",
]
rows.extend(
    f"| `{e['path']}` | {e['size_bytes']:,} | {e['mtime'][:19].replace('T', ' ')} | `{e['sha256'][:16]}` |"
    for e in [ds, *checkpoints, *logs]
)
(OUT / "manifest_table.md").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------ charts
with (ROOT / "runs/metrics.jsonl").open() as f:
    M = [json.loads(line) for line in f]
FE = json.loads((ROOT / "runs/final_eval.json").read_text())
bc_rows = [r for r in M if r["phase"] == "bc"]
ppo_rows = [r for r in M if r["phase"].startswith("ppo")]
SRC = "Source: runs/metrics.jsonl (written by agent/train_bc.py and agent/train_ppo.py during training)."

# 1. imitation training ---------------------------------------------------------
tr = [r for r in bc_rows if r["epoch"] >= 1]
ep = [r["epoch"] for r in tr]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.6))
fig.subplots_adjust(left=0.07, right=0.93, top=0.84, bottom=0.21, wspace=0.22)
fig.suptitle(
    "Imitation learning from random weights: loss falls, accuracy rises",
    x=0.012,
    ha="left",
    fontsize=20,
    fontweight="bold",
)
a1.plot(
    ep,
    [r["loss"] for r in tr],
    color=BLUE,
    lw=2.5,
    marker="o",
    ms=9,
    mec="white",
    mew=2,
    label="Training loss (average over the epoch)",
)
a1.plot(
    ep,
    [r["val_loss"] for r in tr],
    color=ORANGE,
    lw=2.5,
    marker="s",
    ms=9,
    mec="white",
    mew=2,
    label="Validation loss (end of epoch)",
)
a1.set_title("Loss (cross-entropy, lower is better)")
a1.set_xlabel("Imitation epoch")
a1.set_xticks(ep)
a1.set_ylim(0, 3.1)
a1.grid(axis="x", visible=False)
a1.legend(loc="center right", bbox_to_anchor=(1.0, 0.66), fontsize=12.5)
a1.annotate(
    f"{tr[0]['loss']:.2f}", (1, tr[0]["loss"]), textcoords="offset points", xytext=(12, 0), fontsize=13, va="center"
)
a1.annotate(
    f"{tr[-1]['loss']:.2f}", (5, tr[-1]["loss"]), textcoords="offset points", xytext=(0, 12), fontsize=13, ha="center"
)
a1.annotate(
    f"{tr[-1]['val_loss']:.2f}",
    (5, tr[-1]["val_loss"]),
    textcoords="offset points",
    xytext=(0, -20),
    fontsize=13,
    ha="center",
)
a1.set_xlim(0.7, 5.3)
series = [
    ("val_gate_acc", "Wait or which card", BLUE, "o"),
    ("val_tile_within1", "Tile within 1 of teacher", AQUA, "^"),
    ("val_tile_acc", "Exact tile", ORANGE, "s"),
]
for key, label, col, mk in series:
    ys = [100 * r[key] for r in tr]
    a2.plot(ep, ys, color=col, lw=2.5, marker=mk, ms=9, mec="white", mew=2, label=label)
    a2.annotate(
        f"{ys[-1]:.1f}%", (ep[-1], ys[-1]), textcoords="offset points", xytext=(12, 0), fontsize=13, va="center"
    )
a2.set_title("Validation accuracy vs the teacher bot (%)")
a2.set_xlabel("Imitation epoch")
a2.set_xticks(ep)
a2.set_xlim(0.7, 5.3)
a2.set_ylim(0, 100)
a2.grid(axis="x", visible=False)
a2.legend(loc="lower left", fontsize=12.5)
finish(
    fig,
    "01_imitation_training.png",
    "Validation set: 20,000 samples held out from the 1,376,485 in data/bc_20000.npz. Epoch 0 (random init) has no "
    "loss logged, so the lines start at epoch 1.\n"
    "The run was stopped after epoch 5; epoch 4 was kept as the imitation model. " + SRC,
)

# 2. win rate by epoch -----------------------------------------------------------
N_EVAL = 200
fig, ax = plt.subplots(figsize=(13, 6.9))
fig.subplots_adjust(left=0.07, right=0.975, top=0.86, bottom=0.26)
fig.suptitle(
    "Win rate vs the simulator's built-in bot, from random weights onwards",
    x=0.012,
    ha="left",
    fontsize=20,
    fontweight="bold",
)
xb = [r["epoch"] for r in bc_rows]
xp = [7 + r["epoch"] for r in ppo_rows]
# xb/xp are derived one-to-one from bc_rows/ppo_rows, so the lengths always match.
pts = [(x, r) for x, r in zip(xb, bc_rows, strict=True)] + [(x, r) for x, r in zip(xp, ppo_rows, strict=True)]
for x, r in pts:
    lo, hi = wilson(r["win_rate"], N_EVAL)
    ax.plot([x, x], [100 * lo, 100 * hi], color=MUTED, lw=1.5, zorder=1)
ax.plot(xb, [100 * r["win_rate"] for r in bc_rows], color=MUTED, lw=2, zorder=2)
ax.plot(xp, [100 * r["win_rate"] for r in ppo_rows], color=MUTED, lw=2, zorder=2)
phases = [
    ("bc", "Imitation learning", BLUE, "o"),
    ("ppo-bot", "PPO vs the built-in bot", ORANGE, "s"),
    ("ppo-selfplay", "PPO with self-play", AQUA, "^"),
]
for ph, label, col, mk in phases:
    sel = [(x, r) for x, r in pts if r["phase"] == ph]
    ax.plot(
        [x for x, _ in sel],
        [100 * r["win_rate"] for _, r in sel],
        ls="none",
        marker=mk,
        ms=11,
        color=col,
        mec="white",
        mew=2,
        zorder=3,
        label=label,
        clip_on=False,
    )
k_bc, k_ppo = 100 * FE["bc_epoch4|default"], 100 * FE["ppo_final|default"]
ax.plot([0.5, 5.5], [k_bc, k_bc], color=INK, lw=1.8, ls=(0, (5, 3)), zorder=2)
ax.plot([7.5, 21.5], [k_ppo, k_ppo], color=INK, lw=1.8, ls=(0, (5, 3)), zorder=2)
ax.text(1.3, 25, f"Dashed line: 1,000-game result,\nimitation model: {k_bc:.1f}%", fontsize=12.5, va="top")
ax.text(7.6, 25, f"Dashed line: 1,000-game result, final model: {k_ppo:.1f}%", fontsize=12.5, va="top")
ax.annotate("Random init: 0 wins in 200", (0, 0), textcoords="offset points", xytext=(12, 10), fontsize=12.5)
ax.annotate(
    "Epoch 4: kept,\nPPO starts here",
    (4, 100 * bc_rows[4]["win_rate"]),
    textcoords="offset points",
    xytext=(-8, 34),
    fontsize=12.5,
    ha="center",
)
ax.annotate(
    "Epoch 5:\nnot used", (5, 100 * bc_rows[5]["win_rate"]), textcoords="offset points", xytext=(14, -30), fontsize=12.5
)
ax.annotate(
    f"{100 * ppo_rows[-1]['win_rate']:.1f}%",
    (xp[-1], 100 * ppo_rows[-1]["win_rate"]),
    textcoords="offset points",
    xytext=(12, 0),
    fontsize=12.5,
    va="center",
)
ax.set_xticks(xb + xp)
ax.set_xticklabels([str(x) for x in xb] + [str(r["epoch"]) for r in ppo_rows])
ax.set_xlim(-0.6, 22.9)
ax.set_ylim(-3, 75)
ax.set_yticks(range(0, 76, 25))
ax.set_yticklabels([f"{v}%" for v in range(0, 76, 25)])
ax.grid(axis="x", visible=False)
tr_ = ax.get_xaxis_transform()
ax.text(2.5, -0.115, "Imitation epoch (0 = random init)", transform=tr_, ha="center", fontsize=13, color=INK2)
ax.text(11.5, -0.115, "PPO epoch, vs the built-in bot", transform=tr_, ha="center", fontsize=13, color=INK2)
ax.text(18.5, -0.115, "PPO epoch, self-play", transform=tr_, ha="center", fontsize=13, color=INK2)
ax.legend(loc="upper left", fontsize=12.5, ncol=3, bbox_to_anchor=(0.0, 1.09), columnspacing=1.5, handletextpad=0.3)
finish(
    fig,
    "02_win_rate_by_epoch.png",
    "Each point is only 200 games on the same 200 game seeds, same deck as the bot, so it is noisy: grey bars are 95% "
    "intervals (Wilson). Dashed lines are the separate\n"
    "1,000-game evaluation (runs/final_eval.json), which is the result to trust. Points: runs/metrics.jsonl. The "
    "final model scored 61.0% on these 200 games but 51.7% over 1,000.",
)

# 3. PPO KL + entropy -------------------------------------------------------------
pe = [r["epoch"] for r in ppo_rows]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.6))
fig.subplots_adjust(left=0.08, right=0.975, top=0.84, bottom=0.2, wspace=0.24)
fig.suptitle(
    "PPO: a small, bounded move away from the imitation model", x=0.012, ha="left", fontsize=20, fontweight="bold"
)
for a, key, title, top in (
    (a1, "kl_bc", "KL distance from the imitation model (nats)", 0.05),
    (a2, "ent", "Policy entropy (nats)", 0.12),
):
    a.axvspan(8.5, 14.6, color="#f3f3f3", zorder=0)
    a.plot(pe, [r[key] for r in ppo_rows], color=BLUE, lw=2.5, marker="o", ms=9, mec="white", mew=2, zorder=3)
    a.set_title(title)
    a.set_xlabel("PPO epoch")
    a.set_xticks(pe)
    a.set_xlim(0.4, 14.6)
    a.set_ylim(0, top)
    a.grid(axis="x", visible=False)
    a.text(4.5, top * 0.94, "vs the built-in bot", ha="center", fontsize=12.5, color=INK2)
    a.text(11.55, top * 0.94, "self-play", ha="center", fontsize=12.5, color=INK2)
a1.annotate(
    "Epoch 1 is exactly 0: only the value head\nwas trained, the policy was not updated",
    xy=(1.15, 0.0006),
    xytext=(3.0, 0.0075),
    fontsize=12.5,
    va="top",
    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1.2},
)
a1.annotate(
    f"{ppo_rows[-1]['kl_bc']:.3f}",
    (14, ppo_rows[-1]["kl_bc"]),
    textcoords="offset points",
    xytext=(-6, -22),
    fontsize=12.5,
    ha="center",
)
a2.annotate(
    f"{ppo_rows[0]['ent']:.3f}", (1, ppo_rows[0]["ent"]), textcoords="offset points", xytext=(4, -22), fontsize=12.5
)
a2.annotate(
    f"{ppo_rows[-1]['ent']:.3f}",
    (14, ppo_rows[-1]["ent"]),
    textcoords="offset points",
    xytext=(-6, 12),
    fontsize=12.5,
    ha="center",
)
finish(
    fig,
    "03_ppo_kl_entropy.png",
    "Fields kl_bc and ent of runs/metrics.jsonl: per-epoch averages over the PPO minibatches, as logged by "
    "agent/train_ppo.py. KL is measured against the frozen\n"
    "imitation model (checkpoints/bc/final.pt). The training loss includes a penalty on this KL, so the policy is "
    "deliberately kept close to the imitation model.",
)

# 4. weights changed ---------------------------------------------------------------
names = [
    "Embeddings",
    "Input layers",
    "Transformer layer 1",
    "Transformer layer 2",
    "Transformer layer 3",
    "Card / wait head",
    "Tile head",
    "Value head",
][::-1]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.6), sharey=True)
fig.subplots_adjust(left=0.2, right=0.975, top=0.83, bottom=0.25, wspace=0.1)
fig.suptitle(
    "How far training moved the weights, by part of the network", x=0.012, ha="left", fontsize=20, fontweight="bold"
)
for a, key, title, col, fmt in (
    (a1, "init_to_bc_pct", "Random init to imitation model", BLUE, "{:.0f}%"),
    (a2, "bc_to_ppo_pct", "Imitation to final (PPO) model", ORANGE, "{:.1f}%"),
):
    vals = [g[key] for g in groups][::-1]
    a.barh(names, vals, color=col, height=0.62)
    for y, v in enumerate(vals):
        a.text(
            v + max(vals) * 0.015,
            y,
            "0% (imitation does not train it)" if v == 0 else fmt.format(v),
            va="center",
            fontsize=12.5,
        )
    a.set_title(title)
    a.set_xlim(0, max(vals) * 1.16)
    a.grid(axis="y", visible=False)
    a.set_xlabel("Change (% of the starting weights' size)")
    a.tick_params(axis="y", length=0)
    a.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
finish(
    fig,
    "04_weights_changed.png",
    "Change = L2 distance between the two sets of weights, divided by the L2 norm of the starting set. The two panels "
    "have different scales. The random init is rebuilt\n"
    "with torch.manual_seed(0); Policy(), the same call agent/train_bc.py makes. The epoch-0 weights themselves were "
    "not saved, so the left panel is a reconstruction.",
)

# 5. seed fingerprint ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 6.6))
fig.subplots_adjust(left=0.08, right=0.975, top=0.83, bottom=0.26)
fig.suptitle(
    "The trained model is close to exactly one random start: seed 0", x=0.012, ha="left", fontsize=20, fontweight="bold"
)
seeds = [f["seed"] for f in fingerprint]
vals = [f["l2_init_to_bc_final"] for f in fingerprint]
ax.bar([str(s) for s in seeds], vals, color=[BLUE] + [MUTED] * (len(seeds) - 1), width=0.6)
for s, v in zip(seeds, vals, strict=True):  # both come from `fingerprint`
    ax.text(s, v + 3, f"{v:.1f}", ha="center", fontsize=14)
ax.set_title(
    "L2 distance from our imitation model (checkpoints/bc/final.pt) to a freshly built random Policy", fontsize=15
)
ax.set_xlabel("Random seed used to build the fresh Policy")
ax.set_ylim(0, max(vals) * 1.15)
ax.grid(axis="x", visible=False)
finish(
    fig,
    "05_init_fingerprint.png",
    "agent/train_bc.py calls torch.manual_seed(0) before it builds the model. A fresh Policy has weights of L2 norm "
    f"about {fingerprint[0]['init_l2_norm']:.0f}. Built with seed 0 it is "
    f"{vals[0]:.1f} away from our trained model; built with any other seed tried it is {min(vals[1:]):.0f} to "
    f"{max(vals[1:]):.0f} away (two fresh models, seeds 1 and 2, are "
    f"{weight_checks['l2_between_fresh_inits_seed1_seed2']:.0f} apart). The "
    f"{weight_checks['value_head_parameters']:,} value-head weights, which imitation does not train, are "
    "bit-identical to the seed-0 start. The epoch-0 weights were not saved as a file.",
)
print(json.dumps(weight_checks, indent=1))
