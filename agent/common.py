"""Shared paths, checkpoint I/O, metrics logging and evaluation against the built-in bot."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from sim.env import COLS, ROWS, TILES, CREnv

if TYPE_CHECKING:
    from agent.model import Policy

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CKPT = ROOT / "checkpoints"
METRICS = RUNS / "metrics.jsonl"
EVAL_SEED0 = 10_000_000  # evaluation seeds start here; training seeds are all below it

# Evaluation decoding: near-greedy play/wait (temperature 0.1); card and tile choice sharpened too.
EVAL_TEMPS = {"wait_temp": 0.1, "card_temp": 0.3, "tile_temp": 0.3}

# Architecture keys a checkpoint may set; anything else in a checkpoint's config is rejected.
ALLOWED_CONFIG_KEYS = frozenset({"d", "layers", "heads", "ff", "dropout"})
CHECKPOINT_SUFFIX = ".pt"


class CheckpointError(ValueError):
    """Raised for a checkpoint that is missing, outside the repo, or malformed."""


def log_metrics(row: dict[str, Any]) -> None:
    """Append one JSON row (with a timestamp) to runs/metrics.jsonl."""
    RUNS.mkdir(exist_ok=True)
    row = {"ts": time.time(), **row}
    with METRICS.open("a") as f:
        f.write(json.dumps(row) + "\n")


def save_ckpt(policy: Policy, path: Path, meta: dict[str, Any]) -> None:
    """Save weights, the architecture config and metadata. Plain tensors and dicts only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "config": dict(policy.config), "meta": meta}, path)


def resolve_checkpoint_path(path: str | Path, root: Path | None = None) -> Path:
    """Return an absolute path to a .pt file inside `root` (default: the repository), or raise CheckpointError."""
    root = root or ROOT
    p = Path(path)
    p = (p if p.is_absolute() else root / p).resolve()
    if p.suffix != CHECKPOINT_SUFFIX:
        raise CheckpointError(f"checkpoint must be a {CHECKPOINT_SUFFIX} file: {p.name}")
    if not p.is_relative_to(root.resolve()):
        raise CheckpointError(f"checkpoint must be inside the repository ({root}): {p}")
    if not p.is_file():
        raise CheckpointError(f"checkpoint not found: {p}")
    return p


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint safely.

    `weights_only=True` makes torch refuse anything but tensors and plain containers, so a
    tampered .pt file cannot run code on load (pickle deserialization). The config is also
    checked against an allow-list before it is passed to the model constructor.
    """
    p = resolve_checkpoint_path(path)
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "model" not in ck:
        raise CheckpointError(f"{p.name}: expected a dict with a 'model' state dict")
    config = ck.get("config", {})
    if not isinstance(config, dict) or not set(config) <= ALLOWED_CONFIG_KEYS:
        raise CheckpointError(f"{p.name}: unexpected config keys {sorted(set(config) - ALLOWED_CONFIG_KEYS)}")
    return ck


def load_policy(path: str | Path, dev: torch.device | None = None) -> tuple[Policy, dict[str, Any]]:
    """Build a Policy from a checkpoint; returns (policy in eval mode on `dev`, metadata)."""
    from agent.model import Policy, device

    dev = dev or device()
    ck = load_checkpoint(path)
    p = Policy(**ck.get("config", {}))
    p.load_state_dict(ck["model"])
    return p.to(dev).eval(), ck.get("meta", {})


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a win rate (95% by default); (0, 0) when n == 0."""
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def summarize_results(results: list[dict[str, Any]]) -> dict[str, float]:
    """Win/loss/draw rates and mean crowns from a list of finished-game infos."""
    n = len(results)
    if n == 0:
        raise ValueError("no finished games to summarize")
    wins = sum(r["winner"] == "player" for r in results)
    losses = sum(r["winner"] == "enemy" for r in results)
    return {
        "win_rate": wins / n,
        "loss_rate": losses / n,
        "draw_rate": (n - wins - losses) / n,
        "crowns_for": float(np.mean([r["crowns"][0] for r in results])),
        "crowns_against": float(np.mean([r["crowns"][1] for r in results])),
    }


@torch.no_grad()
def evaluate(
    policy: Policy,
    n_games: int = 200,
    enemy_deck: str = "default",
    workers: int = 8,
    temps: dict[str, float] | None = None,
    seed0: int = EVAL_SEED0,
    opponent: Policy | None = None,
) -> dict[str, Any]:
    """Play n_games (one per env, fixed seeds) against the built-in bot, or against `opponent`.

    Returns win/loss/draw rates, mean crowns, cards per game and a [32][18] placement heatmap.
    """
    temps = temps or EVAL_TEMPS
    dev = next(policy.parameters()).device
    was_training = policy.training
    policy.eval()
    enemy = "policy" if opponent is not None else "bot"
    heat = np.zeros((ROWS, COLS), dtype=np.int64)
    results: list[dict[str, Any] | None] = [None] * n_games
    with CREnv(n_games, workers, enemy_deck=enemy_deck, enemy=enemy) as env:
        obs, mask = env.reset(seeds=[seed0 + i for i in range(n_games)])
        active = np.ones(n_games, dtype=bool)
        while active.any():
            a, _, _ = policy.act(torch.from_numpy(obs).to(dev), torch.from_numpy(mask).to(dev), **temps)
            a = a.cpu().numpy()
            ea = None
            if opponent is not None:
                ea, _, _ = opponent.act(
                    torch.from_numpy(env.enemy_obs).to(dev), torch.from_numpy(env.enemy_mask).to(dev), **temps
                )
                ea = ea.cpu().numpy()
            obs, mask, _, done, infos = env.step(a, ea)
            for i in np.flatnonzero(active & env.played):
                t = (a[i] - 1) % TILES
                heat[t // COLS, t % COLS] += 1
            for i in np.flatnonzero(active & done):
                results[i] = infos[i]
                active[i] = False
    if was_training:
        policy.train()
    return {
        **summarize_results(results),
        "cards_per_game": float(np.mean([r["cards_played"] for r in results])),
        "heatmap": heat.tolist(),
    }
