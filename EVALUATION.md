# Rubric → evidence

Each row of the PS-AI-02 rubric, the claim made for **CR Agent**, the file that backs it, and how to check it. Paths are relative to the repository root. Run `bash scripts/setup.sh` first; it installs the pinned dependencies and fetches the simulator at its pinned commit.

## 25% — From-scratch build

| Claim | Evidence | Check |
|---|---|---|
| The policy is our own architecture: a board-as-tokens Transformer, d=128, 3 layers, 4 heads | `agent/model.py` (`Policy`). The constructor only builds layers and loads nothing | read the file |
| Training starts from random weights (`torch.manual_seed(0)`) | `agent/train_bc.py`, `main()`: `torch.manual_seed(0)` runs before `Policy()` is built. The trained BC weights sit 17.2 L2 from a fresh seed-0 network but 157–159 from seeds 1–3. The value head, which imitation does not train, is bit-identical to the seed-0 init | `python training_evidence/verify_training.py` (section 3); chart `training_evidence/charts/05_init_fingerprint.png` |
| The untrained network cannot play | Epoch-0 row in `runs/metrics.jsonl`: 0/200 wins. `runs/eval_baselines_init.json`: 4/1000 against the bot | open the files |
| No pre-trained gameplay weights and no external AI APIs | Every training script builds `Policy()` or loads this repo's own checkpoints through one loader (`agent/common.py::load_checkpoint`, `weights_only=True`, repository paths only). Shipped checkpoint hashes are in `training_evidence/manifest.json` | `git grep -n "torch.load\|requests\|openai\|anthropic" -- agent live` |
| Our own training code (imitation, PPO with masking and a KL penalty to BC, self-play) | `agent/train_bc.py`, `agent/train_ppo.py` | read the files |
| What we did not write is disclosed | `/THIRD_PARTY.md`, `training_evidence/EVIDENCE.md` §1 | read |

## 30% — Live play that beats a random or naive bot

| Claim | Evidence | Check |
|---|---|---|
| Beats a random-legal-move opponent: **996/1000 = 99.6%** (95% CI 99.0–99.8). The untrained network wins 368/1000 | `runs/eval_baselines.json`, `runs/eval_baselines_init.json`, logs alongside | `python -m agent.eval_baselines --games 1000` |
| Roughly level with the simulator's scripted bot it learned from: **52.0%** (520/1000); 66.9% when the bot gets a random deck | same files; `training_evidence/logs/final_eval.log` (1,000 games, 5 blocks of 200) | as above |
| Plays the real game on an Android phone, Training Camp only: 6 matches, 3 W / 3 L | `docs/TECHNICAL.md` §"On the phone so far"; screenshots in `training_evidence/images/dashboard_and_results/` | see `training_evidence/images/INDEX.md` |
| The live observation is built the same way as the simulator's, from sanitized screen readings | `tests/test_obs_builder.py::test_python_mask_matches_server_mask` (live-side mask == simulator mask over 11,200 states); `tests/test_live_inputs.py` (malformed readings are clamped); `live/obs_builder.py` | `python -m pytest tests/test_obs_builder.py tests/test_live_inputs.py` |
| The trained policy beats random play end to end, and the whole pipeline runs | `tests/test_pipeline.py`: random init → imitation → PPO + self-play → evaluation CLI, against the real simulator on a small budget | `python -m pytest tests/test_pipeline.py` |
| Match automation never presses multiplayer Battle | `live/launcher.py` (Training Camp via the side menu; it refuses Battle once the tutorial is over) | read the file |

## 25% — Training rigour and learning curves

| Claim | Evidence | Check |
|---|---|---|
| Curve from checkpoint 0: random init, 5 imitation epochs, 14 PPO epochs, each scored on 200 fixed held-out seeds | `runs/metrics.jsonl`; chart `training_evidence/charts/02_win_rate_by_epoch.png` | dashboard, or open the chart |
| Imitation losses and held-out accuracy logged (loss 2.80 → 0.60; exact-tile accuracy 56.4% → 77.7%) | `runs/metrics.jsonl`, `training_evidence/logs/train_bc.log`, chart `01_imitation_training.png` | open |
| PPO diagnostics logged: policy and value loss, entropy, KL to BC, clip fraction | `training_evidence/logs/train_ppo.log`, chart `03_ppo_kl_entropy.png` | open |
| Headline numbers use 1,000 games on seeds never used in training, with confidence intervals | `runs/final_eval.json`, `runs/eval_baselines*.json` (Wilson 95%) | open |
| Reproducible: fixed seeds, pinned dependencies, pinned simulator commit, deterministic simulator | `requirements.txt`, `scripts/setup_sim.sh`; `tests/test_sim.py::test_same_seeds_identical`; `tests/test_model.py::test_random_init_is_seeded_and_reproducible`; CI runs all of it on every push | `python -m pytest` |
| Training maths is tested | `tests/test_training_math.py`: GAE against a hand computation, PPO-clip, KL anchor, Wilson intervals | `python -m pytest tests/test_training_math.py` |
| Honest about noise: 200-game epoch points swing by several points, so only the 1,000-game numbers are headline results | `README.md`, `training_evidence/EVIDENCE.md` §2 | read |

## 20% — Efficiency and live dashboard

| Claim | Evidence | Check |
|---|---|---|
| **847,619 parameters**, 8.5% of the 10M budget | `agent/model.py` | `python -m agent.model` |
| Fast model: **1.18 ms per decision** for model inference only (1 CPU thread, Apple Silicon (arm64) Mac, mean of 1,000, p95 1.22 ms) and 4.84 ms on an x86-64 Windows laptop (AMD Ryzen 9 8940HX, p95 5.60 ms). Screen capture and screen reading are not included; the live loop logs its end-to-end time per decision in `runs/live.jsonl`. About 120 simulated games/s with 8 workers; a PPO epoch takes about 80 s | `runs/latency.json` (arm64), `runs/latency_x86_64.json` (x86-64); `README.md` | `python -m agent.bench_latency --out latency_<machine>.json` |
| The dashboard shows the 1,000-game held-out results, win rate by epoch (epoch 0 → final), the placement heatmap per epoch, a live phone view with detections, and the live play log; every chart has a text or table alternative | `dashboard/app.py`, `dashboard/data.py`; `tests/test_dashboard.py`; screenshots in `training_evidence/images/dashboard_and_results/` | `streamlit run dashboard/app.py` → http://127.0.0.1:8501 |

## Engineering checks

| Check | Result | Command |
|---|---|---|
| Lint (pyflakes, bugbear, bandit, pyupgrade rules) and formatting | 0 findings | `ruff check . && ruff format --check .` |
| Tests and coverage | 94 tests, 81% line coverage, 80% floor enforced in CI | `python -m pytest --cov` |
| Dependency audit | No known vulnerabilities | `pip-audit -r requirements.txt -r requirements-dev.txt` |
| Security measures | Listed with files and tests | [`SECURITY.md`](SECURITY.md) |
