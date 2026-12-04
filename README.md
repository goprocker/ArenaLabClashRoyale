# CR Agent: a Clash Royale agent trained from blank weights

**PS-AI-02 — Build & train a deep learning model from scratch to play Clash Royale.** An 847,619-parameter
Transformer policy that starts from random weights, learns by imitation and then reinforcement learning
in a headless simulator, beats a random-move bot in **99.6%** of 1,000 held-out games, and plays live
Training Camp matches on an Android phone. The network itself needs about 1.2 ms per decision on one CPU
thread of an Apple Silicon (arm64) Mac and about 4.8 ms on an x86-64 Windows laptop (model inference
only; screen capture and screen reading on the phone take longer).

[![CI](https://github.com/NINJA981/arena-lab-clash-royale-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/NINJA981/arena-lab-clash-royale-rl/actions/workflows/ci.yml)
![params](https://img.shields.io/badge/parameters-847%2C619_(%3C10M)-blue)
![tests](https://img.shields.io/badge/tests-94_passing-brightgreen)
![coverage](https://img.shields.io/badge/coverage-81%25-brightgreen)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

| | |
|---|---|
| Live demo | Runs locally (it drives a phone over USB): `streamlit run dashboard/app.py` → http://127.0.0.1:8501 |
| Submission checkpoint | [`checkpoints/ppo/final.pt`](checkpoints/ppo/final.pt) (3.4 MB) |
| Rubric → evidence map | [`EVALUATION.md`](EVALUATION.md) |
| Full training evidence | [`training_evidence/EVIDENCE.md`](training_evidence/EVIDENCE.md) |
| Technical details | [`docs/TECHNICAL.md`](docs/TECHNICAL.md) (observation, model, perception, live play) |

---

## The problem and how this solves it

The [problem statement](PROBLEM.md) asks for a compact (<10M parameters) deep learning agent, trained
from blank random weights without pre-trained gameplay models or external AI APIs, that plays Clash
Royale in real time, beats a random or naive bot, and comes with a live dashboard showing a placement
heatmap and win-rate progression from epoch 1 to the final checkpoint.

| Requirement in the problem statement | How CR Agent meets it | Where |
|---|---|---|
| Compact model, under 10M parameters | 847,619 parameters (8.5% of the budget), checked by a test and in CI | [`agent/model.py`](agent/model.py), `tests/test_model.py` |
| Blank random weights, no pre-trained gameplay models | Built from `torch.manual_seed(0)`; only this repo's own checkpoints are ever loaded | [`agent/train_bc.py`](agent/train_bc.py), [`agent/common.py`](agent/common.py) |
| Trained by imitation, RL or self-play | Imitation of the simulator's bot (20,000 games), then PPO with action masking and a KL anchor, then self-play | [`agent/train_bc.py`](agent/train_bc.py), [`agent/train_ppo.py`](agent/train_ppo.py) |
| No external AI APIs for decisions | The policy runs locally on CPU; nothing in the decision path makes a network call | [`live/play.py`](live/play.py) |
| Reads the board, manages elixir, picks counters and exact tiles | Board-as-tokens observation (64 units + elixir, towers, hand); one action = wait, or one of 4 cards × 576 tiles, masked by elixir and deploy rules | [`sim/env.py`](sim/env.py), [`live/obs_builder.py`](live/obs_builder.py) |
| Plays live and autonomously, in real time | Phone screen → same 399-float observation → policy → two ADB taps, Training Camp only | [`live/`](live/) |
| Beats a random or naive bot | **99.6%** vs random legal moves (1,000 held-out games); the untrained network wins 36.8% | [`runs/eval_baselines.json`](runs/eval_baselines.json) |
| Live dashboard: placement heatmap and win rate from epoch 1 to final | Streamlit dashboard: held-out results, win rate by epoch from epoch 0, per-epoch placement heatmap, live phone view and decision log | [`dashboard/app.py`](dashboard/app.py) |
| Training Camp / Friendly Battles only | The launcher refuses to press multiplayer *Battle* | [`live/launcher.py`](live/launcher.py) |

## Results

All simulator numbers use **held-out seeds** (from 10,000,000; never used in training) and **1,000 games
per row**, with Wilson 95% intervals. The policy samples its moves, so re-running an evaluation gives
numbers a few points either side of these.

| Opponent | Untrained network (epoch 0) | After imitation | **Final (imitation → PPO → self-play)** |
|---|---|---|---|
| Random legal moves | 36.8% (368/1000) | — | **99.6%** (996/1000, CI 99.0–99.8) |
| Simulator's scripted bot, same deck | 0.4% (4/1000) | 46.7% | **52.0%** (520/1000, CI 48.9–55.1) |
| Scripted bot with a random deck | — | 61.7% | **66.9%** |
| Idle opponent (sanity check) | 100% | — | 100% |

Sources: [`runs/eval_baselines.json`](runs/eval_baselines.json), [`runs/eval_baselines_init.json`](runs/eval_baselines_init.json),
[`training_evidence/logs/final_eval.log`](training_evidence/logs/final_eval.log). The scripted bot is also the
teacher; mirrored onto our side it wins 44.5%, so the final policy is slightly stronger than what it imitated.

**On a real phone** (tutorial and Training Camp, against the game's trainer AI): 3 wins and 3 losses over
6 matches (W 3–0, L 1–2, L 0–3, W 3–1, W 2–0, L 0–1). That is a small sample; each match is described in
[`docs/TECHNICAL.md`](docs/TECHNICAL.md#on-the-phone-so-far), with screenshots in
[`training_evidence/images/`](training_evidence/images/INDEX.md).

![Win rate against the scripted bot by epoch, from random initialisation](training_evidence/charts/02_win_rate_by_epoch.png)

*Win rate against the scripted bot at every epoch, from the untrained network (epoch 0) through imitation and
PPO. Each point is 200 games, so neighbouring points vary by several percentage points.*

## Architecture

```mermaid
flowchart LR
  subgraph Train["Training (headless simulator, ~120 games/s)"]
    S["Simulator<br/>8 Node workers"] -->|"399-float obs + legal mask"| P
    T["Scripted bot,<br/>run on a mirrored board"] -->|"teacher actions"| BC["Imitation<br/>20,000 games"]
    BC --> P["Policy<br/>847,619 params"]
    P -->|"PPO + KL to imitation,<br/>then self-play"| P
  end
  subgraph Live["Live (Android phone)"]
    C["scrcpy frames"] --> R["Screen reading<br/>elixir, hand, towers, enemies"]
    R -->|"sanitized, same 399-float obs"| P2["Same policy"]
    P2 -->|"wait, or card + tile"| A["ADB taps"]
  end
  P -. "checkpoint" .-> P2
  P2 --> D["Dashboard<br/>results, win rate by epoch,<br/>heatmap, live view"]
```

- **Observation:** 64 entity tokens `[type, side, x, y, hp, valid]` plus elixir, time, tower HP, hand and
  next card. The board is mirrored so the agent always plays from the bottom.
- **Action:** `0` = wait, otherwise `1 + slot·576 + row·18 + col` (2,305 actions), masked by the
  simulator's own deploy and elixir rules.
- **Network:** `[CLS, STATE, HAND×4, NEXT, UNIT×64]` tokens → 3-layer Transformer (d=128, 4 heads), with a
  gate head (wait + card pointer), an 18×32 tile head and a detached value head.
- **Reward:** +1 win, −1 loss, plus 0.5 × the change in tower-damage difference.

## Tech stack

Python 3.14, PyTorch 2.15 (CPU or Apple MPS), NumPy, Streamlit + Altair (dashboard), OpenCV + scrcpy +
ADB (live play), Node 24 + `tsx` (simulator bridge), pytest, ruff, GitHub Actions. No cloud services: the
problem statement forbids external AI APIs for decisions, and everything runs on one laptop.

## Evaluation criteria

| Criterion | What was done | Files |
|---|---|---|
| **Problem Statement Alignment** | Every requirement maps to working code and measured evidence (table above); held-out results and the epoch-0-to-final curve are on the dashboard | `EVALUATION.md`, `dashboard/app.py`, `runs/` |
| **Code Quality** | One agent, clear packages (`agent/`, `sim/`, `live/`, `dashboard/`); ruff with pyflakes, bugbear, bandit and pyupgrade rules: 0 findings; type hints and docstrings on public functions; named constants; pure functions split out of training loops | `pyproject.toml`, `agent/train_ppo.py`, `dashboard/data.py` |
| **Security** | Checkpoints load with `weights_only=True` from inside the repo only; screen-read input is sanitized; action and argument validation; HTML-safe dashboard; pinned dependencies, `pip-audit` and Dependabot; no secrets needed | [`SECURITY.md`](SECURITY.md), `agent/common.py`, `live/obs_builder.py` |
| **Efficiency** | 847,619 parameters; model inference 1.18 ms per decision on one CPU thread of an Apple Silicon (arm64) Mac (p95 1.22 ms), 4.84 ms on an x86-64 Windows laptop with an AMD Ryzen 9 8940HX (p95 5.60 ms); tile head runs only on rows that play a card; ~120 simulated games/s across 8 workers; cached dashboard reads | `runs/latency.json`, `runs/latency_x86_64.json`, `agent/model.py`, `sim/env.py` |
| **Testing** | 94 tests, 81% line coverage, CI on every push: model, security, input sanitization, training maths, dashboard rendering and accessibility, and end-to-end random-init → imitation → PPO → evaluation runs against the real simulator | `tests/`, `.github/workflows/ci.yml` |
| **Accessibility** | Dashboard: one page heading and ordered sections, a text or table alternative for every chart, phases distinguished by marker shape as well as colour, alt text on images. Repo: one-command setup, pinned simulator source, clear errors when something is missing | `dashboard/app.py`, `tests/test_dashboard.py`, `scripts/setup.sh` |

## Setup, run and test

Requirements: Python 3.12+ (3.14 used), Node 20+ and git. For live play only: `adb`, `scrcpy` and an
Android phone with USB debugging.

```bash
git clone https://github.com/NINJA981/arena-lab-clash-royale-rl.git && cd arena-lab-clash-royale-rl
bash scripts/setup.sh                       # venv, pinned dependencies, simulator at its pinned commit

.venv/bin/python -m agent.model             # 847,619 parameters, 8.5% of the 10M limit
.venv/bin/python -m pytest                  # 94 tests (simulator tests run because setup fetched it)
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/streamlit run dashboard/app.py    # dashboard on http://127.0.0.1:8501
```

Reproduce the evidence:

```bash
.venv/bin/python training_evidence/verify_training.py                 # hashes, random-init fingerprint, quick checks (~40 s)
.venv/bin/python -m agent.eval_baselines --games 1000                 # final model vs random / idle / scripted bot (~5 min)
.venv/bin/python -m agent.eval_baselines --ckpt init --games 1000 --out eval_baselines_init.json
.venv/bin/python -m agent.bench_latency                               # decision latency, writes runs/latency.json
```

Retrain from scratch: `python -m agent.train_bc` (20,000 teacher games, then imitation), then
`python -m agent.train_ppo`. Live play: see [`docs/TECHNICAL.md`](docs/TECHNICAL.md#live-play).

**Environment variables:** none are needed. `ROBOFLOW_API_KEY` is read only by the optional, unused
detector experiment `live/train_yolo.py` (see [`.env.example`](.env.example)).

## Repository layout

```
agent/              policy network, imitation and PPO training, evaluation, latency benchmark
sim/                Python wrapper and Node bridge for the third-party simulator
live/               phone capture, calibration, screen reading, observation builder, play loop
dashboard/          Streamlit dashboard (app.py) and its tested data layer (data.py)
checkpoints/        the two shipped checkpoints: bc/final.pt and ppo/final.pt
runs/               evaluation results, per-epoch training metrics, latency
training_evidence/  logs, charts, file hashes and a verification script
tests/              94 pytest tests
scripts/            setup.sh (everything) and setup_sim.sh (simulator only)
config/             card metadata, phone calibration, launcher settings
docs/TECHNICAL.md   observation and action contract, model, perception, live play
```

## Assumptions and limitations

- **Simulator.** Training uses an open-source Clash Royale clone ([Tamoura/clash-royale-clone](https://github.com/Tamoura/clash-royale-clone)
  at commit `23b483e5`), unmodified and fetched at setup rather than redistributed. It approximates the real
  game; its scripted bot is both the imitation teacher and the main opponent.
- **PPO adds a little on top of imitation** (46.7% → 52.0% against the scripted bot); most of the skill comes
  from imitation. The win against a random bot is decisive (99.6%).
- **The live sample is small:** 6 phone matches, 3 W / 3 L. The simulator results are the statistically
  meaningful ones.
- **Screen reading is hand-written** (template matching and colour rules, not a trained detector): enemy troops
  are seen as positions without types, and our own troops are not seen.
- **Coverage gaps:** the phone loop (`live/play.py` `main`) and parts of perception need a real phone and
  screenshots, so they are tested only through their pure helpers.
- **Rules followed:** Training Camp / Friendly Battles only, on a secondary account; weights trained from random
  initialisation inside this project; no external AI APIs at decision time. Third-party code and ideas are listed
  in [`THIRD_PARTY.md`](THIRD_PARTY.md).

Licensed under MIT ([`LICENSE`](LICENSE)); third-party components keep their own terms.
