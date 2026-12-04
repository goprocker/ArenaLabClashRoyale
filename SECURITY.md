# Security

CR Agent is an offline system: a PyTorch policy, a local simulator, a local Streamlit dashboard and an
Android phone driven over USB. It has no server exposed to the internet, no user accounts and no
external AI APIs. The risks that do exist, and how each one is handled:

| Risk | Measure | Where | Tested in |
|---|---|---|---|
| A tampered checkpoint runs code when loaded (pickle deserialization) | Every load goes through one function that uses `torch.load(weights_only=True)`, accepts only `.pt` files inside the repository and allow-lists the architecture config keys | `agent/common.py` (`load_checkpoint`, `resolve_checkpoint_path`) | `tests/test_security.py` |
| Screen reading returns garbage (NaN, out-of-range numbers, unknown cards) | Perceived state is sanitized before it reaches the policy: numbers clamped to legal ranges, unknown cards and sides dropped, missing towers treated as destroyed | `live/obs_builder.py` (`sanitize_state`) | `tests/test_live_inputs.py` |
| Invalid actions or settings reach the simulator | Action indices, seed counts and enemy modes are validated with clear errors | `sim/env.py` (`_validate_actions`, `CREnv.__init__`) | `tests/test_security.py`, `tests/test_sim.py` |
| HTML injection in the dashboard | The only raw HTML is the live-stream `<img>`; its URL is rebuilt from a validated `http(s)` scheme, a localhost host and a numeric port, and the other values are escaped | `dashboard/data.py` (`safe_stream_url`), `dashboard/app.py` | `tests/test_security.py`, `tests/test_dashboard.py` |
| Writing outside the results folder | `--out` for evaluations must be a plain `.json` file name; results always go to `runs/` | `agent/eval_baselines.py` | `tests/test_pipeline.py` |
| Downloads over insecure transports | The optional detector script only downloads over `https` | `live/train_yolo.py` | — |
| Third-party install scripts | The simulator and `tsx` are installed with `npm ci --ignore-scripts` at a pinned commit and lockfile | `scripts/setup_sim.sh`, `package-lock.json` | CI |
| Leaked secrets | No secrets are needed. The single optional key (`ROBOFLOW_API_KEY`, for an unused detector experiment) is read from the environment; `.env` is git-ignored and `.env.example` documents it | `.env.example`, `.gitignore` | — |
| Vulnerable dependencies | Exact version pins; `pip-audit` runs in CI on every push and Dependabot opens update PRs weekly | `requirements*.txt`, `.github/workflows/ci.yml`, `.github/dependabot.yml` | CI |
| Unsafe code patterns | `ruff` runs with the bandit (`S`) rule set; the only suppressed rules are documented in `pyproject.toml` (fixed subprocess commands for `adb`/`node`, `random` used for game seeds) | `pyproject.toml` | CI |
| Local services reachable from the network | The phone video stream binds to `127.0.0.1` only. The dashboard also binds to `127.0.0.1` only (Streamlit's own default is every interface), runs headless and sends no usage statistics, set in the repository's Streamlit config, which `streamlit run` reads when started from the repository root | `live/play.py` (`Streamer`), `.streamlit/config.toml` | `tests/test_security.py` |

## Game terms of service

Automating Clash Royale can break Supercell's terms of service. The match launcher presses *Battle*
only while multiplayer is still locked (the tutorial); after that it opens **Training Camp** from the
menu and refuses to press *Battle*, which would start a multiplayer match (`live/launcher.py`). Use a
secondary account, Training Camp or Friendly Battles only.

## Reporting a problem

Open a GitHub issue with the label `security`, or contact the maintainers privately through GitHub if
the details should not be public.
