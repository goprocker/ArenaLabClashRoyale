"""Shared test setup.

Tests that drive the third-party simulator are marked `sim`. They run whenever vendor/sim is present
(locally after `bash scripts/setup_sim.sh`, and in CI, which fetches it) and are skipped with a clear
reason otherwise, so the rest of the suite still runs on a fresh clone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.env import simulator_installed  # noqa: E402 - needs ROOT on sys.path first

SIM_READY = simulator_installed()
SIM_MODULES = {"test_sim.py", "test_pipeline.py"}
SIM_TESTS = {"test_python_mask_matches_server_mask"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    skip_sim = pytest.mark.skip(reason="simulator not installed: run `bash scripts/setup_sim.sh`")
    for item in items:
        if item.path.name in SIM_MODULES or item.originalname in SIM_TESTS:
            item.add_marker(pytest.mark.sim)
        if "sim" in item.keywords and not SIM_READY:
            item.add_marker(skip_sim)
