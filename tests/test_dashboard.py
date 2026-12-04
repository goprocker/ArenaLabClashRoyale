"""Dashboard: data shaping, rendering without errors, and accessibility basics."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


@pytest.fixture(scope="module")
def app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def test_read_jsonl_skips_partial_and_malformed_lines(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"a": 1}\nnot json\n[1, 2]\n{"a": 2}\n{"a": 3')  # last line is half-written
    assert data.read_jsonl(p) == [{"a": 1}, {"a": 2}]
    assert data.read_jsonl(tmp_path / "missing.jsonl") == []


def test_read_json_tolerates_missing_and_invalid(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text("{oops")
    assert data.read_json(bad) is None
    assert data.read_json(tmp_path / "nope.json") is None


def test_training_frame_and_summary_from_shipped_metrics():
    df = data.training_frame(data.read_jsonl(data.METRICS))
    assert len(df) >= 2 and df["step"].tolist() == list(range(len(df)))
    s = data.training_summary(df)
    assert s["start_win"] == 0.0  # epoch 0 is the untrained network
    assert s["best_win"] >= s["latest_win"] and s["epochs"] == len(df)
    assert data.training_frame([]).empty and data.training_summary(data.training_frame([])) == {}


def test_heatmap_frame_validates_shape_and_shares():
    grid = np.zeros((32, 18), dtype=int)
    grid[25, 4] = 3
    grid[5, 9] = 1
    hm = data.heatmap_frame(grid)
    assert len(hm) == 576 and hm["share"].sum() == pytest.approx(1.0)
    assert data.heatmap_halves(hm) == {"enemy_half": 0.25, "my_half": 0.75}
    assert data.heatmap_halves(data.heatmap_frame(np.zeros((32, 18)))) == {"enemy_half": 0.0, "my_half": 0.0}
    with pytest.raises(ValueError):
        data.heatmap_frame(np.zeros((18, 32)))


def test_final_results_table_matches_evaluation_file():
    res = data.final_results()
    shipped = json.loads(data.EVAL_FINAL.read_text())["results"]
    row = res[res["Opponent"] == data.OPPONENT_LABEL["random"]].iloc[0]
    assert row["Final model"] == shipped["random"]["win_rate"]
    assert row["Final model"] > row["Untrained (epoch 0)"]


def test_decision_text_and_latency_helpers():
    names = {"knight": "Knight"}
    assert data.decision_text({"action": 0}, names) == "Wait"
    assert data.decision_text({"action": 5, "card": "knight", "tile": [3, 20]}, names) == "Play Knight at tile (3, 20)"
    live = [{"latency_ms": {"total": 40, "capture": 10, "perceive": 20, "model": 2, "act": 8}, "action": 0}] * 3
    df = data.latency_frame([*live, {"no_latency": True}])
    assert len(df) == 3 and df["total_ms"].median() == 40
    assert data.stage_latency(df).iloc[0]["perceive"] == 20


def test_dashboard_renders_without_exceptions(app):
    assert not app.exception
    assert app.title[0].value.startswith("CR Agent")


def test_dashboard_shows_rubric_evidence(app):
    labels = {m.label: m.value for m in app.metric}
    assert labels["vs random bot"].endswith("%")  # live play beats a random bot
    assert "Random init win rate" in labels  # curve starts at epoch 0
    headers = [h.value for h in app.header]
    assert any("Final evaluation" in h for h in headers)
    assert any("Training" in h for h in headers)


def test_reference_values_are_not_coloured_as_changes(app):
    # "untrained: 36.8%" is a reference, not a gain or a loss: no red/green colour or arrow.
    refs = [m for m in app.metric if m.label in ("vs random bot", "vs scripted bot")]
    assert len(refs) == 2
    for m in refs:
        assert m.proto.delta.startswith("untrained:")
        assert m.proto.color == type(m.proto).GRAY


def test_accessibility_single_h1_and_ordered_headings(app):
    assert len(app.title) == 1  # exactly one page-level heading
    assert len(app.header) >= 3 and len(app.subheader) >= 1


def test_accessibility_every_chart_has_a_text_alternative(app):
    """Each chart section is followed by a caption, markdown summary or data table with the same data."""
    text = " ".join(c.value for c in app.caption) + " ".join(m.value for m in app.markdown)
    assert "Text version" in text  # win-rate curve described in words
    assert re.search(r"\d+% on my half", text)  # heatmap described in words
    assert len(app.dataframe) >= 2  # result table and most-used-tiles table


def test_accessibility_raw_html_images_have_alt_text():
    source = Path(APP).read_text()
    tags = re.findall(r"<img\s[^>]*>", source)
    assert tags, "expected the live-stream <img> tags"
    for tag in tags:
        assert 'alt="' in tag


def _write_live_fixture(root: Path, stream: str | None, tile_probs: list[float] | None) -> None:
    """A live state and decision log shaped exactly like the ones live/play.py writes."""
    import time

    import cv2

    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(runs / "live_frame.jpg"), np.zeros((64, 32, 3), dtype=np.uint8))
    state = {
        "ts": time.time(),
        "mode": "DRY-RUN",
        "paused": False,
        "pid": 1234,
        "stream": stream,
        "in_battle": True,
        "units": 2,
        "elixir": 6.5,
        "action": 1 + 2 * 18 + 20 * 18,
        "card": "knight",
        "tile": [2, 20],
        "hand": ["knight", "archers", "giant", "fireball"],
        "next_card": "musketeer",
        "probs": [0.1, 0.9, 0.0, 0.0, 0.0],
        "towers": {"my": [1.0, 1.0, 1.0], "enemy": [0.5, 1.0, 1.0]},
        "latency_ms": {"capture": 10, "perceive": 25, "model": 2, "act": 5, "total": 42},
        "tile_card": "knight",
        "tile_probs": tile_probs,
        "tile_best": [2, 20] if tile_probs else None,
        "tile_max": 0.4 if tile_probs else None,
    }
    (runs / "live_state.json").write_text(json.dumps(state))
    rows = [
        {
            "latency_ms": state["latency_ms"],
            "action": a,
            "skip": None,
            "dry_run": True,
            "battle_t": 10.0 + i,
            "card": "knight",
            "tile": [2, 20],
            "p_play": 0.9,
            "tile_conf": 0.4,
            "elixir": 6.0,
            "tapped": False,
        }
        for i, a in enumerate([0, 400, 0, 401])
    ]
    (runs / "live.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


@pytest.mark.parametrize(
    ("stream", "tile_probs"),
    [("http://127.0.0.1:8765", None), (None, [1 / 576] * 576), ("http://evil.example.com", None)],
)
def test_live_view_renders_from_play_loop_output(tmp_path, monkeypatch, stream, tile_probs):
    _write_live_fixture(tmp_path, stream, tile_probs)
    runs = tmp_path / "runs"
    for name, fname in [
        ("LIVE_STATE", "live_state.json"),
        ("LIVE_FRAME", "live_frame.jpg"),
        ("LIVE", "live.jsonl"),
        ("LAUNCH_STATUS", "launcher_status.json"),
    ]:
        monkeypatch.setattr(data, name, runs / fname)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Model decision:" in text and "Knight" in text
    assert "evil.example.com" not in text  # untrusted stream hosts never reach the page
    labels = {m.label: m.value for m in at.metric}
    assert labels["Median latency"] == "42 ms"
