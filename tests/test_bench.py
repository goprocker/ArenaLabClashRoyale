"""Latency benchmark writes the numbers quoted in the README."""

from __future__ import annotations

import json

import pytest

from agent import bench_latency


def test_latency_benchmark_writes_report(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_latency, "RUNS", tmp_path)
    bench_latency.main(n=20, out="latency_test.json")
    out = json.loads((tmp_path / "latency_test.json").read_text())
    assert out["decisions"] == 20 and out["threads"] == 1
    assert out["measures"].startswith("model inference only")
    assert 0 < out["ms_p50"] <= out["ms_p95"] < 100


@pytest.mark.parametrize("name", ["../latency.json", "latency.txt", "sub/latency.json"])
def test_latency_benchmark_only_writes_plain_json_names_under_runs(name):
    with pytest.raises(ValueError, match=r"plain \.json file name"):
        bench_latency.main(n=1, out=name)


@pytest.mark.parametrize(
    "path",
    ["runs/latency.json", "runs/latency_x86_64.json"],
)
def test_committed_latency_reports_name_their_hardware(path):
    from agent.common import ROOT

    report = json.loads((ROOT / path).read_text())
    assert report["threads"] == 1 and report["decisions"] >= 1000
    assert report["machine"]  # the README quotes these numbers with the hardware they came from
