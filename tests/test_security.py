"""Security: checkpoint loading cannot execute code, untrusted inputs are validated, HTML is not injected."""

from __future__ import annotations

import pickle
import tomllib

import pytest
import torch

import agent.common as common
from agent.common import CheckpointError, load_checkpoint, load_policy, resolve_checkpoint_path, save_ckpt
from agent.model import Policy
from dashboard.data import safe_stream_url
from sim.env import CREnv, encode_action


class _Exploit:
    """A pickle payload that would run code on load if deserialized unsafely."""

    def __reduce__(self):
        return (exec, ("import pathlib; pathlib.Path('PWNED').write_text('x')",))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Point the checkpoint loader's repository root at a temporary directory."""
    monkeypatch.setattr(common, "ROOT", tmp_path)
    return tmp_path


def test_shipped_checkpoints_load_with_weights_only():
    for path in ("checkpoints/bc/final.pt", "checkpoints/ppo/final.pt"):
        ck = load_checkpoint(path)
        assert set(ck) == {"model", "config", "meta"}


def test_save_then_load_round_trip(repo):
    torch.manual_seed(0)
    policy = Policy()
    save_ckpt(policy, repo / "ck.pt", {"phase": "test", "epoch": 1})
    loaded, meta = load_policy(repo / "ck.pt", torch.device("cpu"))
    assert meta == {"phase": "test", "epoch": 1}
    assert all(
        torch.equal(a, b) for a, b in zip(policy.state_dict().values(), loaded.state_dict().values(), strict=True)
    )


def test_pickle_payload_is_refused(repo, monkeypatch):
    monkeypatch.chdir(repo)
    torch.save({"model": {}, "evil": _Exploit()}, repo / "evil.pt", pickle_protocol=pickle.HIGHEST_PROTOCOL)
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(repo / "evil.pt")
    assert not (repo / "PWNED").exists()


def test_checkpoint_outside_repository_is_refused(repo, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere") / "ck.pt"
    torch.save({"model": {}}, outside)
    with pytest.raises(CheckpointError, match="inside the repository"):
        resolve_checkpoint_path(outside)
    with pytest.raises(CheckpointError, match="inside the repository"):
        resolve_checkpoint_path("../../etc/passwd.pt")


def test_non_checkpoint_files_are_refused(repo):
    (repo / "notes.txt").write_text("hello")
    with pytest.raises(CheckpointError, match=r"\.pt"):
        resolve_checkpoint_path("notes.txt")
    with pytest.raises(CheckpointError, match="not found"):
        resolve_checkpoint_path("missing.pt")


def test_unexpected_config_keys_are_refused(repo):
    torch.save({"model": {}, "config": {"d": 128, "__class__": "os.system"}}, repo / "bad.pt")
    with pytest.raises(CheckpointError, match="unexpected config keys"):
        load_checkpoint("bad.pt")


@pytest.mark.parametrize(
    "url",
    [
        "http://evil.example.com:8000",
        "javascript:alert(1)",
        'http://127.0.0.1:8000"><script>alert(1)</script>',
        "file:///etc/passwd",
        None,
        42,
    ],
)
def test_untrusted_stream_urls_are_rejected_or_neutralized(url):
    out = safe_stream_url(url)
    assert out is None or (out.startswith("http://127.0.0.1") and "<" not in out and '"' not in out)


def test_local_stream_url_is_accepted():
    assert safe_stream_url("http://127.0.0.1:8765/phone") == "http://127.0.0.1:8765"


def test_env_rejects_unknown_enemy_mode_before_starting_processes():
    with pytest.raises(ValueError, match="enemy must be one of"):
        CREnv(2, 1, enemy="remote-api")


def test_dashboard_listens_on_localhost_only():
    # The dashboard can start phone matches, so `streamlit run` must not listen on every interface.
    cfg = tomllib.loads((common.ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["address"] == "127.0.0.1"
    assert cfg["server"]["headless"] is True
    assert cfg["browser"]["gatherUsageStats"] is False


@pytest.mark.parametrize("args", [(4, 0, 0), (0, 18, 0), (0, 0, 32), (-1, 0, 0)])
def test_encode_action_rejects_out_of_range(args):
    with pytest.raises(ValueError):
        encode_action(*args)
