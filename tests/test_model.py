"""Policy network: size budget, random init, masking and the split decoding used for training."""

from __future__ import annotations

import time

import pytest
import torch

from agent.model import (
    N_ACTIONS,
    NEG,
    OBS_DIM,
    PARAM_LIMIT,
    SLOTS,
    TILES,
    Policy,
    gate_logq,
    param_count,
    split_mask,
    split_obs,
)
from agent.model import main as model_main

G = OBS_DIM - 15  # start of the global features


def make_batch(n: int = 4, legal_slots: tuple[int, ...] = (0, 1, 2, 3), own_half_only: bool = True):
    """A synthetic observation with two towers and a full hand, and a mask over chosen slots."""
    obs = torch.zeros(n, OBS_DIM)
    obs[:, 0:6] = torch.tensor([35, 0, 3.5 / 18, 25.5 / 32, 1.0, 1.0])  # my princess tower
    obs[:, 6:12] = torch.tensor([36, 1, 9.0 / 18, 2.5 / 32, 1.0, 1.0])  # enemy king tower
    obs[:, G] = 0.7  # elixir 7
    obs[:, G + 10 : G + 14] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    obs[:, G + 14] = 5.0
    mask = torch.zeros(n, N_ACTIONS, dtype=torch.bool)
    mask[:, 0] = True
    first_row = 17 if own_half_only else 0
    for s in legal_slots:
        start = 1 + s * TILES
        mask[:, start + first_row * 18 : start + TILES] = True
    return obs, mask


@pytest.fixture(scope="module")
def policy() -> Policy:
    torch.manual_seed(0)
    return Policy().eval()


def test_parameter_count_is_within_budget(policy):
    n = param_count(policy)
    assert n == 847_619  # the number quoted in the README and EVALUATION.md
    assert n < PARAM_LIMIT


def test_param_budget_cli_fails_when_the_model_is_too_big(capsys):
    # `python -m agent.model` is CI's "Parameter budget" gate: it must exit non-zero over the limit.
    assert model_main() == 0
    assert "OK" in capsys.readouterr().out
    assert model_main({"d": 1024, "layers": 1, "heads": 4, "ff": 4096}) == 1
    assert "TOO BIG" in capsys.readouterr().out


def test_random_init_is_seeded_and_reproducible():
    torch.manual_seed(0)
    a = Policy().state_dict()
    torch.manual_seed(0)
    b = Policy().state_dict()
    torch.manual_seed(1)
    c = Policy().state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


def test_config_round_trips_into_constructor(policy):
    assert Policy(**policy.config).config == policy.config


def test_split_obs_and_mask_shapes():
    obs, mask = make_batch(3)
    parts = split_obs(obs)
    assert parts["ent_type"].shape == (3, 64)
    assert parts["hand"].tolist()[0] == [1, 2, 3, 4]
    gate, tiles = split_mask(mask)
    assert gate.shape == (3, 1 + SLOTS) and tiles.shape == (3, SLOTS, TILES)
    assert gate.all()


def test_act_only_returns_legal_actions(policy):
    obs, mask = make_batch(64, legal_slots=(1, 3))
    torch.manual_seed(0)
    actions, probs, conf = policy.act(obs, mask)
    assert actions.shape == (64,) and probs.shape == (64, 1 + SLOTS) and conf.shape == (64,)
    assert mask[torch.arange(64), actions].all()
    played_slots = {(int(a) - 1) // TILES for a in actions if a > 0}
    assert played_slots <= {1, 3}


def test_act_waits_when_nothing_is_affordable(policy):
    obs, mask = make_batch(8, legal_slots=())
    actions, probs, _ = policy.act(obs, mask)
    assert (actions == 0).all()
    assert torch.allclose(probs[:, 0], torch.ones(8))


def test_greedy_decoding_is_deterministic(policy):
    obs, mask = make_batch(4)
    a1, _, _ = policy.act(obs, mask, greedy=True)
    a2, _, _ = policy.act(obs, mask, greedy=True)
    assert torch.equal(a1, a2)


def test_gate_logq_is_a_distribution():
    gate = torch.tensor([[0.3, 1.0, -0.5, NEG, 2.0], [0.0, NEG, NEG, NEG, NEG]])
    for wait_temp, card_temp in [(1.0, 1.0), (0.1, 0.3)]:
        lq = gate_logq(gate, wait_temp, card_temp)
        assert torch.allclose(lq.exp().sum(1), torch.ones(2), atol=1e-5)
    lq = gate_logq(gate)
    assert lq[0, 3].exp() < 1e-6  # an illegal slot gets no mass
    assert torch.isclose(lq[1, 0].exp(), torch.tensor(1.0))  # no legal card -> wait for sure


def test_evaluate_scores_actions_consistently_with_act(policy):
    obs, mask = make_batch(32)
    torch.manual_seed(1)
    actions, _, _ = policy.act(obs, mask)
    logp, entropy, value, _lq, lt, play = policy.evaluate(obs, mask, actions)
    assert logp.shape == entropy.shape == value.shape == (32,)
    assert torch.isfinite(logp).all() and (logp <= 1e-5).all()
    assert (entropy >= -1e-5).all()
    assert torch.equal(play, actions > 0)
    if play.any():
        assert lt is not None and lt.shape == (int(play.sum()), TILES)


def test_single_decision_latency_on_cpu(policy):
    """Live play needs a decision well inside the 500 ms step; the measured mean is about 1.2 ms."""
    torch.set_num_threads(1)
    obs, mask = make_batch(1)
    with torch.no_grad():
        for _ in range(5):
            policy.act(obs, mask)
        t0 = time.perf_counter()
        for _ in range(20):
            policy.act(obs, mask)
    per_decision_ms = (time.perf_counter() - t0) / 20 * 1000
    assert per_decision_ms < 50
