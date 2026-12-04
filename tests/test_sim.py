import numpy as np
import pytest

from sim.env import (
    ENT_FEATS,
    MAX_ENTITIES,
    N_ACTIONS,
    OBS_DIM,
    CREnv,
    _Worker,
    decode_action,
    encode_action,
    random_masked_actions,
)

G = MAX_ENTITIES * ENT_FEATS  # start of global features


@pytest.fixture(scope="module")
def env():
    e = CREnv(4, 2)
    yield e
    e.close()


def test_shapes_and_wait_always_legal(env):
    obs, mask = env.reset(seeds=[1, 2, 3, 4])
    assert obs.shape == (4, OBS_DIM) and mask.shape == (4, N_ACTIONS)
    assert mask[:, 0].all()


def test_mask_respects_deploy_zone_and_elixir(env):
    obs, mask = env.reset(seeds=[1, 2, 3, 4])
    for i in range(4):
        elixir = obs[i, G] * 10
        assert elixir == pytest.approx(5.0)
        for a in np.flatnonzero(mask[i])[1:]:
            slot, col, row = decode_action(a)
            # opening: no tower down, so non-spell cards only on own half below the river
            card = env.card_ids[int(obs[i, G + 10 + slot]) - 1]
            if card not in ("fireball", "arrows", "zap", "rage", "freeze"):
                assert row >= 17, (card, col, row)


def test_illegal_actions_are_noops(env):
    env.reset(seeds=[1, 2, 3, 4])
    # a troop slot on the enemy half: legal masks forbid it, server must ignore it
    _, mask = env.reset(seeds=[1, 2, 3, 4])
    acts = []
    for i in range(4):
        cand = [encode_action(s, 9, 5) for s in range(4)]
        acts.append(next((a for a in cand if not mask[i, a]), 0))
    env.step(acts)
    assert not env.played[[i for i, a in enumerate(acts) if a]].any()


def test_unaffordable_slots_masked(env):
    obs, mask = env.reset(seeds=[7, 8, 9, 10])
    # spend down with random plays and check slot masks against elixir every step
    rng = np.random.default_rng(0)
    from sim.env import TILES

    costs = {
        "knight": 3,
        "archers": 3,
        "giant": 5,
        "fireball": 4,
        "musketeer": 4,
        "mini-pekka": 4,
        "baby-dragon": 4,
        "arrows": 3,
    }
    for _ in range(40):
        for i in range(4):
            elixir = obs[i, G] * 10
            for s in range(4):
                card = env.card_ids[int(obs[i, G + 10 + s]) - 1]
                any_legal = mask[i, 1 + s * TILES : 1 + (s + 1) * TILES].any()
                if abs(costs[card] - elixir) < 1e-3:
                    continue  # float32 obs can't resolve 3.99999 vs 4
                assert any_legal == (costs[card] <= elixir), (card, elixir)
        obs, mask, *_ = env.step(random_masked_actions(mask, rng))


def _rollout(seeds, n_steps=400):
    rng = np.random.default_rng(123)
    with CREnv(len(seeds), 2) as e:
        obs, mask = e.reset(seeds=seeds)
        traj = [obs.copy()]
        rews, infos = [], []
        for _ in range(n_steps):
            obs, mask, r, _d, inf = e.step(random_masked_actions(mask, rng))
            traj.append(obs.copy())
            rews.append(r.copy())
            infos += [x for x in inf if x]
    return np.stack(traj), np.stack(rews), infos


def test_same_seeds_identical():
    a = _rollout([11, 22, 33])
    b = _rollout([11, 22, 33])
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


def test_different_seeds_differ():
    a = _rollout([11, 22, 33], 50)
    b = _rollout([44, 55, 66], 50)
    assert not np.array_equal(a[0], b[0])


def test_teacher_actions_are_legal():
    with CREnv(4, 1, teacher=True) as e:
        _obs, mask = e.reset(seeds=[1, 2, 3, 4])
        plays = 0
        for _ in range(200):
            t = e.teacher
            assert mask[np.arange(4), t].all()
            plays += (t > 0).sum()
            _obs, mask, *_ = e.step(t)
        assert plays > 20


def test_dead_worker_is_reported_with_its_exit_code():
    # stderr goes to a file, not an unread pipe; when a worker dies its exit code and stderr tail are reported.
    w = _Worker()
    w.p.kill()
    w.p.wait(timeout=10)
    with pytest.raises(RuntimeError, match="sim server died"):
        w.recv()
    w.close()
    assert w.stderr.closed
