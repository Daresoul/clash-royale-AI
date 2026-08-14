"""Validates BatchCREnv against CREnv (the single-match oracle): identical
observations, masks, rewards and done flags for the same match, plus
auto-reset semantics the single env does not have."""

import numpy as np

from crsim import batch, cards
from crsim.batch_env import BatchCREnv
from crsim.env import N_SCALAR, N_SPATIAL, CREnv


def make_batch(B=3, **kw):
    kw.setdefault("shuffle", False)
    kw.setdefault("auto_reset", False)
    return BatchCREnv(B, cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE,
                      seed=0, **kw)


def test_shapes():
    env = make_batch(B=4)
    sp, sc = env.obs(0)
    assert sp.shape == (4, N_SPATIAL, 16, 9) and sp.dtype == np.float32
    assert sc.shape == (4, N_SCALAR) and sc.dtype == np.float32
    assert env.action_mask(1).shape == (4, BatchCREnv.N_ACTIONS)


def test_matches_single_env_exactly_over_a_full_match():
    benv = make_batch(B=3)
    senv = CREnv(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE,
                 seed=0, shuffle=False)
    for step in range(1700):
        for side in (0, 1):
            ms = senv.action_mask(side)
            mb = benv.action_mask(side)
            assert np.array_equal(mb[0], ms), f"mask side {side} step {step}"
            sps, scs = senv.obs(side)
            spb, scb = benv.obs(side)
            assert np.array_equal(spb[0], sps), f"spatial {side} step {step}"
            assert np.array_equal(scb[0], scs), f"scalars {side} step {step}"
        # deterministic, mask-legal, card-playing action schedule
        legal0 = np.nonzero(senv.action_mask(0))[0]
        legal1 = np.nonzero(senv.action_mask(1))[0]
        a0 = int(legal0[(step * 7) % len(legal0)])
        a1 = int(legal1[(step * 5) % len(legal1)])
        A0 = np.array([a0, 0, 0])
        A1 = np.array([a1, 0, 0])
        _, (r0s, r1s), ds, _ = senv.step(a0, a1)
        _, (r0b, r1b), db, _ = benv.step(A0, A1)
        assert abs(r0b[0] - r0s) < 1e-9, f"r0 step {step}"
        assert abs(r1b[0] - r1s) < 1e-9, f"r1 step {step}"
        assert db[0] == ds
        if ds:
            break
    assert ds, "driven match never finished"


def test_frozen_matches_report_done_and_zero_reward():
    benv = make_batch(B=2)
    benv.eng.e[batch.HP, 0, 3] = 0.0  # kill s1 king in match 0
    zeros = np.zeros(2, dtype=np.int64)
    _, (r0, r1), done, _ = benv.step(zeros, zeros)
    assert done[0] and not done[1]
    assert r0[0] > 3.0  # terminal paid on the transition step
    _, (r0, r1), done, _ = benv.step(zeros, zeros)
    assert done[0]
    assert r0[0] == 0.0 and r1[0] == 0.0  # frozen afterwards


def test_auto_reset_swaps_in_a_fresh_match():
    benv = make_batch(B=2, auto_reset=True)
    zeros = np.zeros(2, dtype=np.int64)
    benv.step(zeros, zeros)
    ticks_m1 = benv.eng.tick_counts[1]
    benv.eng.e[batch.HP, 0, 3] = 0.0
    (obs0, _), (r0, _), done, info = benv.step(zeros, zeros)
    assert done[0] and not done[1]
    assert r0[0] > 3.0  # terminal reward from the finished episode
    assert info["winner"][0] == 0
    # final crowns must be reported before auto-reset wipes them
    assert info["crowns"].shape == (2, 2)
    assert info["crowns"][0, 0] == 3  # king kill = 3 crowns for side 0
    # slot 0 now holds a fresh match; returned obs are the new episode's first
    assert not benv.eng.done[0]
    assert benv.eng.tick_counts[0] == 0
    fresh = make_batch(B=1)
    fsp, fsc = fresh.obs(0)
    assert np.array_equal(obs0[0][0], fsp[0])
    assert np.array_equal(obs0[1][0], fsc[0])
    # match 1 kept running
    assert benv.eng.tick_counts[1] == ticks_m1 + 2
