"""Side-symmetry invariants. The game, the observation encoding, and the
action path must be perfectly mirror-symmetric between sides — a broken
direction is invisible to the agreement test (both engines share it) and to
one-directional unit tests, so these exist as a dedicated class of check.

Born from a real bug: southbound (side-1) ground units froze at exactly
y=16.0 mid-bridge, silently disabling all side-1 ground offense — discovered
only when identical policies went 32-0 by seat."""

import numpy as np

from crsim import batch
from crsim.batch_env import BatchCREnv


def test_observations_identical_at_symmetric_start():
    env = BatchCREnv(1, seed=0, shuffle=False)
    sp0, sc0 = env.obs(0)
    sp1, sc1 = env.obs(1)
    assert np.array_equal(sp0, sp1)
    assert np.array_equal(sc0, sc1)
    assert np.array_equal(env.action_mask(0), env.action_mask(1))


def test_action_roundtrip_is_mirror_exact():
    # the same action index played by either side must produce mirror-equal
    # worlds (checked through each actor's own perspective)
    action = np.array([1 + 1 * 144 + 5 * 9 + 2], dtype=np.int64)
    zeros = np.zeros(1, dtype=np.int64)
    A = BatchCREnv(1, seed=0, shuffle=False)
    B = BatchCREnv(1, seed=0, shuffle=False)
    A.step(action, zeros)
    B.step(zeros, action)
    for _ in range(30):  # long enough to march to and across the river
        A.step(zeros, zeros)
        B.step(zeros, zeros)
    spA, scA = A.obs(0)
    spB, scB = B.obs(1)
    assert np.array_equal(spA, spB)
    assert np.array_equal(scA, scB)


def test_random_play_is_statistically_side_balanced():
    # identical uniform-random policies must win comparably from both seats
    # and damage towers on both sides (the frozen-bridge bug showed up here
    # as 54-7 with side-0 towers at literally 1.0 HP fraction)
    rng = np.random.default_rng(0)
    env = BatchCREnv(32, seed=1, auto_reset=False)
    while not env.eng.done.all():
        m0, m1 = env.action_mask(0), env.action_mask(1)
        env.step(np.argmax(rng.random(m0.shape) * m0, axis=1),
                 np.argmax(rng.random(m1.shape) * m1, axis=1))
    w = env.eng.winner
    w0, w1 = int((w == 0).sum()), int((w == 1).sum())
    assert abs(w0 - w1) <= 16, f"side skew: {w0}-{w1}"
    frac = np.where(env.eng.alive[:, :6],
                    env.eng.e[batch.HP][:, :6] / env.eng.e[batch.MAXHP][:, :6],
                    0)
    f0 = float(frac[:, :3].min(axis=1).mean())
    f1 = float(frac[:, 3:].min(axis=1).mean())
    assert f0 < 0.95 and f1 < 0.95, "one side's towers were never threatened"
    assert abs(f0 - f1) < 0.25, f"tower damage skew: {f0:.3f} vs {f1:.3f}"
