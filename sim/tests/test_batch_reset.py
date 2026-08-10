"""Per-match clocks and in-place match reset in BatchEngine — the two
prerequisites for auto-resetting training rollouts (a fresh match must not
inherit another match's double-elixir time or overtime flag)."""

import numpy as np

from crsim import batch, cards
from crsim.batch import BatchEngine


def make(B=2, **kw):
    kw.setdefault("shuffle", False)
    return BatchEngine(B, cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE,
                       seed=0, **kw)


def test_reset_match_restores_initial_state():
    benv = make()
    for _ in range(50):
        benv.tick()
    benv.play_single(0, 0, 1, 4.5, 8.0)
    benv.e[batch.HP, 0, 3] = 0.0  # kill s1 king in match 0
    benv.tick()
    assert benv.done[0]

    benv.reset_match(0)
    fresh = make()
    assert not benv.done[0]
    assert benv.winner[0] == -2
    assert not benv.overtime[0]
    assert benv.tick_counts[0] == 0
    assert benv.elixir[0, 0] == 5.0 and benv.elixir[1, 0] == 5.0
    assert list(benv.crowns[:, 0]) == [0, 0]
    assert np.array_equal(benv.alive[0], fresh.alive[0])
    assert np.array_equal(benv.e[:, 0], fresh.e[:, 0])
    assert np.array_equal(benv.cycles[:, 0], fresh.cycles[:, 0])
    assert not benv.king_active[:, 0].any()
    assert not benv.opened[:, :, 0].any()


def test_reset_match_leaves_other_matches_untouched():
    benv = make()
    for _ in range(100):
        benv.tick()
    benv.play_single(1, 0, 1, 4.5, 8.0)
    snapshot_e = benv.e[:, 1].copy()
    snapshot_cyc = benv.cycles[:, 1].copy()
    snapshot_el = benv.elixir[:, 1].copy()
    benv.reset_match(0)
    assert np.array_equal(benv.e[:, 1], snapshot_e)
    assert np.array_equal(benv.cycles[:, 1], snapshot_cyc)
    assert np.array_equal(benv.elixir[:, 1], snapshot_el)


def test_clocks_are_per_match_after_reset():
    benv = make()
    for _ in range(1250):  # t = 125 s: match clock in double-elixir time
        benv.tick()
    benv.reset_match(0)
    benv.elixir[:, :] = 0.0
    for _ in range(28):  # 2.8 s
        benv.tick()
    # fresh match regenerates at single rate, old match at double
    assert abs(benv.elixir[0, 0] - 1.0) < 0.01
    assert abs(benv.elixir[0, 1] - 2.0) < 0.01


def test_reset_match_reshuffles_from_engine_rng():
    benv = make(shuffle=True)
    first = benv.cycles[:, 0].copy()
    seen_different = False
    for _ in range(8):
        benv.reset_match(0)
        if not np.array_equal(benv.cycles[:, 0], first):
            seen_different = True
            break
    assert seen_different  # deck order is re-drawn, not frozen
