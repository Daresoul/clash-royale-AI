"""Match-rule fidelity fixes from the Basics-of-Battle wiki audit
(2026-08-15): elixir schedule, tiebreaker semantics, 3-3 draws, and
continuous building decay.

Real rules verified:
  - double elixir after 2:00 of regulation; TRIPLE only in the LAST
    minute of overtime (Nov-2019 change) — not the whole overtime;
  - the tiebreaker kills the tower with the least ABSOLUTE health, not
    the lowest HP fraction;
  - simultaneous king destruction is a 3-3 draw;
  - buildings gradually lose health once deployed (hp/lifetime per
    second — the wiki's "Hitpoints lost per second" column), instead of
    standing at full HP until a hard timer.

Reference engine only — batch parity comes from tests/test_agreement.py.
"""

import numpy as np

from crsim import cards
from crsim.engine import ELIXIR_PER_TICK, Engine

CANNON = cards.CARD_BY_NAME["Cannon"].cid


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def rate_at(tick_count):
    eng = make_engine()
    eng.tick_count = tick_count
    eng.overtime = tick_count >= 1800
    eng.elixir[:] = 0.0
    eng.tick()
    return float(eng.elixir[0]) / float(ELIXIR_PER_TICK)


def test_elixir_schedule_single_double_triple():
    assert abs(rate_at(600) - 1.0) < 1e-4     # regulation, first 2 min
    assert abs(rate_at(1300) - 2.0) < 1e-4    # last minute of regulation
    assert abs(rate_at(1850) - 2.0) < 1e-4    # FIRST minute of overtime: x2
    assert abs(rate_at(2450) - 3.0) < 1e-4    # last minute of overtime: x3


def test_tiebreaker_uses_absolute_hp_not_fraction():
    eng = make_engine()
    eng.overtime = True
    eng.tick_count = 2999                    # next tick hits 300.0s
    # s0's lowest tower by FRACTION is its king (3000/4824 = 0.62);
    # s1's lowest by fraction is a princess (2500/3052 = 0.82) — but by
    # ABSOLUTE health s1's 2500 < s0's 3000, so s1 must lose.
    eng.hp[0] = np.float32(3000.0)
    eng.hp[5] = np.float32(2500.0)
    eng.tick()
    assert eng.done
    assert eng.winner == 0, "tiebreaker kills the least-HP tower (absolute)"


def test_tiebreaker_at_1_1_compares_surviving_towers():
    """Destroyed towers are OUT of the tiebreaker comparison (they're
    gone, not 'zero HP') — a 1-1 timeout compares each side's weakest
    SURVIVING tower. Counting dead towers as 0 made every 1-1 timeout a
    draw."""
    eng = make_engine()
    eng.hp[1] = 0.0                          # s0 loses left princess
    eng.hp[4] = 0.0                          # s1 loses left princess
    eng.tick()                               # crowns 1-1
    assert eng.crowns == [1, 1]
    eng.overtime = True
    eng.tick_count = 2999
    eng.hp[2] = np.float32(2000.0)           # s0's weakest survivor
    eng.hp[5] = np.float32(1500.0)           # s1's weakest survivor: lower
    eng.tick()
    assert eng.done
    assert eng.winner == 0, "s1's 1500-hp tower dies first; s1 loses"


def test_simultaneous_king_kill_is_a_draw():
    eng = make_engine()
    eng.hp[0] = 0.0
    eng.hp[3] = 0.0
    eng.tick()
    assert eng.done
    assert eng.crowns == [3, 3]
    assert eng.winner == -1


def test_buildings_decay_continuously():
    eng = make_engine()
    c = eng.spawn(0, CANNON, 9.0, 11.0)
    for _ in range(10):                      # deploy: no decay yet
        eng.tick()
    assert float(eng.hp[c]) == 824.0
    for _ in range(100):                     # 10s of decay
        eng.tick()
    expected = 824.0 - 100 * (824.0 * 0.1 / 30.0)
    assert abs(float(eng.hp[c]) - expected) < 1.0
    # expiry timing unchanged: dead within a tick of 30s lifetime
    for _ in range(195):
        eng.tick()
    assert eng.alive[c]
    for _ in range(10):
        eng.tick()
    assert not eng.alive[c]
