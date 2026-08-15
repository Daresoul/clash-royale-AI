"""B5: death effects — nova damage, slow debuff, death spawns.

Conventions (both engines, documented in engine.py):
  - the dead set is SNAPSHOTTED at pass start (Jacobi): units killed by a
    death nova die on the NEXT tick's pass, never chained within one tick;
  - dying entities' slots stay occupied until the whole pass ends, so
    death spawns never reuse a slot that is freed this same tick;
  - slow = movement at 70% (SLOW_FACTOR), timers clamp at 0 like stun.

Ice Golem carries the only in-pool death effect (nova 84, radius 2.0,
slow 1.5s). The death-SPAWN machinery is exercised via a test-injected
card — Tombstone/Goblin Cage/Battle Ram use it when they enter the pool.

Reference engine only — batch parity comes from tests/test_agreement.py.
"""

import numpy as np
import pytest

from crsim import cards
from crsim.engine import Engine, SLOW_FACTOR

KNIGHT = cards.CARD_BY_NAME["Knight"].cid
ICE_GOLEM = cards.CARD_BY_NAME["Ice Golem"].cid
SKELETONS = cards.CARD_BY_NAME["Skeletons"].cid
MINIONS = cards.CARD_BY_NAME["Minions"].cid


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def tick(eng, n):
    for _ in range(n):
        eng.tick()


def test_ice_golem_death_nova_damages_ground_and_air():
    # mid-field, > 8 tiles from every tower (their shots would pollute
    # the exact assertions)
    eng = make_engine()
    g = eng.spawn(1, ICE_GOLEM, 9.0, 18.0)
    s = eng.spawn(0, SKELETONS, 9.5, 18.5)   # inside radius 2.0
    m = eng.spawn(0, MINIONS, 8.5, 18.5)     # air, inside radius
    eng.hp[g] = 0.0                          # kill it
    tick(eng, 1)
    assert not eng.alive[g]
    assert float(eng.hp[s]) <= 81 - 84 + 0.5     # nova landed on ground
    assert abs(float(eng.hp[m]) - (230 - 84)) < 0.5  # and on air


def test_nova_kills_land_on_the_next_tick():
    """Jacobi: a skeleton nova'd to <= 0 hp is still alive this pass and
    dies on the next one — chained same-tick deaths would diverge from
    the batched engine's snapshot semantics."""
    eng = make_engine()
    g = eng.spawn(1, ICE_GOLEM, 9.0, 18.0)
    s = eng.spawn(0, SKELETONS, 9.5, 18.5)
    eng.hp[g] = 0.0
    tick(eng, 1)
    assert eng.alive[s] and float(eng.hp[s]) <= 0.0
    tick(eng, 1)
    assert not eng.alive[s]


def test_death_slow_reduces_movement():
    eng = make_engine()
    g = eng.spawn(1, ICE_GOLEM, 9.0, 20.0)
    k = eng.spawn(0, KNIGHT, 9.0, 19.0)      # in nova radius, will march
    eng.dep[k] = 0.0
    eng.hp[g] = 0.0
    tick(eng, 1)                             # nova + 1.5s slow applied
    assert float(eng.slow_t[k]) > 0.0
    y0 = float(eng.y[k])
    tick(eng, 5)                             # slowed march (0.5s)
    slowed_dist = float(eng.y[k]) - y0
    # unslowed knight covers 0.1/tick; slowed covers 0.07/tick
    assert 0.0 < slowed_dist < 0.5 * 5 * 0.1 * (SLOW_FACTOR + 0.31)
    tick(eng, 12)                            # slow expired
    y1 = float(eng.y[k])
    eng2 = make_engine()
    k2 = eng2.spawn(0, KNIGHT, 9.0, 19.0)
    eng2.dep[k2] = 0.0
    tick(eng2, 18)
    assert float(eng2.y[k2]) > y1, "slowed knight must lag an unslowed one"


def test_death_spawn_machinery():
    """Inject a Tombstone-like test card: on death it spawns 4 skeletons
    around the corpse, same side, in ascending free slots."""
    test_card = cards.Card(90, "TestTomb", 3, cards.BUILDING, hp=1,
                           lifetime=30.0, body=0.6,
                           death_spawn_cid=SKELETONS, death_spawn_count=4)
    cards.CARDS[90] = test_card
    try:
        eng = make_engine()
        t = eng.spawn(0, 90, 9.0, 10.0)
        eng.hp[t] = 0.0
        tick(eng, 1)
        assert not eng.alive[t]
        spawned = [i for i in range(eng.alive.size)
                   if eng.alive[i] and eng.card[i] == SKELETONS
                   and eng.side[i] == 0]
        assert len(spawned) == 4
        for i in spawned:
            assert abs(float(eng.x[i]) - 9.0) < 1.0
            assert abs(float(eng.y[i]) - 10.0) < 1.0
    finally:
        del cards.CARDS[90]


def test_slow_and_stun_stack_correctly():
    """Stun dominates while active; slow continues after stun expires."""
    eng = make_engine()
    k = eng.spawn(1, KNIGHT, 9.0, 20.0)
    eng.dep[k] = 0.0
    eng.slow_t[k] = np.float32(1.0)
    eng.stun_t[k] = np.float32(0.3)
    y0 = float(eng.y[k])
    tick(eng, 2)
    assert float(eng.y[k]) == y0, "stunned: no movement at all"
    tick(eng, 3)
    assert float(eng.y[k]) != y0, "stun over: slowed movement resumes"
