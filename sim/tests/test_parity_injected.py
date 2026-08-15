"""Lockstep engine-vs-batch parity for mechanics the agreement deck
cannot exercise (no pool card has spawn_cid / death_spawn_cid yet).

The adversarial review (2026-08-15) proved this gap is real: a spawner
wave landing beside an existing ground troop diverged the engines on
the spawn tick, because batch._collision used the pre-_spawners alive
snapshot while engine._collision reads live state. All 134 tests were
green with that bug present — hence these injected-card lockstep tests.

Also pins two load-bearing unstated assumptions:
  - np.add.at applies repeated indices in index order (float32 damage
    accumulation order relies on it);
  - every card has deploy_time > 0 (same-tick spawns are invisible to
    the non-collision passes ONLY because fresh units are deploying).
"""

import numpy as np
import pytest

from crsim import batch, cards
from crsim.batch import BatchEngine
from crsim.engine import Engine

SK = cards.CARD_BY_NAME["Skeletons"].cid
KN = cards.CARD_BY_NAME["Knight"].cid

CHECKS = (
    ("alive", lambda e: e.alive, lambda b: b.alive[0]),
    ("x", lambda e: e.x, lambda b: b.e[batch.X, 0]),
    ("y", lambda e: e.y, lambda b: b.e[batch.Y, 0]),
    ("hp", lambda e: e.hp, lambda b: b.e[batch.HP, 0]),
    ("cd", lambda e: e.cd, lambda b: b.e[batch.CD, 0]),
    ("tgt", lambda e: e.tgt, lambda b: b.tgt[0]),
    ("stun", lambda e: e.stun_t, lambda b: b.e[batch.STUN, 0]),
    ("slow", lambda e: e.slow_t, lambda b: b.e[batch.SLOWT, 0]),
    ("spawn_t", lambda e: e.spawn_t, lambda b: b.e[batch.SPWT, 0]),
)


def lockstep(eng, ben, ticks):
    for t in range(1, ticks + 1):
        eng.tick()
        ben.tick()
        for name, ge, gb in CHECKS:
            assert np.array_equal(ge(eng), gb(ben)), \
                f"tick {t}: engines diverged on {name}"


def make_pair():
    deck = cards.DECK_HOG_CYCLE
    return (Engine(deck, deck, seed=0, shuffle=False),
            BatchEngine(1, deck, deck, seed=0, shuffle=False))


def test_spawner_wave_parity():
    """The exact scenario that diverged pre-fix: wave lands next to an
    approaching enemy, bodies overlap on the spawn tick."""
    cards.CARDS[91] = cards.Card(91, "TestHut", 3, cards.BUILDING, hp=4000,
                                 lifetime=30.0, body=0.6, spawn_cid=SK,
                                 spawn_count=2, spawn_pause=2.0)
    try:
        eng, ben = make_pair()
        assert eng.spawn(0, 91, 9.0, 10.0) == ben.spawn_single(0, 0, 91, 9.0, 10.0)
        assert eng.spawn(1, KN, 12.0, 10.0) == ben.spawn_single(0, 1, KN, 12.0, 10.0)
        lockstep(eng, ben, 250)
    finally:
        del cards.CARDS[91]


def test_death_spawn_parity():
    """Tombstone-like: dies under attack, death spawn erupts into the
    attacker's body, plus a nova/slow source in the mix."""
    cards.CARDS[92] = cards.Card(92, "TestTomb", 3, cards.BUILDING, hp=300,
                                 lifetime=30.0, body=0.6, death_spawn_cid=SK,
                                 death_spawn_count=4, death_dmg=50,
                                 death_radius=2.0, death_slow=1.5)
    try:
        eng, ben = make_pair()
        assert eng.spawn(0, 92, 9.0, 12.0) == ben.spawn_single(0, 0, 92, 9.0, 12.0)
        assert eng.spawn(1, KN, 10.0, 13.0) == ben.spawn_single(0, 1, KN, 10.0, 13.0)
        lockstep(eng, ben, 250)
    finally:
        del cards.CARDS[92]


def test_add_at_applies_repeated_indices_in_order():
    """Canary: batch damage accumulation is bit-exact with the engine's
    sequential loop only if ufunc.at applies duplicate indices in index
    order. If a NumPy upgrade breaks this, fail loudly here."""
    a = np.zeros(1, dtype=np.float32)
    vals = np.array([1e8, 1.0, -1e8], dtype=np.float32)
    np.add.at(a, np.zeros(3, dtype=np.int64), vals)
    seq = np.float32(0.0)
    for v in vals:
        seq = seq + v
    assert a[0] == seq


def test_every_card_deploys_nonzero():
    """Same-tick spawns are excluded from retarget/movement/attacks in
    BOTH engines only because fresh units are deploying — a 0-deploy
    card would re-open the divergence class fixed in batch.tick()."""
    for c in cards.CARDS.values():
        assert c.deploy_time > 0.0, c.name
