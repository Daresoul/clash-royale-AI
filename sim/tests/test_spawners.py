"""B6: spawner buildings (Goblin Hut, Tombstone passive spawning).

v1 semantics: a spawner emits a wave of `spawn_count` units every
`spawn_pause` seconds (whole wave at once — the game's 0.5s intra-wave
stagger is skipped), first wave one pause after deploy finishes. Stun
pauses the spawn clock. Slot allocation is ascending, like death spawns.

Machinery is exercised through a test-injected card until Goblin Hut and
Tombstone enter the pool (their dump fields are recorded in the backlog).

Reference engine only — batch parity comes from tests/test_agreement.py.
"""

from crsim import cards
from crsim.engine import Engine

SKELETONS = cards.CARD_BY_NAME["Skeletons"].cid


def make_hut(pause=3.5, count=2):
    return cards.Card(91, "TestHut", 3, cards.BUILDING, hp=400,
                      lifetime=30.0, body=0.6, spawn_cid=SKELETONS,
                      spawn_count=count, spawn_pause=pause)


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def tick(eng, n):
    for _ in range(n):
        eng.tick()


def spawned_skeletons(eng, side=0):
    return [i for i in range(eng.alive.size)
            if eng.alive[i] and eng.card[i] == SKELETONS
            and eng.side[i] == side]


def test_spawner_emits_waves_on_the_pause_clock():
    cards.CARDS[91] = make_hut()
    try:
        eng = make_engine()
        h = eng.spawn(0, 91, 9.0, 10.0)
        tick(eng, 10)                       # deploy (1s): clock not started
        assert spawned_skeletons(eng) == []
        tick(eng, 34)                       # 3.4s more: one tick early
        assert spawned_skeletons(eng) == []
        tick(eng, 1)                        # 3.5s after deploy: wave 1
        w1 = spawned_skeletons(eng)
        assert len(w1) == 2
        for i in w1:
            assert abs(float(eng.x[i]) - 9.0) < 1.0
            assert abs(float(eng.y[i]) - 10.0) < 1.0
        tick(eng, 36)                       # next pause elapses: wave 2
        # (36, not 35: the float32 clock carries ~1e-6 s of remainder per
        # wave, deferring each by one deterministic tick)
        assert len(spawned_skeletons(eng)) >= 3  # wave-1 skeletons marched
        assert eng.alive[h]
    finally:
        del cards.CARDS[91]


def test_stun_pauses_the_spawn_clock():
    cards.CARDS[91] = make_hut()
    try:
        import numpy as np
        eng = make_engine()
        eng.spawn(0, 91, 9.0, 10.0)
        tick(eng, 10)                       # deploy done
        h = [i for i in range(eng.alive.size)
             if eng.alive[i] and eng.card[i] == 91][0]
        eng.stun_t[h] = np.float32(1.0)     # frozen for 10 ticks
        tick(eng, 35)                       # would have spawned unfrozen
        assert spawned_skeletons(eng) == []
        tick(eng, 10)                       # clock resumes, pause completes
        assert len(spawned_skeletons(eng)) == 2
    finally:
        del cards.CARDS[91]


def test_spawner_dies_with_lifetime_and_stops():
    cards.CARDS[91] = make_hut(pause=10.0)
    try:
        eng = make_engine()
        h = eng.spawn(0, 91, 9.0, 10.0)
        tick(eng, 320)                      # deploy 1s + lifetime 30s + slack
        assert not eng.alive[h]
        n = len(spawned_skeletons(eng))
        tick(eng, 100)
        assert len(spawned_skeletons(eng)) <= n  # no posthumous waves
    finally:
        del cards.CARDS[91]
