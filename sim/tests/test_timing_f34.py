"""F3 + F4 + F6 + F7: king activation delay, first-hit windup, Hog river
jump, stun pauses the attack cycle.

Constants from the verified audit (backlog section F):
  - king: 4.0s from activation trigger to first shot, 1.0s cycle after;
  - first hit = hit_speed - load_time (per-card `first_hit`, wiki values),
    applied when a unit ENTERS attack range; preload persists across
    retargets (no re-windup if already in range of the new target);
    towers/buildings included (princess 0.8s, cannon 1.0s, king 0.5s
    post-activation);
  - Hog Rider jumps the river (straight-line crossing, no bridge detour);
  - stun freezes the attack cycle (cd paused, resumes where it stopped).

Reference engine only — batch parity via tests/test_agreement.py and
tests/test_parity_injected.py.
"""

import numpy as np

from crsim import cards
from crsim.engine import Engine

KNIGHT = cards.CARD_BY_NAME["Knight"].cid
MUSKETEER = cards.CARD_BY_NAME["Musketeer"].cid
HOG = cards.CARD_BY_NAME["Hog Rider"].cid
SKELETONS = cards.CARD_BY_NAME["Skeletons"].cid
ZAP = cards.CARD_BY_NAME["Zap"]


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def tick(eng, n):
    for _ in range(n):
        eng.tick()


# ------------------------------------------------------------------ F4

def test_first_hit_windup_on_range_entry():
    """Knight deployed already in reach: first swing lands after ~0.5s
    (first_hit), not instantly."""
    eng = make_engine()
    a = eng.spawn(0, KNIGHT, 9.0, 12.0)
    b = eng.spawn(1, KNIGHT, 9.0, 13.0)
    eng.dep[a] = eng.dep[b] = 0.0
    tick(eng, 4)                     # 0.4s: still winding up
    assert eng.hp[a] == eng.max_hp[a] and eng.hp[b] == eng.max_hp[b]
    tick(eng, 3)                     # 0.5s mark passes (+1 float-epsilon tick)
    assert eng.hp[a] < eng.max_hp[a] and eng.hp[b] < eng.max_hp[b]


def test_musketeer_first_hit_is_slower():
    """Musketeer first_hit 0.7 vs Knight 0.5 — per-card values."""
    eng = make_engine()
    m = eng.spawn(0, MUSKETEER, 9.0, 12.0)
    s = eng.spawn(1, SKELETONS, 9.0, 14.0)   # in her range, out of its reach
    eng.dep[m] = eng.dep[s] = 0.0
    tick(eng, 6)
    assert eng.alive[s], "no shot before 0.7s"
    tick(eng, 3)
    assert not eng.alive[s], "first shot lands at ~0.7s"


def test_no_rewindup_on_retarget_in_range():
    """Preload persists: after killing target A, an in-range target B is
    hit on the normal cooldown, without a fresh windup."""
    eng = make_engine()
    m = eng.spawn(0, MUSKETEER, 9.0, 12.0)
    a = eng.spawn(1, SKELETONS, 9.0, 14.0)
    b = eng.spawn(1, SKELETONS, 9.5, 14.0)
    for i in (m, a, b):
        eng.dep[i] = 0.0
    tick(eng, 9)                     # first shot kills a (~0.7s)
    assert not eng.alive[a]
    # b must die within ~one hitspeed (1.0s) + retarget scan, NOT 0.7 extra
    tick(eng, 14)
    assert not eng.alive[b], "retarget must not re-impose the windup"


def test_princess_tower_first_shot_takes_a_cycle():
    """load_time 0 = no preload: tower's first shot at ~0.8s after a
    target enters range, not instant."""
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 14.5, 19.0)     # inside s1 right princess range
    eng.dep[k] = 0.0
    tick(eng, 6)                             # 0.6s: tower still aiming
    assert eng.hp[k] == eng.max_hp[k]
    tick(eng, 4)
    assert eng.hp[k] < eng.max_hp[k], "first tower shot at ~0.8s"


# ------------------------------------------------------------------ F3

def test_king_takes_4s_to_start_shooting():
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 9.0, 26.0)      # parked in s1 king range
    eng.dep[k] = 0.0
    eng.hp[4] = 0.0                          # BOTH princesses fall (they
    eng.hp[5] = 0.0                          # would shoot the parked knight)
    tick(eng, 1)                             # crown awarded, king activates
    assert eng.king_active[1]
    hp0 = float(eng.hp[k])
    tick(eng, 37)                            # < 4.0s since activation
    assert float(eng.hp[k]) == hp0, "king must not shoot during 4s draw"
    tick(eng, 10)
    assert float(eng.hp[k]) < hp0, "king opens fire after ~4s"


# ------------------------------------------------------------------ F6

def test_hog_jumps_river_no_bridge_detour():
    # spawned at x=11: its target (right princess, x=14.5) pulls slightly
    # right on a straight line, but a bridge detour would hit x=14.5
    # BEFORE the river — so x at crossing discriminates the two paths
    eng = make_engine()
    h = eng.spawn(0, HOG, 11.0, 14.0)
    eng.dep[h] = 0.0
    for _ in range(40):
        eng.tick()
        if float(eng.y[h]) > 16.0:
            break
    assert float(eng.y[h]) > 16.0, "hog crossed"
    assert float(eng.x[h]) < 13.0, \
        "straight-line crossing — a bridge detour would sit at x=14.5"


def test_knight_still_uses_bridges():
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 9.0, 14.0)
    eng.dep[k] = 0.0
    for _ in range(80):
        eng.tick()
        if float(eng.y[k]) > 16.0:
            break
    assert float(eng.y[k]) > 16.0
    assert min(abs(float(eng.x[k]) - 3.5), abs(float(eng.x[k]) - 14.5)) < 1.5


# ------------------------------------------------------------------ F7

def test_stun_pauses_attack_cycle():
    """A 0.5s stun delays the NEXT swing by the full 0.5s (cycle frozen),
    instead of letting the cooldown expire underneath the stun."""
    eng = make_engine()
    a = eng.spawn(0, KNIGHT, 9.0, 12.0)
    b = eng.spawn(1, KNIGHT, 9.0, 13.0)
    eng.dep[a] = eng.dep[b] = 0.0
    t1 = None
    for t in range(1, 15):                   # find b's first swing tick
        eng.tick()
        if eng.hp[a] < eng.max_hp[a]:
            t1 = t
            break
    assert t1 is not None
    hp_a = float(eng.hp[a])
    eng._cast_spell(0, ZAP, np.float32(9.0), np.float32(13.0))  # stun b
    # unpaused, b's next swing lands 12 ticks (1.2s) after the first;
    # a frozen cycle shifts it to ~17 ticks
    tick(eng, 14)
    assert float(eng.hp[a]) >= hp_a - 0.5, "cycle must be paused by stun"
    tick(eng, 5)
    assert float(eng.hp[a]) < hp_a - 0.5, "swing lands once the pause ends"
