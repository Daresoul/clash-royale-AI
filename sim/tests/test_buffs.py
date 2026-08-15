"""B2 buff core: stun/freeze timers + Ice Spirit kamikaze.

v1 semantics: stun = full stop (no movement, no attacks) for the timer's
duration; cooldowns keep ticking; locks persist. Zap applies 0.5s to every
enemy in its radius (air included). Ice Spirit is now real: range 2.5
(jump proxy), hits air, 1.5-radius splash, freezes 1.1s, dies on attack.
Slow effects (Ice Golem death) land with B5.

Reference engine only — batch parity comes from tests/test_agreement.py.
"""

import numpy as np

from crsim import cards
from crsim.engine import Engine

KNIGHT = cards.CARD_BY_NAME["Knight"].cid
ICE_SPIRIT = cards.CARD_BY_NAME["Ice Spirit"].cid
SKELETONS = cards.CARD_BY_NAME["Skeletons"].cid
MINIONS = cards.CARD_BY_NAME["Minions"].cid
ZAP = cards.CARD_BY_NAME["Zap"]


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def tick(eng, n):
    for _ in range(n):
        eng.tick()


def test_zap_freezes_movement_for_half_a_second():
    eng = make_engine()
    k = eng.spawn(1, KNIGHT, 9.0, 20.0)      # marches toward s0 buildings
    tick(eng, 15)                            # deploy + start walking
    y_before = float(eng.y[k])
    assert y_before < 20.0                   # it was moving
    eng._cast_spell(0, ZAP, np.float32(eng.x[k]), np.float32(eng.y[k]))
    tick(eng, 4)                             # 0.5s stun = frozen ticks 1-4
    assert float(eng.y[k]) == y_before, "stunned unit must not move"
    tick(eng, 6)
    assert float(eng.y[k]) < y_before, "stun expired: movement resumes"


def test_zap_delays_attacks():
    eng = make_engine()
    a = eng.spawn(0, KNIGHT, 9.0, 12.0)
    b = eng.spawn(1, KNIGHT, 9.0, 13.0)      # in reach of each other
    eng.dep[a] = eng.dep[b] = 0.0
    eng._cast_spell(0, ZAP, np.float32(9.0), np.float32(13.0))  # stuns b only
    tick(eng, 4)
    assert eng.hp[a] == eng.max_hp[a], "stunned knight must not swing"
    assert eng.hp[b] < eng.max_hp[b]         # zap damage + a's swings
    tick(eng, 8)
    assert eng.hp[a] < eng.max_hp[a], "after stun, b swings back"


def test_ice_spirit_kamikaze_dies_and_freezes():
    eng = make_engine()
    s = eng.spawn(0, ICE_SPIRIT, 9.0, 12.0)
    k = eng.spawn(1, KNIGHT, 9.0, 14.0)      # 2.0 tiles: inside jump range
    eng.dep[s] = eng.dep[k] = 0.0
    tick(eng, 1)                             # spirit attacks immediately
    assert not eng.alive[s], "kamikaze: the spirit dies on its attack"
    assert abs(float(eng.hp[k]) - (1766 - 110)) < 0.5
    y0 = float(eng.y[k])
    tick(eng, 9)                             # 1.1s freeze holds ~10 ticks
    assert float(eng.y[k]) == y0, "frozen knight must not move"
    tick(eng, 5)
    assert float(eng.y[k]) != y0, "freeze expired: knight moves again"


def test_ice_spirit_hits_air():
    eng = make_engine()
    s = eng.spawn(0, ICE_SPIRIT, 9.0, 12.0)
    m = eng.spawn(1, MINIONS, 9.0, 13.5)
    eng.dep[s] = eng.dep[m] = 0.0
    tick(eng, 1)
    assert eng.hp[m] < eng.max_hp[m], "Ice Spirit targets air now"
    assert not eng.alive[s]


def test_ice_spirit_splash_covers_a_pack():
    eng = make_engine()
    s = eng.spawn(0, ICE_SPIRIT, 9.0, 12.5)
    pack = [eng.spawn(1, SKELETONS, 9.0 + ox, 14.0) for ox in (0.0, 0.7, -0.7)]
    eng.dep[s] = 0.0
    for i in pack:
        eng.dep[i] = 0.0
    tick(eng, 1)
    assert all(not eng.alive[i] for i in pack), \
        "110 splash kills all three 81-hp skeletons in the 1.5 radius"


def test_cooldown_still_ticks_while_stunned():
    """v1 rule: stun blocks the swing, it does not reset the cycle."""
    eng = make_engine()
    a = eng.spawn(0, KNIGHT, 9.0, 12.0)
    b = eng.spawn(1, KNIGHT, 9.0, 13.0)
    eng.dep[a] = eng.dep[b] = 0.0
    tick(eng, 1)                             # both swing once, cd = 1.2
    hp_a1 = float(eng.hp[a])
    eng._cast_spell(0, ZAP, np.float32(9.0), np.float32(13.0))
    tick(eng, 12)                            # b's cd expires during stun
    assert float(eng.hp[a]) < hp_a1, \
        "once stun ends, b swings on its (already expired) cooldown"
