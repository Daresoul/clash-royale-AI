"""F5: Fireball/Arrows fly from the OWN KING TOWER at proj_speed tiles/s
and land at the aim point; Zap stays instant. Pre-moving out of the
circle dodges a spell mid-flight — the missing micro the audit flagged.
"""

import numpy as np

from crsim import cards
from crsim.engine import Engine

KNIGHT = cards.CARD_BY_NAME["Knight"].cid
FIREBALL = cards.CARD_BY_NAME["Fireball"]
ARROWS = cards.CARD_BY_NAME["Arrows"]
ZAP = cards.CARD_BY_NAME["Zap"]


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def tick(eng, n):
    for _ in range(n):
        eng.tick()


def test_fireball_takes_seconds_to_cross():
    eng = make_engine()
    eng._cast_spell(0, FIREBALL, np.float32(14.5), np.float32(25.5))
    # king (9,2.5) -> (14.5,25.5) is ~23.65 tiles at 10 t/s = ~2.4s
    tick(eng, 22)
    assert eng.hp[5] == eng.max_hp[5], "still in flight at 2.2s"
    tick(eng, 3)
    assert eng.hp[5] < eng.max_hp[5], "lands at ~2.4s"


def test_arrows_fly_faster_than_fireball():
    eng = make_engine()
    eng._cast_spell(0, ARROWS, np.float32(14.5), np.float32(25.5))
    tick(eng, 15)                            # 23.65 t at 18.33 t/s = ~1.3s
    assert eng.hp[5] < eng.max_hp[5]


def test_zap_is_instant():
    eng = make_engine()
    eng._cast_spell(0, ZAP, np.float32(14.5), np.float32(25.5))
    assert eng.hp[5] < eng.max_hp[5], "no travel for Zap"


def test_spell_lands_at_aim_point_dodgeable():
    """The area resolves where it was AIMED: a unit that moved away in
    flight takes nothing; one that stayed eats it."""
    eng = make_engine()
    k = eng.spawn(1, KNIGHT, 9.0, 20.0)
    eng._cast_spell(0, FIREBALL, np.float32(9.0), np.float32(20.0))
    eng.x[k], eng.y[k] = np.float32(3.0), np.float32(20.0)  # sidestep
    tick(eng, 25)                            # ~2.1s flight to (9,20)
    assert eng.hp[k] == eng.max_hp[k], "dodged: aim point is fixed"
