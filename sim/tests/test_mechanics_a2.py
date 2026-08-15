"""Backlog A2 engine mechanics: per-card sight range, real mass in
collision, per-spell crown-tower factors.

Reference-engine tests only — batch.py parity is enforced by
tests/test_agreement.py, which must stay green alongside these.
"""

import numpy as np

from crsim import cards
from crsim.engine import Engine

KNIGHT = cards.CARD_BY_NAME["Knight"].cid
MUSKETEER = cards.CARD_BY_NAME["Musketeer"].cid


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def test_per_card_sight_range():
    """Musketeer (sight 6.0) aggros a troop at 5.8 tiles; Knight (sight 5.5)
    at the same distance marches for a building instead."""
    for cid, expects_troop in ((MUSKETEER, True), (KNIGHT, False)):
        eng = make_engine()
        a = eng.spawn(0, cid, 9.0, 8.0)
        b = eng.spawn(1, KNIGHT, 9.0, 13.8)   # 5.8 tiles away, same lane
        # both units deploy for 1.0s (no movement), first retarget happens
        # from the standstill positions on the tick after deploy expires
        for _ in range(11):
            eng.tick()
        if expects_troop:
            assert eng.tgt[a] == b, "sight 6.0 must acquire the 5.8-tile troop"
        else:
            assert eng.tgt[a] != b, "sight 5.5 must NOT see a 5.8-tile troop"
            assert eng.bldg[eng.tgt[a]], "out of sight -> nearest building"


def test_collision_uses_real_mass_not_hp():
    """Knight (mass 6, hp 1766) vs Musketeer (mass 5, hp 721): displacement
    ratio must follow mass shares (6/5 = 1.2), not HP shares (~2.45)."""
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 9.0, 12.0)
    m = eng.spawn(0, MUSKETEER, 9.3, 12.0)
    kx0, mx0 = float(eng.x[k]), float(eng.x[m])
    eng.tick()  # one collision resolution from the overlapping start
    k_moved = abs(float(eng.x[k]) - kx0)
    m_moved = abs(float(eng.x[m]) - mx0)
    assert k_moved > 0 and m_moved > 0
    ratio = m_moved / k_moved
    assert 1.0 < ratio < 1.5, (
        f"expected ~1.2 (mass 6:5), got {ratio:.2f} — HP proxy would be ~2.45")


def test_per_spell_crown_tower_factors():
    """Zap hits towers at 25% and Arrows at 20% — per-spell factors, not a
    global 0.35 (Aug 2024 / June 2026 balance changes)."""
    zap = cards.CARD_BY_NAME["Zap"]
    arrows = cards.CARD_BY_NAME["Arrows"]

    eng = make_engine()
    eng._apply_spell(0, zap, np.float32(14.5), np.float32(25.5))
    expected = np.float32(3052) - np.float32(192) * np.float32(0.25)
    assert abs(float(eng.hp[5]) - float(expected)) < 0.5

    eng2 = make_engine()
    eng2._apply_spell(0, arrows, np.float32(14.5), np.float32(25.5))
    expected2 = np.float32(3052) - np.float32(366) * np.float32(0.20)
    assert abs(float(eng2.hp[5]) - float(expected2)) < 0.5


def test_spells_hit_troops_at_full_damage():
    zap = cards.CARD_BY_NAME["Zap"]
    eng = make_engine()
    k = eng.spawn(1, KNIGHT, 9.0, 20.0)
    eng._apply_spell(0, zap, np.float32(9.0), np.float32(20.0))
    assert abs(float(eng.hp[k]) - (1766 - 192)) < 0.5
