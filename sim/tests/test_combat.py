"""Combat mechanics: targeting, movement, attacks, towers, spells.

Duels are staged around (9, 12): outside every tower's range (princess 7.5
from (3.5, 6.5)/(14.5, 6.5) reaches ~7.78 short of it, king 7.0 from (9, 2.5)).
spawn() bypasses hand/elixir/zone checks deliberately.
"""

import numpy as np

from crsim import cards
from crsim.engine import Engine

KNIGHT = cards.CARD_BY_NAME["Knight"].cid
SKELETONS = cards.CARD_BY_NAME["Skeletons"].cid
MUSKETEER = cards.CARD_BY_NAME["Musketeer"].cid
MINIONS = cards.CARD_BY_NAME["Minions"].cid
BABY_DRAGON = cards.CARD_BY_NAME["Baby Dragon"].cid
HOG = cards.CARD_BY_NAME["Hog Rider"].cid
CANNON = cards.CARD_BY_NAME["Cannon"].cid
FIREBALL = cards.CARD_BY_NAME["Fireball"].cid


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0, shuffle=False)


def run_ticks(eng, n):
    for _ in range(n):
        if eng.done:
            break
        eng.tick()


def test_unit_does_not_act_during_deploy_time():
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 9.0, 12.0)
    eng.spawn(1, SKELETONS, 9.0, 14.0)
    x0, y0 = eng.x[k], eng.y[k]
    run_ticks(eng, 9)  # deploy_time is 1.0 s
    assert eng.x[k] == x0 and eng.y[k] == y0
    run_ticks(eng, 10)
    assert eng.y[k] > y0  # walks toward the skeletons once deployed


def test_melee_duel_knight_kills_skeletons():
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 9.0, 12.0)
    s = eng.spawn(1, SKELETONS, 9.0, 13.5)
    run_ticks(eng, 120)
    assert eng.alive[k]
    assert not eng.alive[s]
    assert eng.hp[k] < eng.max_hp[k]  # skeletons got hits in first


def test_ranged_unit_attacks_from_range():
    eng = make_engine()
    m = eng.spawn(0, MUSKETEER, 9.0, 9.0)
    k = eng.spawn(1, KNIGHT, 9.0, 13.0)  # 4 tiles away, musketeer range 6
    run_ticks(eng, 22)  # deploy 1s + F4 windup 0.7s + swing
    assert eng.hp[k] < eng.max_hp[k]
    assert abs(eng.x[m] - 9.0) < 1e-5 and abs(eng.y[m] - 9.0) < 1e-5  # never moved


def test_ground_melee_cannot_hit_air():
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 9.0, 12.0)
    # spawn() places single entities; deploy the card's 3 minions by hand
    ms = [eng.spawn(1, MINIONS, 9.0 + ox, 12.5 + oy)
          for ox, oy in ((0.0, 0.0), (0.7, 0.0), (-0.7, 0.0))]
    for _ in range(200):  # stop at the kill; the minions march on afterwards
        eng.tick()
        if not eng.alive[k]:
            break
    assert not eng.alive[k]
    for m in ms:
        assert eng.alive[m]
        assert eng.hp[m] == eng.max_hp[m]


def test_building_only_troop_ignores_units():
    eng = make_engine()
    h = eng.spawn(0, HOG, 9.0, 12.0)
    eng.spawn(1, MUSKETEER, 9.0, 13.0)
    run_ticks(eng, 12)  # deploy (1.0 s) gates retargeting; first retarget after
    assert eng.tgt[h] in (3, 4, 5)  # an enemy tower, not the musketeer


def test_ground_unit_crosses_river_via_nearest_bridge():
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 5.0, 14.0)  # only enemies are towers -> marches
    for _ in range(200):
        eng.tick()
        if eng.y[k] > 17.0:
            break
    assert eng.y[k] > 17.0, "never crossed the river"
    assert abs(eng.x[k] - 3.5) < 1.0  # crossed at the left bridge


def test_ground_unit_crosses_river_southbound():
    # the mirror of the northbound test — this direction was never covered,
    # and units used to freeze at exactly y=16.0 (the y<16 boundary bug that
    # silently disabled ALL side-1 ground offense)
    eng = make_engine()
    k = eng.spawn(1, KNIGHT, 5.0, 18.0)  # only enemies are towers -> marches
    for _ in range(200):
        eng.tick()
        if eng.y[k] < 15.0:
            break
    assert eng.y[k] < 15.0, f"stuck at y={float(eng.y[k])}"
    assert abs(eng.x[k] - 3.5) < 1.0  # crossed at the left bridge


def test_flying_unit_crosses_river_anywhere():
    eng = make_engine()
    d = eng.spawn(0, BABY_DRAGON, 9.0, 14.0)
    for _ in range(200):
        eng.tick()
        if eng.y[d] > 16.0:
            break
    assert eng.y[d] > 16.0
    assert eng.x[d] > 6.0  # straight line, no bridge detour


def test_princess_tower_defends_and_takes_damage():
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 14.5, 21.0)  # 4.5 tiles from s1 right princess
    run_ticks(eng, 100)
    assert eng.hp[5] < eng.max_hp[5]  # knight reached and hit the tower
    assert not eng.alive[k] or eng.hp[k] < eng.max_hp[k]  # tower shot back


def test_cannon_expires_after_lifetime():
    eng = make_engine()
    c = eng.spawn(0, CANNON, 9.0, 11.0)
    run_ticks(eng, 290)  # 29 s < deploy 1s + lifetime 30s
    assert eng.alive[c]
    run_ticks(eng, 40)
    assert not eng.alive[c]


def test_spell_damage_to_towers_is_reduced():
    eng = make_engine()
    eng.elixir[0] = 10.0
    # cycle fireball (queue position 3) into the hand: three plays on slot 0
    for _ in range(3):
        eng.deal_t[:] = 0.0  # F2: skip the deal wait, spell factor under test
        assert eng.play(0, 0, 4.5, 8.0)
        eng.elixir[0] = 10.0
    assert eng.hand[0][0] == FIREBALL
    eng.deal_t[:] = 0.0
    assert eng.play(0, 0, 14.5, 25.5)  # onto s1 right princess tower
    run_ticks(eng, 26)  # F5: ~2.4s flight from the king tower
    expected = np.float32(3052) - np.float32(688) * np.float32(0.25)
    assert abs(eng.hp[5] - expected) < 0.5


def test_princess_death_awards_crown_and_opens_lane():
    eng = make_engine()
    eng.hp[4] = 0.0  # s1 left princess
    eng.tick()
    assert eng.crowns == [1, 0]
    troop = cards.CARDS[KNIGHT]
    assert eng.placement_ok(0, troop, 2.0, 20.0)       # opened left quarter
    assert not eng.placement_ok(0, troop, 2.0, 27.0)   # not beyond tower line
    assert not eng.placement_ok(0, troop, 16.0, 20.0)  # right lane still shut


def test_king_activates_when_damaged():
    eng = make_engine()
    assert not eng.king_active[1]
    eng.hp[3] = eng.hp[3] - np.float32(100)
    eng.tick()
    assert eng.king_active[1]


def test_king_kills_win_immediately():
    eng = make_engine()
    eng.hp[3] = 0.0
    eng.tick()
    assert eng.done
    assert eng.winner == 0
    assert eng.crowns[0] == 3
