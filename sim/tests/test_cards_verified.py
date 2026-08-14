"""Backlog A2 + A4: cards.py must match the spot-checked, current
(2026-08-15) tournament-standard values.

Source of each number: the game-data dumps (sim/data/, Dec 2023) diffed
against the Clash Royale wiki's current stat tables and per-card balance
history through Aug 2026 (see sim/data/SPOTCHECK.md for the full audit).

Deliberately NOT from data (deferred to B8, edge-based ranges): attack
ranges and body radii. The dumps store edge-based melee ranges (0.5-0.8
tiles) and uniform ~0.5 collision radii; under our center-based range
semantics those combinations make melee combat unreachable (Skeleton body
0.5 + Giant body 0.75 = 1.25 min separation > 0.5 range). Bodies and
ranges therefore keep their v1-pragmatic values and convert together in
B8, exactly like tower bodies.
"""

from crsim import cards

# name -> (hp, dmg, hitspeed, count) at tournament level 11, Aug 2026
VERIFIED_TROOPS = {
    "Knight":      (1766, 202, 1.2, 1),
    "Archers":     (304, 112, 0.9, 2),     # dmg +5% 4/8/2025
    "Goblins":     (202, 125, 1.1, 4),     # dmg +4% 4/8/2026; count is 4
    "Skeletons":   (81, 81, 1.1, 3),       # hitspeed 1.0->1.1 6/10/2025
    "Ice Spirit":  (215, 110, 2.5, 1),     # hp -6% 4/8/2026; hs = v1 proxy
    "Ice Golem":   (1315, 84, 2.5, 1),     # hp +10% 8/7/2025
    "Musketeer":   (721, 217, 1.0, 1),     # Q1-2025 normalization
    "Mini PEKKA":  (1433, 755, 1.6, 1),    # 3x buffs 2025, hp -3% 12/1/2026
    "Valkyrie":    (1907, 266, 1.5, 1),
    "Hog Rider":   (1697, 317, 1.6, 1),
    "Giant":       (3968, 253, 1.5, 1),    # hp -3% 2/2/2026
    "Minions":     (230, 107, 1.2, 3),     # 2025-26 rework (dmg, hs, range)
    "Baby Dragon": (1152, 168, 1.5, 1),    # dmg +4% 6/7/2026
    "Mega Minion": (837, 312, 1.5, 1),
}

# name -> (dmg, radius, crown_factor); June 2026 spell-crown-damage nerfs
VERIFIED_SPELLS = {
    "Fireball": (688, 2.5, 0.25),
    "Zap":      (192, 2.5, 0.25),
    "Arrows":   (366, 3.5, 0.20),   # 3 waves x 122, as one hit in v1
}

# per-card sight range and mass from the dumps (no balance changes touch
# these; the wiki does not list them)
VERIFIED_SIGHT_MASS = {
    "Knight": (5.5, 6), "Archers": (5.5, 3), "Goblins": (5.5, 2),
    "Skeletons": (5.5, 1), "Ice Spirit": (5.5, 1), "Ice Golem": (7.0, 6),
    "Musketeer": (6.0, 5), "Mini PEKKA": (5.5, 4), "Valkyrie": (5.5, 5),
    "Hog Rider": (9.5, 4), "Giant": (7.5, 18), "Minions": (5.5, 2),
    "Baby Dragon": (5.5, 5), "Mega Minion": (5.5, 6),
}


def test_troop_stats_are_current():
    for name, (hp, dmg, hs, count) in VERIFIED_TROOPS.items():
        c = cards.CARD_BY_NAME[name]
        assert c.hp == hp, f"{name} hp {c.hp} != {hp}"
        assert c.dmg == dmg, f"{name} dmg {c.dmg} != {dmg}"
        assert abs(c.hitspeed - hs) < 1e-9, f"{name} hitspeed"
        assert c.count == count, f"{name} count {c.count} != {count}"


def test_spell_stats_are_current():
    for name, (dmg, radius, crown) in VERIFIED_SPELLS.items():
        c = cards.CARD_BY_NAME[name]
        assert c.dmg == dmg, f"{name} dmg {c.dmg} != {dmg}"
        assert abs(c.radius - radius) < 1e-9, f"{name} radius"
        assert abs(c.crown_factor - crown) < 1e-9, f"{name} crown_factor"


def test_cannon_is_current():
    c = cards.CARD_BY_NAME["Cannon"]
    # dmg -5% 6/4/2026 on the long-standing 212 -> 201 (derived; wiki table
    # was stale at the check — flagged in SPOTCHECK.md for in-game re-check)
    assert c.hp == 824 and c.dmg == 201
    assert abs(c.hitspeed - 1.0) < 1e-9   # reverted 0.9 -> 1.0 on 4/3/2025
    assert c.lifetime == 30.0


def test_towers_are_tournament_level_11():
    # cards.py previously held the LEVEL 9 tower values (old tournament
    # standard); the target venues play at 11 (README §12.5)
    assert cards.TOWER_KING.hp == 4824
    assert cards.TOWER_KING.dmg == 109
    assert cards.TOWER_PRINCESS.hp == 3052
    assert cards.TOWER_PRINCESS.dmg == 109
    assert abs(cards.TOWER_PRINCESS.hitspeed - 0.8) < 1e-9


def test_sight_and_mass_from_data():
    for name, (sight, mass) in VERIFIED_SIGHT_MASS.items():
        c = cards.CARD_BY_NAME[name]
        assert abs(c.sight - sight) < 1e-9, f"{name} sight"
        assert c.mass == mass, f"{name} mass"


def test_splash_fields_stored_for_b1():
    # stored now, used when B1 (splash damage) lands
    assert cards.CARD_BY_NAME["Valkyrie"].splash == 2.0
    assert cards.CARD_BY_NAME["Baby Dragon"].splash == 1.5
    assert cards.CARD_BY_NAME["Knight"].splash == 0.0


def test_load_time_stored_for_b4():
    assert cards.CARD_BY_NAME["Knight"].load_time == 0.7
    assert cards.CARD_BY_NAME["Musketeer"].load_time == 0.2


def test_ranges_and_bodies_stay_v1_pragmatic_until_b8():
    # guard against a well-meaning "sync ranges from data" regression:
    # melee must stay reachable under center-based semantics
    for name in VERIFIED_TROOPS:
        c = cards.CARD_BY_NAME[name]
        if c.range < 2.0 and not c.flying:  # melee-ish ground troop
            worst = c.body + max(t.body for t in cards.CARDS.values()
                                 if t.ctype == cards.TROOP)
            assert c.range + 0.05 >= worst * 0.99 or c.range >= 1.0, name
