"""Backlog A1: the carddata loader resolves every card the sim needs,
straight from the game-data dumps.

Expected values are the community-known tournament-standard (level 11)
numbers, which the dumps reproduce exactly once three rules are right:
  - level scaling FLOORS integer math (base * mult // 100), never rounds
    (verified against the dumps' own *_per_level tables);
  - ranged units keep damage on their projectile, not the character row;
  - Fireball/Arrows are projectile-spells (no spell.json row).
"""

import pytest

from tools.carddata import CardData


@pytest.fixture(scope="module")
def cd():
    return CardData()


# ---------------------------------------------------------------- aliases

DISPLAY_NAMES = [
    "Knight", "Archers", "Goblins", "Skeletons", "Minions", "Giant",
    "Musketeer", "Mini PEKKA", "Valkyrie", "Hog Rider", "Ice Spirit",
    "Ice Golem", "Mega Minion", "Spear Goblins", "Baby Dragon",
]


def test_every_sim_display_name_resolves(cd):
    for name in DISPLAY_NAMES:
        s = cd.stats(name)
        assert s is not None, name
        assert s["hp"] > 0, name
        assert s["kind"] == "troop", name


def test_unknown_name_returns_none(cd):
    assert cd.stats("Definitely Not A Card") is None


# ------------------------------------------------- level scaling (floor!)

def test_level_scaling_floors_not_rounds(cd):
    # Mega Minion @11: hp 395*2.12 = 837.4 -> 837; dmg 311.64 -> 311.
    # round() would give 312 — the dumps' damage_per_level table says 311.
    s = cd.stats("Mega Minion", 11)
    assert s["hp"] == 837
    assert s["dmg"] == 311


def test_level_1_is_base(cd):
    s = cd.stats("Knight", 1)
    assert s["hp"] == 690
    assert s["dmg"] == 79


# ------------------------------------------- projectile damage resolution

def test_ranged_damage_comes_from_projectile(cd):
    assert cd.stats("Musketeer")["dmg"] == 218      # MusketeerProjectile
    assert cd.stats("Archers")["dmg"] == 107        # ArcherArrow
    assert cd.stats("Spear Goblins")["dmg"] == 81   # SpearGoblinProjectile


def test_melee_damage_from_character_row(cd):
    assert cd.stats("Knight")["dmg"] == 202
    assert cd.stats("Skeletons")["dmg"] == 81
    assert cd.stats("Valkyrie")["dmg"] == 267


# ----------------------------------------------------------------- troops

def test_troop_l11_reference_values(cd):
    k = cd.stats("Knight")
    assert k["hp"] == 1766
    assert k["hitspeed"] == 1.2
    assert k["range"] == 1.2
    assert k["speed"] == 1.0
    assert k["sight"] == 5.5
    assert k["body"] == 0.5
    assert k["mass"] == 6
    assert k["load_time"] == 0.7
    assert not k["attacks_air"] and not k["flying"]

    g = cd.stats("Giant")
    assert g["hp"] == 4091
    assert g["dmg"] == 254
    assert g["target_only_buildings"]

    mm = cd.stats("Mega Minion")
    assert mm["flying"] and mm["attacks_air"]


def test_summon_count_when_data_has_it(cd):
    assert cd.stats("Archers")["count"] == 2
    assert cd.stats("Knight")["count"] == 1
    # Skeletons/Minions counts are NOT in the dumps (summon_number empty) —
    # loader must say 1, A2 overrides from the spot-check table.
    assert cd.stats("Skeletons")["count"] == 1


def test_splash_radius_exposed_for_b1(cd):
    assert cd.stats("Valkyrie")["splash"] == 2.0    # area_damage_radius 2000
    assert cd.stats("Knight")["splash"] == 0.0


# -------------------------------------------------------------- buildings

def test_building_cannon(cd):
    c = cd.stats("Cannon")
    assert c["kind"] == "building"
    assert c["hp"] == 824
    assert c["dmg"] == 212          # via TowerCannonball projectile
    assert c["hitspeed"] == 0.9
    assert c["range"] == 5.5
    assert c["lifetime"] == 30.0
    assert c["body"] == 0.6


def test_towers_resolve_at_base_level(cd):
    # Dump tower *_per_level tables use the generic Common curve, which is
    # NOT real tower scaling — only the level-1 bases are trustworthy.
    assert cd.stats("King Tower", 1)["hp"] == 2400
    assert cd.stats("Princess Tower", 1)["hp"] == 1400


# ----------------------------------------------------------------- spells

def test_spell_fireball_is_a_projectile_spell(cd):
    f = cd.stats("Fireball")
    assert f["kind"] == "spell"
    assert f["dmg"] == 689
    assert f["radius"] == 2.5
    assert f["crown_factor"] == 0.30    # crown_tower_damage_percent -70
    assert f["pushback"] == 1.0


def test_spell_arrows_is_a_projectile_spell(cd):
    a = cd.stats("Arrows")
    assert a["kind"] == "spell"
    assert a["dmg"] == 122              # per wave; waves not in the dumps
    assert a["crown_factor"] == 0.30


def test_spell_zap_from_spell_json(cd):
    z = cd.stats("Zap")
    assert z["kind"] == "spell"
    assert z["dmg"] == 192
    assert z["radius"] == 2.5
    assert z["crown_factor"] == 0.30    # the Zap -70% find: NOT global 0.35
    assert z["buff"] == "ZapFreeze"
    assert z["buff_time"] == 0.5


# ------------------------------------------------------------------- meta

def test_meta_elixir_and_arena(cd):
    assert cd.stats("Skeletons")["elixir"] == 1
    assert cd.stats("Mini PEKKA")["elixir"] == 4    # cards.json Mini P.E.K.K.A
    assert cd.stats("Fireball")["arena"] == 0
