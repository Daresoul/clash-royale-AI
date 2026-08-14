"""Loader for the RoyaleAPI cr-api-data game-data dumps in sim/data/.

Converts game-internal units to sim units and applies per-level rarity
multipliers, so any card's stats can be produced at any level (tournament
standard = 11).

Unit conventions in the dumps:
  hitpoints/damage      base at the rarity's start level; scale by
                        power_level_multiplier (Common start 1, Rare 3,
                        Epic 6, Legendary 9, Champion 11)
  hit_speed, load_time, deploy_time, life_time, buff_time   milliseconds
  range, sight_range, collision_radius, radius, pushback    milli-tiles
  speed                                                     tiles per minute

Resolution rules (backlog A1):
  - display names ("Archers", "Mini PEKKA") map to internal rows via ALIASES;
  - level scaling FLOORS integer math (base * mult // 100) — verified against
    the dumps' own *_per_level tables, which are used directly when present;
  - ranged units carry damage on their projectile row, not the character row;
  - buildings come from cards_stats_building (damage via projectile too);
  - Fireball/Arrows have no spell.json row — they live in the projectile dump
    (FireballSpell/ArrowsSpell); Zap & co. come from spell.json;
  - every spell exposes crown_factor from its own crown_tower_damage_percent
    (-70 -> 0.30). There is no global spell tower factor in the real game.

Known dump limits (handled downstream, not here):
  - summon counts are mostly absent (Skeletons/Minions read count=1) — A2
    keeps a hand spot-check table;
  - tower *_per_level tables follow the generic Common curve, which is NOT
    real tower scaling — only level-1 tower bases are trustworthy;
  - Arrows' 3-wave split is not in the data (dmg here is per wave).
Data vintage: Dec 2023 — post-2023 balance changes need spot-checks (A4).
"""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# sim/display name -> internal row name (characters or buildings dump)
ALIASES = {
    "Archers": "Archer",
    "Goblins": "Goblin",
    "Skeletons": "Skeleton",
    "Minions": "Minion",
    "Spear Goblins": "SpearGoblin",
    "Mini PEKKA": "MiniPekka",
    "Mini P.E.K.K.A": "MiniPekka",
    "P.E.K.K.A": "Pekka",
    "Hog Rider": "HogRider",
    "Ice Spirit": "IceSpirits",
    "Ice Golem": "IceGolemite",
    "Mega Minion": "MegaMinion",
    "Baby Dragon": "BabyDragon",
    "Barbarians": "Barbarian",
    "Battle Ram": "BattleRam",
    "King Tower": "KingTower",
    "Princess Tower": "PrincessTower",
    "Goblin Hut": "GoblinHut",
    "Goblin Cage": "GoblinCage",
}

# projectile-spells: no spell.json row, stats live on a projectile row
SPELL_PROJECTILES = {
    "Fireball": "FireballSpell",
    "Arrows": "ArrowsSpell",
    "Rocket": "RocketSpell",
}

# sim name -> cards.json display name, where they differ (elixir/arena meta)
META_ALIASES = {
    "Mini PEKKA": "Mini P.E.K.K.A",
}


def _load(name):
    return json.load(open(DATA / name))


def _index(rows):
    return {r["name"]: r for r in rows if "name" in r}


class CardData:
    def __init__(self):
        self.cards = _index(_load("cards.json"))          # meta: arena, rarity, elixir
        self.chars = _index(_load("cards_stats_characters.json"))
        self.buildings = _index(_load("cards_stats_building.json"))
        self.spells = _index(_load("cards_stats_spell.json"))
        self.projectiles = _index(_load("cards_stats_projectile.json"))
        self.mult = {r["name"]: r["power_level_multiplier"]
                     for r in _load("rarities.json")}

    # ------------------------------------------------------------- scaling

    _START = {"Common": 1, "Rare": 3, "Epic": 6, "Legendary": 9,
              "Champion": 11}

    def level_factor_steps(self, rarity, level):
        """Levels above the rarity's start level (base stats sit there)."""
        return level - self._START.get(rarity, 1)

    def scaled(self, row, field, rarity, level):
        """`field` of `row` at `level`: the dump's own {field}_per_level
        table when present, else floored integer multiplier math (the two
        agree everywhere both exist — the game floors)."""
        steps = self.level_factor_steps(rarity, level)
        table = row.get(f"{field}_per_level")
        if table and 0 <= steps < len(table):
            return table[steps]
        base = row.get(field, 0) or 0
        if steps <= 0:
            return base
        return base * self.mult[rarity][steps - 1] // 100

    # ---------------------------------------------------------- resolution

    def _meta(self, name):
        return self.cards.get(META_ALIASES.get(name, name))

    def _damage(self, row, rarity, level):
        """Character/building damage; ranged rows keep it on a projectile."""
        dmg = self.scaled(row, "damage", rarity, level)
        proj_name = row.get("projectile")
        if not dmg and proj_name and proj_name in self.projectiles:
            proj = self.projectiles[proj_name]
            dmg = self.scaled(proj, "damage", proj.get("rarity") or rarity,
                              level)
        return dmg

    def stats(self, name, level=11):
        """Sim-unit stats for any card (troop, building, or spell) at
        `level`, or None if the name resolves nowhere."""
        internal = ALIASES.get(name, name.replace(" ", ""))
        meta = self._meta(name)
        if internal in self.chars:
            out = self._char_stats(self.chars[internal], meta, level)
            out["kind"] = "troop"
        elif internal in self.buildings:
            out = self._char_stats(self.buildings[internal], meta, level)
            out["kind"] = "building"
            out["lifetime"] = self.buildings[internal].get("life_time", 0) / 1000.0
        else:
            out = self._spell_stats(name, meta, level)
            if out is None:
                return None
            out["kind"] = "spell"
        if meta:
            out["elixir"] = meta.get("elixir")
            out["arena"] = meta.get("arena")
        return out

    def _char_stats(self, ch, meta, level):
        rarity = ch.get("rarity") or (meta or {}).get("rarity") or "Common"
        return {
            "hp": self.scaled(ch, "hitpoints", rarity, level),
            "dmg": self._damage(ch, rarity, level),
            "hitspeed": ch.get("hit_speed", 1000) / 1000.0,
            "range": (ch.get("range") or 0) / 1000.0,
            "speed": (ch.get("speed") or 0) / 60.0,
            "sight": (ch.get("sight_range") or 5500) / 1000.0,
            "body": (ch.get("collision_radius") or 0) / 1000.0,
            "splash": (ch.get("area_damage_radius") or 0) / 1000.0,
            "load_time": (ch.get("load_time") or 0) / 1000.0,
            "deploy_time": (ch.get("deploy_time") or 1000) / 1000.0,
            "mass": ch.get("mass", 1),
            "count": ch.get("summon_number") or 1,
            "attacks_air": bool(ch.get("attacks_air", False)),
            "flying": (ch.get("flying_height") or 0) > 0,
            "target_only_buildings": bool(ch.get("target_only_buildings",
                                                 False)),
            "rarity": rarity,
        }

    def _spell_stats(self, name, meta, level):
        row = self.spells.get(name.replace(" ", ""))
        if row is None:
            proj_name = SPELL_PROJECTILES.get(name)
            row = self.projectiles.get(proj_name) if proj_name else None
        if row is None:
            return None
        rarity = row.get("rarity") or (meta or {}).get("rarity") or "Common"
        pct = row.get("crown_tower_damage_percent") or 0
        return {
            "dmg": self.scaled(row, "damage", rarity, level),
            "radius": (row.get("radius") or 0) / 1000.0,
            "crown_factor": (100 + pct) / 100.0,
            "pushback": (row.get("pushback") or 0) / 1000.0,
            "buff": row.get("buff"),
            "buff_time": (row.get("buff_time") or 0) / 1000.0,
            "rarity": rarity,
        }


if __name__ == "__main__":
    cd = CardData()
    for name in ("Knight", "Archers", "Musketeer", "Giant", "Mega Minion",
                 "Cannon", "Fireball", "Arrows", "Zap"):
        print(f"{name:12s}", cd.stats(name, 11))
