"""Loader for the RoyaleAPI cr-api-data game-data dumps in sim/data/.

Converts game-internal units to sim units and applies per-level rarity
multipliers, so any card's stats can be produced at any level (tournament
standard = 11, or a young account's actual levels).

Unit conventions in the dumps:
  hitpoints/damage      level-1 base; scale by rarity power_level_multiplier
  hit_speed, load_time, deploy_time      milliseconds
  range, sight_range, collision_radius   milli-tiles (1000 = 1 tile)
  speed                                  tiles per minute
Data vintage: Dec 2023 — post-2023 balance changes need spot-checks.
"""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def _load(name):
    return json.load(open(DATA / name))


def _index(rows):
    return {r["name"]: r for r in rows if "name" in r}


class CardData:
    def __init__(self):
        self.cards = _index(_load("cards.json"))              # meta: arena, rarity, elixir
        self.chars = _index(_load("cards_stats_characters.json"))
        self.buildings = _index(_load("cards_stats_building.json"))
        self.spells = _index(_load("cards_stats_spell.json"))
        self.projectiles = _index(_load("cards_stats_projectile.json"))
        self.mult = {r["name"]: r["power_level_multiplier"]
                     for r in _load("rarities.json")}

    def level_factor(self, rarity, level):
        """Stat multiplier for a card of `rarity` at `level` (level 1 = 1.0).
        All rarities share the same curve; rarity sets the START level
        (common 1, rare 3, epic 6, legendary 9, champion 11) — the dumps'
        base stats are already at the rarity's start level, and the
        multiplier list is indexed by levels above start."""
        start = {"Common": 1, "Rare": 3, "Epic": 6,
                 "Legendary": 9, "Champion": 11}[rarity]
        steps = level - start
        if steps <= 0:
            return 1.0
        return self.mult[rarity][steps - 1] / 100.0

    def stats(self, name, level=11):
        """Sim-unit stats for a character card at `level`."""
        meta = self.cards.get(name.replace(" ", ""), None) or \
            next((c for c in self.cards.values()
                  if c.get("name_en", c.get("name", "")) == name), None)
        ch = self.chars[name] if name in self.chars else None
        if ch is None:
            return None
        rarity = ch.get("rarity") or (meta or {}).get("rarity") or "Common"
        f = self.level_factor(rarity, level)
        out = {
            "hp": round(ch["hitpoints"] * f),
            "dmg": round(ch.get("damage", 0) * f),
            "hitspeed": ch.get("hit_speed", 1000) / 1000.0,
            "range": ch.get("range", 0) / 1000.0,
            "speed": ch.get("speed", 0) / 60.0,
            "sight": ch.get("sight_range", 5500) / 1000.0,
            "body": ch.get("collision_radius", 0) / 1000.0,
            "load_time": ch.get("load_time", 0) / 1000.0,
            "deploy_time": ch.get("deploy_time", 1000) / 1000.0,
            "mass": ch.get("mass", 1),
            "attacks_air": bool(ch.get("attacks_air", False)),
            "flying": ch.get("flying_height", 0) > 0,
            "target_only_buildings": bool(ch.get("target_only_buildings", False)),
            "rarity": rarity,
        }
        return out


if __name__ == "__main__":
    cd = CardData()
    for name in ("Knight", "Musketeer", "Giant", "Hog Rider", "Skeletons"):
        print(name, cd.stats(name, 11))
