"""Card database. ALL card stats live here so a rebalance is a one-file edit.

Stats are approximate tournament-standard (level 11) values from community
wikis — verify against statsroyale before trusting a trained policy on the
live client (README §3.11). Speeds are tiles/second, ranges and radii are
tiles, hitspeeds are seconds.
"""

from dataclasses import dataclass

TROOP, BUILDING, SPELL = 0, 1, 2


@dataclass(frozen=True)
class Card:
    cid: int
    name: str
    cost: int
    ctype: int
    hp: float = 0.0
    dmg: float = 0.0
    hitspeed: float = 1.0
    range: float = 1.0
    speed: float = 0.0
    count: int = 1
    flying: bool = False
    targets_air: bool = False
    building_only: bool = False
    radius: float = 0.0      # spells only
    lifetime: float = 0.0    # buildings only
    deploy_time: float = 1.0
    body: float = 0.0        # collision radius, tiles (0 = no body)


_POOL = [
    Card(0, "Knight", 3, TROOP, hp=1766, dmg=202, hitspeed=1.2, range=1.2, speed=1.0, body=0.5),
    Card(1, "Archers", 3, TROOP, hp=304, dmg=107, hitspeed=0.9, range=5.0, speed=1.0,
         count=2, targets_air=True, body=0.4),
    Card(2, "Goblins", 2, TROOP, hp=202, dmg=169, hitspeed=1.1, range=1.0, speed=1.5,
         count=3, body=0.35),
    Card(3, "Skeletons", 1, TROOP, hp=81, dmg=81, hitspeed=1.0, range=1.0, speed=1.5,
         count=3, body=0.3),
    Card(4, "Ice Spirit", 1, TROOP, hp=230, dmg=110, hitspeed=2.5, range=1.0, speed=1.5, body=0.3),
    Card(5, "Ice Golem", 2, TROOP, hp=1199, dmg=75, hitspeed=2.5, range=1.0, speed=1.0,
         building_only=True, body=0.5),
    Card(6, "Musketeer", 4, TROOP, hp=720, dmg=218, hitspeed=1.0, range=6.0, speed=1.0,
         targets_air=True, body=0.45),
    Card(7, "Mini PEKKA", 4, TROOP, hp=1361, dmg=720, hitspeed=1.8, range=1.0, speed=1.5, body=0.5),
    Card(8, "Valkyrie", 4, TROOP, hp=1908, dmg=267, hitspeed=1.5, range=1.0, speed=1.0, body=0.5),
    Card(9, "Hog Rider", 4, TROOP, hp=1696, dmg=318, hitspeed=1.6, range=1.0, speed=2.0,
         building_only=True, body=0.55),
    Card(10, "Giant", 5, TROOP, hp=4091, dmg=254, hitspeed=1.5, range=1.2, speed=0.75,
         building_only=True, body=0.75),
    Card(11, "Minions", 3, TROOP, hp=230, dmg=129, hitspeed=1.0, range=1.6, speed=1.5,
         count=3, flying=True, targets_air=True, body=0.35),
    Card(12, "Baby Dragon", 4, TROOP, hp=1152, dmg=160, hitspeed=1.5, range=3.5,
         speed=1.5, flying=True, targets_air=True, body=0.55),
    Card(13, "Cannon", 3, BUILDING, hp=824, dmg=212, hitspeed=1.0, range=5.5,
         lifetime=30.0, body=0.9),
    Card(14, "Fireball", 4, SPELL, dmg=689, radius=2.5),
    Card(15, "Zap", 2, SPELL, dmg=192, radius=2.5),
    # stats from sim/data game dumps at tournament level 11
    Card(16, "Mega Minion", 3, TROOP, hp=837, dmg=312, hitspeed=1.5, range=1.6,
         speed=1.0, flying=True, targets_air=True, body=0.6),
    Card(17, "Arrows", 3, SPELL, dmg=369, radius=4.0),  # v1: 3 waves as one hit
]

CARDS = {c.cid: c for c in _POOL}
CARD_BY_NAME = {c.name: c for c in _POOL}
N_CARDS = len(_POOL)

DECK_HOG_CYCLE = [9, 4, 3, 13, 6, 5, 14, 15]
DECK_GIANT_BEATDOWN = [10, 6, 12, 11, 8, 7, 14, 15]
# the deployment deck: 2026 Arena-3 meta (giant-musketeer beatdown), all
# cards account-legal by Arena 3 — this is what the account levels
DECK_GIANT_A3 = [10, 6, 7, 8, 16, 3, 17, 14]

# Tower pseudo-cards (not part of the playable pool).
TOWER_KING = Card(-1, "King Tower", 0, BUILDING, hp=4008, dmg=109, hitspeed=1.0,
                  range=7.0, targets_air=True, deploy_time=0.0, body=1.7)
TOWER_PRINCESS = Card(-2, "Princess Tower", 0, BUILDING, hp=2534, dmg=107,
                      hitspeed=0.8, range=7.5, targets_air=True,
                      deploy_time=0.0, body=1.4)
