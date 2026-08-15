"""Card database. ALL card stats live here so a rebalance is a one-file edit.

Stats are tournament-standard (level 11) values regenerated from the game-data
dumps (sim/data/, loader sim/tools/carddata.py) and spot-checked against the
Clash Royale wiki's current tables + per-card balance history through
2026-08-15 (backlog A2+A4; audit trail in sim/data/SPOTCHECK.md).
tests/test_cards_verified.py pins every number below.

Units: speeds are tiles/second, ranges and radii are tiles, hitspeeds and
times are seconds, mass is the game's own mass unit (collision shares).

DELIBERATELY NOT from data until B8 (edge-based ranges): attack ranges and
body radii. The dumps store edge-based melee ranges (0.5-0.8) and ~uniform
0.5 collision radii; under center-based range semantics those make melee
combat unreachable. Bodies + ranges convert together in B8.

v1 approximations that are stats, not mechanics:
  - Ice Spirit: real card jumps, freezes 1.1s and dies (kamikaze). Modeled
    as a slow attacker (hitspeed 2.5 proxy) until B2 buffs land.
  - Arrows: real card hits in 3 waves of 122; one 366 hit until B1 splash.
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
    radius: float = 0.0        # spells only
    lifetime: float = 0.0      # buildings only
    deploy_time: float = 1.0
    body: float = 0.0          # collision radius, tiles (0 = no body); v1 values
    sight: float = 5.5         # aggro radius, per-card from data
    mass: float = 1.0          # collision displacement shares, from data
    load_time: float = 0.0     # stored for B4 (first-attack delay); unused
    splash: float = 0.0        # area damage radius (B1)
    crown_factor: float = 1.0  # spells: crown-tower damage multiplier
    stun: float = 0.0          # seconds of stun/freeze applied to victims (B2)
    kamikaze: bool = False     # dies on its own attack (Ice Spirit) (B2)
    death_dmg: float = 0.0     # nova damage on death (B5)
    death_radius: float = 0.0  # nova radius, tiles (B5)
    death_slow: float = 0.0    # seconds of slow applied by the nova (B5)
    death_spawn_cid: int = -1  # card spawned on death (B5)
    death_spawn_count: int = 0
    spawn_cid: int = -1        # periodic spawner: card per wave (B6)
    spawn_count: int = 0       # units per wave
    spawn_pause: float = 0.0   # seconds between waves
    first_hit: float = 0.0     # windup on entering attack range (F4);
                               # = hit_speed - load_time, wiki-verified
    jumps_river: bool = False  # Hog-class river jumpers (F6)
    proj_speed: float = 0.0    # spell travel, tiles/s from own king tower
                               # (F5); 0 = instant (Zap)


_POOL = [
    Card(0, "Knight", 3, TROOP, hp=1766, dmg=202, hitspeed=1.2, range=1.2,
         speed=1.0, body=0.5, sight=5.5, mass=6, load_time=0.7, first_hit=0.5),
    Card(1, "Archers", 3, TROOP, hp=304, dmg=112, hitspeed=0.9, range=5.0,
         speed=1.0, count=2, targets_air=True, body=0.4, sight=5.5, mass=3,
         load_time=0.4, first_hit=0.5),
    Card(2, "Goblins", 2, TROOP, hp=202, dmg=125, hitspeed=1.1, range=1.0,
         speed=2.0, count=4, body=0.35, sight=5.5, mass=2, load_time=0.7, first_hit=0.6),
    Card(3, "Skeletons", 1, TROOP, hp=81, dmg=81, hitspeed=1.1, range=1.0,
         speed=1.5, count=3, body=0.3, sight=5.5, mass=1, load_time=0.5, first_hit=0.5),
    # B2: real kamikaze — jump-range proxy 2.5, hits air, 1.5 splash,
    # freezes 1.1s, dies on attack (hitspeed is vestigial: it attacks once)
    Card(4, "Ice Spirit", 1, TROOP, hp=215, dmg=110, hitspeed=2.5, range=2.5,
         speed=2.0, targets_air=True, body=0.3, sight=5.5, mass=1,
         load_time=0.1, splash=1.5, stun=1.1, kamikaze=True, first_hit=0.2),
    # B5: death nova 84 in radius 2.0 (hits air) + 2s slow (-30%)
    # (slow duration 2.0 per wiki infobox; the dump's buff_time 1500 is stale)
    Card(5, "Ice Golem", 2, TROOP, hp=1315, dmg=84, hitspeed=2.5, range=1.0,
         speed=0.75, building_only=True, body=0.5, sight=7.0, mass=6,
         load_time=1.5, death_dmg=84, death_radius=2.0, death_slow=2.0, first_hit=1.0),
    Card(6, "Musketeer", 4, TROOP, hp=721, dmg=217, hitspeed=1.0, range=6.0,
         speed=1.0, targets_air=True, body=0.45, sight=6.0, mass=5,
         load_time=0.2, first_hit=0.7),
    Card(7, "Mini PEKKA", 4, TROOP, hp=1433, dmg=755, hitspeed=1.6, range=1.0,
         speed=1.5, body=0.5, sight=5.5, mass=4, load_time=1.1, first_hit=0.5),
    Card(8, "Valkyrie", 4, TROOP, hp=1907, dmg=266, hitspeed=1.5, range=1.2,
         speed=1.0, body=0.5, sight=5.5, mass=5, load_time=1.4, splash=2.0, first_hit=0.1),
    Card(9, "Hog Rider", 4, TROOP, hp=1697, dmg=317, hitspeed=1.6, range=1.0,
         speed=2.0, building_only=True, body=0.55, sight=9.5, mass=4,
         load_time=1.0, first_hit=0.6, jumps_river=True),
    Card(10, "Giant", 5, TROOP, hp=3968, dmg=253, hitspeed=1.5, range=1.2,
         speed=0.75, building_only=True, body=0.75, sight=7.5, mass=18,
         load_time=1.0, first_hit=0.5),
    Card(11, "Minions", 3, TROOP, hp=230, dmg=107, hitspeed=1.2, range=2.5,
         speed=1.5, count=3, flying=True, targets_air=True, body=0.35,
         sight=5.5, mass=2, load_time=0.5, first_hit=0.5),
    Card(12, "Baby Dragon", 4, TROOP, hp=1152, dmg=168, hitspeed=1.5,
         range=3.5, speed=1.5, flying=True, targets_air=True, body=0.55,
         sight=5.5, mass=5, load_time=1.2, splash=1.5, first_hit=0.3),
    Card(13, "Cannon", 3, BUILDING, hp=824, dmg=201, hitspeed=1.0, range=5.5,
         lifetime=30.0, body=0.9, sight=5.5, mass=0, first_hit=1.0),
    Card(14, "Fireball", 4, SPELL, dmg=688, radius=2.5, crown_factor=0.25,
         proj_speed=10.0),
    Card(15, "Zap", 2, SPELL, dmg=192, radius=2.5, crown_factor=0.25,
         stun=0.5),
    Card(16, "Mega Minion", 3, TROOP, hp=837, dmg=312, hitspeed=1.5,
         range=1.6, speed=1.0, flying=True, targets_air=True, body=0.6,
         sight=5.5, mass=6, load_time=1.1, first_hit=0.4),
    Card(17, "Arrows", 3, SPELL, dmg=366, radius=3.5, crown_factor=0.20,
         proj_speed=18.33),
]

CARDS = {c.cid: c for c in _POOL}
CARD_BY_NAME = {c.name: c for c in _POOL}
N_CARDS = len(_POOL)

DECK_HOG_CYCLE = [9, 4, 3, 13, 6, 5, 14, 15]
DECK_GIANT_BEATDOWN = [10, 6, 12, 11, 8, 7, 14, 15]
# the deployment deck: 2026 Arena-3 meta (giant-musketeer beatdown), all
# cards account-legal by Arena 3 — this is what the account levels
DECK_GIANT_A3 = [10, 6, 7, 8, 16, 3, 17, 14]

# Tower pseudo-cards (not part of the playable pool). Tournament level 11
# (King 4824/109, Princess 3052/109 — wiki-verified; the old 4008/2534 were
# the pre-Oct-2021 level-9 tournament values).
TOWER_KING = Card(-1, "King Tower", 0, BUILDING, hp=4824, dmg=109,
                  hitspeed=1.0, range=7.0, targets_air=True, deploy_time=0.0,
                  body=1.7, sight=7.0, mass=0, first_hit=0.5)
TOWER_PRINCESS = Card(-2, "Princess Tower", 0, BUILDING, hp=3052, dmg=109,
                      hitspeed=0.8, range=7.5, targets_air=True,
                      deploy_time=0.0, body=1.4, sight=7.5, mass=0, first_hit=0.8)
