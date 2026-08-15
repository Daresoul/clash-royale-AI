"""B0.5: sticky lock-on targeting.

Real CR troops acquire a target and KEEP it until it dies or becomes
invalid — they never switch to merely-nearer enemies. Defensive buildings
(towers, Cannon) additionally drop the lock when the target leaves their
range. A troop marching to the fallback building (nothing in sight) is NOT
locked — it keeps scanning and acquires troops entering its sight.

These invariants are what make kiting, tank-screening and building pulls
work; the old 0.3s re-argmin broke all three. Tile-exact pull placements
(4-3 Cannon etc.) are validated when B8 lands edge-based ranges.

Reference engine only — batch parity comes from tests/test_agreement.py.
"""

from crsim import cards
from crsim.engine import Engine

KNIGHT = cards.CARD_BY_NAME["Knight"].cid
GIANT = cards.CARD_BY_NAME["Giant"].cid
MUSKETEER = cards.CARD_BY_NAME["Musketeer"].cid
HOG = cards.CARD_BY_NAME["Hog Rider"].cid
CANNON = cards.CARD_BY_NAME["Cannon"].cid
SKELETONS = cards.CARD_BY_NAME["Skeletons"].cid


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def tick(eng, n):
    for _ in range(n):
        eng.tick()


def test_troop_does_not_switch_to_nearer_enemy():
    """The anti-re-argmin invariant: a locked troop ignores closer arrivals."""
    eng = make_engine()
    m = eng.spawn(0, MUSKETEER, 9.0, 8.0)
    a = eng.spawn(1, KNIGHT, 9.0, 12.0)      # 4 tiles: in sight
    tick(eng, 11)                            # deploy + first retarget
    assert eng.tgt[m] == a
    b = eng.spawn(1, KNIGHT, 9.0, 9.0)       # 1 tile: much nearer
    tick(eng, 15)                            # deploy of b + several rescans
    assert eng.tgt[m] == a, "lock must hold; re-argmin would switch to b"


def test_lock_breaks_on_target_death():
    eng = make_engine()
    m = eng.spawn(0, MUSKETEER, 9.0, 8.0)
    a = eng.spawn(1, KNIGHT, 9.0, 12.0)
    b = eng.spawn(1, KNIGHT, 9.0, 9.5)
    tick(eng, 11)
    assert eng.tgt[m] == b                  # b is nearer at first scan
    eng.hp[b] = 0.0
    tick(eng, 5)                             # death + next scan
    assert eng.tgt[m] == a, "after target dies, reacquire normally"


def test_tower_stays_on_tank_while_support_is_nearer():
    """Tank-first: the tower keeps shooting the Giant even when a nearer
    Musketeer walks under it. This is the core screening mechanic."""
    eng = make_engine()
    g = eng.spawn(0, GIANT, 14.5, 20.0)       # 5.5 tiles from s1 right princess
    tick(eng, 11)
    assert eng.tgt[5] == g                    # tower locked the giant
    m = eng.spawn(0, MUSKETEER, 14.5, 22.5)   # 3 tiles: nearer than the giant
    tick(eng, 15)
    assert eng.alive[g] and eng.alive[m]
    assert eng.tgt[5] == g, "tower must hold the tank lock, not snipe support"


def test_tower_drops_lock_when_target_leaves_range():
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 14.5, 19.0)      # inside s1 right princess range
    tick(eng, 11)
    assert eng.tgt[5] == k
    # yank the knight out of range (test-only teleport)
    eng.x[k], eng.y[k] = 2.0, 17.0
    tick(eng, 5)                              # past the next scan
    assert eng.tgt[5] != k, "defensive buildings drop out-of-range locks"


def test_building_only_troop_relocks_next_building_when_target_dies():
    eng = make_engine()
    h = eng.spawn(0, HOG, 9.0, 15.0)
    c = eng.spawn(1, CANNON, 9.0, 20.0)
    tick(eng, 11)
    assert eng.tgt[h] == c
    eng.hp[c] = 0.0
    tick(eng, 5)
    assert eng.tgt[h] >= 0 and eng.bldg[eng.tgt[h]], \
        "hog re-locks the next building after the cannon dies"


def test_marching_troop_still_acquires_sight_entries():
    """Fallback building march is NOT a lock: troops entering sight are
    acquired (regression guard for the pre-B0.5 behavior that was right)."""
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 9.0, 4.0)        # nothing in sight -> marches
    tick(eng, 11)
    assert eng.tgt[k] >= 0 and eng.bldg[eng.tgt[k]]
    s = eng.spawn(1, KNIGHT, 9.0, float(eng.y[k]) + 3.0)  # enters sight
    tick(eng, 15)
    assert eng.tgt[k] == s, "marching troop must acquire the sight entry"


def test_kite_lock_survives_distance():
    """Kiting: once locked, the chaser follows even past its own sight
    radius — the lock does not expire with distance for moving troops."""
    eng = make_engine()
    m = eng.spawn(0, MUSKETEER, 9.0, 8.0)
    a = eng.spawn(1, KNIGHT, 9.0, 12.5)       # in sight (4.5 < 6.0)
    tick(eng, 11)
    assert eng.tgt[m] == a
    eng.x[a], eng.y[a] = 2.0, 14.0            # teleport: 7+ tiles, out of sight
    tick(eng, 5)
    assert eng.tgt[m] == a, "troop lock must survive leaving sight range"


# ------------------------------------------------- F1: lock geometry

def test_locked_on_tower_cannot_be_pulled_off():
    """A unit already attacking a tower ignores later deploys — pulls
    only work BEFORE the lock (the audit's headline bin-1)."""
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 14.5, 21.0)      # walks to s1 right princess
    for _ in range(60):
        eng.tick()
        if eng.tgt[k] == 5 and eng.hp[5] < eng.max_hp[5]:
            break
    assert eng.tgt[k] == 5, "knight locked on the tower"
    s = eng.spawn(1, SKELETONS, float(eng.x[k]) - 1.0, float(eng.y[k]))
    tick(eng, 15)
    assert eng.tgt[k] == 5, "deploying next to him must NOT pull him off"
    assert eng.alive[s] or True


def test_march_targets_crown_tower_not_off_path_building():
    """Fallback march aims at the nearest enemy CROWN TOWER; an enemy
    building outside sight must not magnetize the march."""
    eng = make_engine()
    c = eng.spawn(1, CANNON, 2.0, 20.0)       # far off the right lane
    k = eng.spawn(0, KNIGHT, 14.5, 12.0)      # right lane, cannon 12+ away
    tick(eng, 12)
    assert eng.tgt[k] in (3, 4, 5), \
        f"march target must be a crown tower, got slot {int(eng.tgt[k])}"


def test_building_capture_requires_sight_entry():
    """The march re-scans: a building entering the troop's sight radius
    captures it (real pull geometry), and then it IS a hard lock."""
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 14.5, 12.0)
    c = eng.spawn(1, CANNON, 12.5, 19.0)      # will enter sight en route
    for _ in range(80):
        eng.tick()
        if eng.tgt[k] == c:
            break
    assert eng.tgt[k] == c, "cannon in sight range captures the march"
    s = eng.spawn(1, SKELETONS, float(eng.x[k]), float(eng.y[k]) - 1.0)
    tick(eng, 15)
    assert eng.tgt[k] == c, "captured building target is a hard lock"


def test_building_only_troop_not_magnetized_beyond_sight():
    """Giant (sight 7.5) marching mid-lane must aim at the tower, not an
    enemy building 10+ tiles away in the other lane."""
    eng = make_engine()
    c = eng.spawn(1, CANNON, 1.0, 22.0)
    g = eng.spawn(0, GIANT, 14.5, 10.0)       # cannon ~18 tiles away
    tick(eng, 12)
    assert eng.tgt[g] in (3, 4, 5), \
        "building-only fallback is the nearest crown tower, not any building"
