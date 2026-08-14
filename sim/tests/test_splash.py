"""B1: troop splash damage (Valkyrie 360° melee, Baby Dragon area spit).

Splash centers on the TARGET's position with the attacker's `splash`
radius; victims are every legal enemy in the circle (air only if the
attacker targets air). Friendlies are never hit; towers in the circle
take full damage (crown factors are spell-only). Arrows stays a single
366 hit until wave timing matters (see cards.py docstring).

Reference engine only — batch parity comes from tests/test_agreement.py.
"""

from crsim import cards
from crsim.engine import Engine

KNIGHT = cards.CARD_BY_NAME["Knight"].cid
VALKYRIE = cards.CARD_BY_NAME["Valkyrie"].cid
BABY_DRAGON = cards.CARD_BY_NAME["Baby Dragon"].cid
SKELETONS = cards.CARD_BY_NAME["Skeletons"].cid
MINIONS = cards.CARD_BY_NAME["Minions"].cid


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def tick(eng, n):
    for _ in range(n):
        eng.tick()


def spawn_skeleton_pack(eng, s, x, y):
    """Three skeletons clustered like a real deploy (formation offsets)."""
    ids = []
    for k in range(3):
        ox, oy = ((0.0, 0.0), (0.7, 0.0), (-0.7, 0.0))[k]
        ids.append(eng.spawn(s, SKELETONS, x + ox, y + oy))
    return ids


def test_valkyrie_kills_a_skeleton_pack_in_one_swing():
    eng = make_engine()
    eng.spawn(0, VALKYRIE, 9.0, 13.0)
    packs = spawn_skeleton_pack(eng, 1, 9.0, 14.5)
    # single-target needs 3 swings (~45 ticks at 1.5s); splash needs one
    tick(eng, 30)
    assert not any(eng.alive[i] for i in packs), \
        "360-degree splash must clear the whole pack in one swing"


def test_valkyrie_splash_does_not_hit_air():
    eng = make_engine()
    eng.spawn(0, VALKYRIE, 9.0, 13.0)
    spawn_skeleton_pack(eng, 1, 9.0, 14.5)
    m = eng.spawn(1, MINIONS, 9.0, 14.5)   # flying, stacked on the pack
    tick(eng, 30)
    assert eng.alive[m] and eng.hp[m] == eng.max_hp[m], \
        "Valkyrie cannot target air; her splash must not hit air either"


def test_valkyrie_splash_does_not_hit_friendlies():
    """Deterministic single swing: friendly knight sits inside the splash
    circle; the enemy skeleton ties distances so it attacks the Valkyrie
    (first-index tie-break), leaving the knight provably untouched."""
    eng = make_engine()
    v = eng.spawn(0, VALKYRIE, 9.0, 13.0)
    s = eng.spawn(1, SKELETONS, 9.0, 14.0)   # 1.0 from valk: in reach
    f = eng.spawn(0, KNIGHT, 8.0, 14.0)      # 1.0 from target: in the circle
    eng.dep[v] = eng.dep[s] = eng.dep[f] = 0.0
    tick(eng, 1)                             # scan + one swing, same tick
    assert not eng.alive[s] or eng.hp[s] < eng.max_hp[s]  # splash landed
    assert eng.hp[f] == eng.max_hp[f], \
        "friendly inside the splash circle must not take damage"


def test_baby_dragon_splashes_an_air_cluster():
    eng = make_engine()
    eng.spawn(0, BABY_DRAGON, 9.0, 12.0)
    minions = [eng.spawn(1, MINIONS, 9.0 + ox, 14.5 + oy)
               for ox, oy in ((0.0, 0.0), (0.7, 0.0), (-0.7, 0.0))]
    tick(eng, 14)                          # deploy + first spit
    hit = [i for i in minions if eng.hp[i] < eng.max_hp[i]]
    assert len(hit) == 3, f"area spit must hit the whole cluster, hit {len(hit)}"
    assert all(eng.alive[i] for i in minions)  # 168 < 230: chipped, not dead


def test_single_target_attacker_unchanged():
    eng = make_engine()
    eng.spawn(0, KNIGHT, 9.0, 13.0)
    a = eng.spawn(1, SKELETONS, 9.0, 14.4)
    b = eng.spawn(1, SKELETONS, 9.7, 14.4)
    tick(eng, 16)                          # first knight swing only
    dead = int(not eng.alive[a]) + int(not eng.alive[b])
    assert dead == 1, f"knight has no splash; exactly one skeleton dies, got {dead}"


def test_splash_chips_towers_at_full_damage():
    eng = make_engine()
    eng.spawn(0, VALKYRIE, 14.5, 22.8)
    eng.spawn(1, KNIGHT, 14.5, 24.2)       # 1.3 tiles from s1 right princess
    tick(eng, 40)                          # approach + at least one swing
    assert eng.hp[5] < eng.max_hp[5], \
        "tower inside the splash circle takes (full) troop splash damage"
