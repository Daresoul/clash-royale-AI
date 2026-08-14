"""Collision v1: ground troops have bodies (soft radial separation, mass-
weighted toward the heavier unit). Flying units and buildings/towers do not
collide in v1 (building bodies arrive with edge-based ranges later).
Separation must never push a ground unit across the river line."""

import numpy as np

from crsim import cards
from crsim.engine import Engine

KNIGHT = cards.CARD_BY_NAME["Knight"].cid
GIANT = cards.CARD_BY_NAME["Giant"].cid
SKELETONS = cards.CARD_BY_NAME["Skeletons"].cid
MINIONS = cards.CARD_BY_NAME["Minions"].cid


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def run_ticks(eng, n):
    for _ in range(n):
        eng.tick()


def test_overlapping_troops_separate():
    eng = make_engine()
    a = eng.spawn(0, KNIGHT, 9.0, 12.0)
    b = eng.spawn(0, KNIGHT, 9.05, 12.0)  # nearly stacked allies
    run_ticks(eng, 15)
    dx = float(eng.x[a] - eng.x[b])
    dy = float(eng.y[a] - eng.y[b])
    dist = (dx * dx + dy * dy) ** 0.5
    min_sep = float(eng.rad[a] + eng.rad[b])
    assert dist >= min_sep - 0.05, f"still overlapping: {dist:.2f} < {min_sep:.2f}"


def test_heavier_unit_displaces_less():
    eng = make_engine()
    g = eng.spawn(0, GIANT, 9.0, 12.0)
    s = eng.spawn(0, SKELETONS, 9.2, 12.0)
    gx0, sx0 = float(eng.x[g]), float(eng.x[s])
    run_ticks(eng, 10)
    g_moved = abs(float(eng.x[g]) - gx0)
    s_moved = abs(float(eng.x[s]) - sx0)
    assert s_moved > 3 * g_moved, (
        f"skeleton should be shoved, not the giant: giant {g_moved:.3f} "
        f"vs skeleton {s_moved:.3f}")


def test_flying_units_do_not_collide():
    eng = make_engine()
    k = eng.spawn(0, KNIGHT, 9.0, 12.0)
    m = eng.spawn(0, MINIONS, 9.0, 12.0)  # air stacked on ground: allowed
    run_ticks(eng, 10)
    dx = float(eng.x[k] - eng.x[m])
    dy = float(eng.y[k] - eng.y[m])
    assert (dx * dx + dy * dy) ** 0.5 < 0.2  # nobody pushed anybody


def test_separation_never_pushes_across_the_river():
    eng = make_engine()
    # two allies crammed against the river bank mid-lane (no bridge here)
    a = eng.spawn(0, KNIGHT, 9.0, 15.8)
    b = eng.spawn(0, KNIGHT, 9.0, 15.9)
    run_ticks(eng, 15)
    assert float(eng.y[a]) < 16.0 and float(eng.y[b]) < 16.0


def test_tank_screens_the_unit_behind_it():
    # the strategic point of collision: a swarm cannot occupy the same cell
    # as the tank it hides behind — bodies force a real formation
    eng = make_engine()
    ids = [eng.spawn(0, KNIGHT, 9.0, 12.0) for _ in range(4)]
    run_ticks(eng, 20)
    xs = [float(eng.x[i]) for i in ids]
    ys = [float(eng.y[i]) for i in ids]
    dists = [((xs[i] - xs[j]) ** 2 + (ys[i] - ys[j]) ** 2) ** 0.5
             for i in range(4) for j in range(i + 1, 4)]
    assert min(dists) >= float(2 * eng.rad[ids[0]]) - 0.1
