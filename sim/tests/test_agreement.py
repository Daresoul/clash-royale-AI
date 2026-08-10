"""Validates batch.py against engine.py. Run after ANY mechanics change to
either engine. Also runnable as a script: python tests/test_agreement.py

Two halves, because bit-exactness across a full match is not achievable (the
sim is chaotic; one tick's difference in one death shifts slot allocation and
the games separate completely):

1. exact state agreement over the opening ticks, deterministic schedule,
   deck shuffling disabled — threshold to pass is 500 ticks;
2. statistical equivalence over 128 matches per engine.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crsim import batch, cards, engine
from crsim.batch import BatchEngine
from crsim.bots import RandomBot, ScriptedBot
from crsim.batch_bots import BatchRandomBot, BatchScriptedBot
from crsim.engine import Engine

EXACT_TICK_THRESHOLD = 500
MAX_EXACT_TICKS = 1500
N_STAT_MATCHES = 128


def deterministic_schedule():
    """(tick, side, slot, x, y) plays; some fail on elixir — identically."""
    sched = []
    for k in range(60):
        tick = 20 + k * 25
        side = k % 2
        slot = k % 4
        gx = (k * 3) % 9
        gy = (k * 5) % 8 + (0 if side == 0 else 8)
        sched.append((tick, side, slot, gx * 2 + 1.0, gy * 2 + 1.0))
    return sched


def states_equal(eng, benv, b):
    checks = [
        (eng.alive, benv.alive[b]),
        (eng.x, benv.e[batch.X, b]),
        (eng.y, benv.e[batch.Y, b]),
        (eng.hp, benv.e[batch.HP, b]),
        (eng.cd, benv.e[batch.CD, b]),
        (eng.dep, benv.e[batch.DEP, b]),
        (eng.rt, benv.e[batch.RT, b]),
        (eng.tgt, benv.tgt[b]),
        (eng.elixir, benv.elixir[:, b]),
        (np.array(eng.crowns), benv.crowns[:, b]),
        (np.array(eng.cycle), benv.cycles[:, b]),
    ]
    return all(np.array_equal(a, v) for a, v in checks)


def run_exact_agreement():
    deck = cards.DECK_HOG_CYCLE
    eng = Engine(deck, deck, seed=0, shuffle=False)
    benv = BatchEngine(4, deck, deck, seed=0, shuffle=False)
    sched = {(t, s): (slot, x, y) for t, s, slot, x, y in deterministic_schedule()}
    agree = 0
    for tick in range(MAX_EXACT_TICKS):
        for s in (0, 1):
            if (tick, s) in sched:
                slot, x, y = sched[(tick, s)]
                r1 = eng.play(s, slot, x, y)
                r2 = benv.play_single(0, s, slot, x, y)
                assert r1 == r2, f"play acceptance diverged at tick {tick}"
        eng.tick()
        benv.tick()
        if eng.done or benv.done[0]:
            break
        if not states_equal(eng, benv, 0):
            break
        agree += 1
    return agree


def single_engine_stats():
    wins = np.zeros(2)
    crowns = np.zeros(2)
    durations = []
    draws = 0
    for m in range(N_STAT_MATCHES):
        eng = Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE,
                     seed=m, shuffle=True)
        b0, b1 = ScriptedBot(0), RandomBot(1, seed=5000 + m)
        while not eng.done:
            b0.maybe_play(eng)
            b1.maybe_play(eng)
            eng.tick()
        if eng.winner in (0, 1):
            wins[eng.winner] += 1
        else:
            draws += 1
        crowns += eng.crowns
        durations.append(eng.t)
    n = N_STAT_MATCHES
    return wins / n, draws / n, crowns / n, float(np.mean(durations))


def batched_engine_stats():
    n = N_STAT_MATCHES
    benv = BatchEngine(n, cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE,
                       seed=0, shuffle=True)
    b0, b1 = BatchScriptedBot(0), BatchRandomBot(1, seed=42)
    while not benv.done.all():
        b0.maybe_play(benv)
        b1.maybe_play(benv)
        benv.tick()
    wins = np.array([(benv.winner == 0).sum(), (benv.winner == 1).sum()])
    draws = (benv.winner == -1).sum()
    crowns = benv.crowns.sum(axis=1)
    return wins / n, draws / n, crowns / n, float(np.mean(benv.duration))


def test_exact_agreement_over_opening_ticks():
    agree = run_exact_agreement()
    assert agree >= EXACT_TICK_THRESHOLD, f"only {agree} bit-exact ticks"


def test_statistical_equivalence():
    w_s, d_s, c_s, t_s = single_engine_stats()
    w_b, d_b, c_b, t_b = batched_engine_stats()
    assert abs(w_s[0] - w_b[0]) <= 0.12
    assert abs(w_s[1] - w_b[1]) <= 0.12
    assert abs(d_s - d_b) <= 0.08
    assert abs(c_s[0] - c_b[0]) <= 0.40
    assert abs(c_s[1] - c_b[1]) <= 0.40
    assert abs(t_s - t_b) <= 10.0


if __name__ == "__main__":
    agree = run_exact_agreement()
    ok = agree >= EXACT_TICK_THRESHOLD
    print(f"exact agreement: {agree} ticks ({agree / 10.0:.1f}s) "
          f"[threshold {EXACT_TICK_THRESHOLD}] {'ok' if ok else 'FAIL'}")
    w_s, d_s, c_s, t_s = single_engine_stats()
    w_b, d_b, c_b, t_b = batched_engine_stats()
    rows = [("side-0 win rate", w_s[0], w_b[0], 0.12),
            ("side-1 win rate", w_s[1], w_b[1], 0.12),
            ("draw rate", d_s, d_b, 0.08),
            ("mean crowns s0", c_s[0], c_b[0], 0.40),
            ("mean crowns s1", c_s[1], c_b[1], 0.40),
            ("mean duration (s)", t_s, t_b, 10.0)]
    print(f"{'':22s}{'single':>9s}{'batched':>9s}{'diff':>8s}")
    for name, a, v, tol in rows:
        d = abs(a - v)
        ok = ok and d <= tol
        print(f"{name:22s}{a:9.3f}{v:9.3f}{d:8.3f}  {'ok' if d <= tol else 'FAIL'}")
    print("OVERALL:", "PASS" if ok else "FAIL")
