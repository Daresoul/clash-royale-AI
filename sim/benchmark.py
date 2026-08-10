"""Throughput measurement; separates engine cost from obs cost.

Usage:
    python benchmark.py [N]            # single-engine modes, N matches each
    python benchmark.py [N] --batched  # batched engine, B = 64, 256, 1024

matches/s counts finished matches per wall-clock second; the realtime factor
is total simulated seconds per wall-clock second.
"""

import os
import sys
import time
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from crsim import cards
from crsim.batch import BatchEngine
from crsim.batch_bots import BatchRandomBot, BatchScriptedBot
from crsim.bots import RandomBot, ScriptedBot
from crsim.engine import Engine
from crsim.env import CREnv


@dataclass
class Result:
    label: str
    matches_per_s: float
    realtime_x: float

    def row(self):
        return (f"{self.label:36s}{self.matches_per_s:8.1f} match/s"
                f"{self.realtime_x:10.0f}x realtime")


def bench_raw(n):
    t0 = time.perf_counter()
    sim_s = 0.0
    for m in range(n):
        eng = Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=m)
        while not eng.done:
            eng.tick()
        sim_s += eng.t
    wall = time.perf_counter() - t0
    return Result("raw engine (no obs, no actions)", n / wall, sim_s / wall)


def bench_scripted(n):
    t0 = time.perf_counter()
    sim_s = 0.0
    for m in range(n):
        eng = Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=m)
        b0, b1 = ScriptedBot(0), RandomBot(1, seed=1000 + m)
        while not eng.done:
            b0.maybe_play(eng)
            b1.maybe_play(eng)
            eng.tick()
        sim_s += eng.t
    wall = time.perf_counter() - t0
    return Result("engine + scripted policy", n / wall, sim_s / wall)


def bench_env(n):
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    sim_s = 0.0
    for m in range(n):
        env = CREnv(seed=m)
        done = False
        while not done:
            a0 = int(rng.choice(np.nonzero(env.action_mask(0))[0]))
            a1 = int(rng.choice(np.nonzero(env.action_mask(1))[0]))
            _, _, done, info = env.step(a0, a1)
        sim_s += info["t"]
    wall = time.perf_counter() - t0
    return Result("full env (obs both sides + masks)", n / wall, sim_s / wall)


def bench_batched(batch_size):
    t0 = time.perf_counter()
    benv = BatchEngine(batch_size, cards.DECK_HOG_CYCLE,
                       cards.DECK_HOG_CYCLE, seed=0)
    b0, b1 = BatchScriptedBot(0), BatchRandomBot(1, seed=42)
    while not benv.done.all():
        b0.maybe_play(benv)
        b1.maybe_play(benv)
        benv.tick()
    wall = time.perf_counter() - t0
    return Result(f"batched engine + bots (B={batch_size})",
                  batch_size / wall, benv.duration.sum() / wall)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    n = int(args[0]) if args else 20
    if "--batched" in sys.argv:
        for b in (64, 256, 1024):
            print(bench_batched(b).row(), flush=True)
    else:
        for fn in (bench_raw, bench_scripted, bench_env):
            print(fn(n).row(), flush=True)


if __name__ == "__main__":
    main()
