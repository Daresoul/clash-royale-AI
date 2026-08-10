"""Throughput measurement; separates engine cost from obs cost.

Usage:
    python benchmark.py [N]            # single-engine modes, N matches each
    python benchmark.py [N] --batched  # batched engine, B = 64, 256, 1024
"""


def bench_raw(n):
    raise NotImplementedError


def bench_scripted(n):
    raise NotImplementedError


def bench_env(n):
    raise NotImplementedError


def bench_batched(batch_size):
    raise NotImplementedError
