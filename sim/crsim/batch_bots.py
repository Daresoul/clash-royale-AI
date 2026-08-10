"""Vectorised ports of bots.py. Must stay behaviourally identical to the
single-env bots — the statistical-equivalence half of tests/test_agreement.py
depends on it."""


class BatchRandomBot:
    def __init__(self, side, seed=0):
        raise NotImplementedError


class BatchScriptedBot:
    def __init__(self, side):
        raise NotImplementedError
