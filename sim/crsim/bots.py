"""Single-env baseline bots. Vectorised ports live in batch_bots.py and must
stay behaviourally identical — the statistical-equivalence half of
tests/test_agreement.py depends on it."""


class RandomBot:
    def __init__(self, side, seed=0):
        raise NotImplementedError


class ScriptedBot:
    def __init__(self, side):
        raise NotImplementedError
