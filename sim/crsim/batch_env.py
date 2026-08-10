"""Batched training env over BatchEngine: vectorised observations, action
masks, reward shaping and auto-reset for B matches at once.

Validated against env.CREnv (the single-match oracle) by
tests/test_batch_env.py, the same pattern as tests/test_agreement.py."""


class BatchCREnv:
    N_ACTIONS = 577

    def __init__(self, B, deck0=None, deck1=None, seed=0, shuffle=True,
                 auto_reset=True):
        raise NotImplementedError
