"""Gym-style wrapper: observation encoding, action decode, action masking,
reward shaping. Perspective-flips the board for side 1 so both players always
see themselves at the bottom (without this, self-play learns the game twice).
"""


class CREnv:
    N_ACTIONS = 577

    def __init__(self, deck0=None, deck1=None, seed=0, shuffle=True):
        raise NotImplementedError
