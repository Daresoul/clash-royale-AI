"""Batched engine: B matches in lockstep, (NCOL, B, E) column-major layout.

What training should use. Validated against engine.py (the oracle) by
tests/test_agreement.py — run that after ANY mechanics change to either
engine.

Known fidelity gaps are documented in the README (§6): no collision/pushing,
waypoint pathing only, no stun/slow/knockback, no spawner or charge mechanics.
"""


class BatchEngine:
    def __init__(self, B, deck0, deck1, seed=0, shuffle=True):
        raise NotImplementedError
