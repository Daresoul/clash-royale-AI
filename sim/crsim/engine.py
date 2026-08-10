"""Single-match reference engine. Readable. The oracle.

The batched engine (batch.py) is validated against this one; do not delete it
to "reduce duplication" (README §2.5).
"""


class Engine:
    def __init__(self, deck0, deck1, seed=0, shuffle=True):
        raise NotImplementedError("engine not built yet")
