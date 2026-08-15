"""F2: the Next->hand transfer takes 2s (1s at double elixir and above);
the played slot sits EMPTY meanwhile — unplayable, masked off, and its
hand one-hot reads all zeros. Burst-dumping the hand is impossible now.
"""

import numpy as np

from crsim import cards
from crsim.engine import Engine
from crsim.env import CREnv


def make_engine():
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                  shuffle=False)


def test_played_slot_is_empty_for_two_seconds():
    eng = make_engine()
    assert eng.play(0, 1, 9.0, 5.0)          # Ice Spirit, cost 1
    assert not eng.play(0, 1, 9.0, 5.0), "slot must be empty mid-deal"
    for _ in range(19):
        eng.tick()
    assert not eng.play(0, 1, 9.0, 5.0), "still dealing at 1.9s"
    for _ in range(2):
        eng.tick()
    assert eng.play(0, 1, 9.0, 5.0), "dealt after 2s: playable again"


def test_deal_is_faster_at_double_elixir():
    eng = make_engine()
    eng.tick_count = 1250                    # t = 125s: x2 elixir
    eng.t = 125.0
    eng.elixir[0] = 10.0
    assert eng.play(0, 1, 9.0, 5.0)
    for _ in range(9):
        eng.tick()
    assert not eng.play(0, 1, 9.0, 5.0), "still dealing at 0.9s"
    for _ in range(2):
        eng.tick()
    assert eng.play(0, 1, 9.0, 5.0), "1s deal during double elixir"


def test_mask_and_obs_reflect_the_empty_slot():
    env = CREnv(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0,
                shuffle=False)
    eng = env.eng
    assert eng.play(0, 1, 9.0, 5.0)
    mask = env.action_mask(0)
    base = 1 + 1 * 144
    assert not mask[base:base + 144].any(), "empty slot fully masked"
    _, sc = env.obs(0)
    block = sc[14 + 1 * cards.N_CARDS: 14 + 2 * cards.N_CARDS]
    assert float(block.sum()) == 0.0, "empty slot one-hot must be all zeros"
    other = sc[14: 14 + cards.N_CARDS]
    assert float(other.sum()) == 1.0, "untouched slots keep their one-hot"
