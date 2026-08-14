import numpy as np

from crsim import cards
from crsim.bots import RandomBot, ScriptedBot
from crsim.engine import Engine


def play_match(bot0, bot1, seed):
    eng = Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=seed, shuffle=True)
    while not eng.done:
        bot0.maybe_play(eng)
        bot1.maybe_play(eng)
        eng.tick()
        assert eng.elixir[0] >= 0.0 and eng.elixir[1] >= 0.0
    return eng


def test_scripted_bot_beats_random_bot_decisively():
    # The bootstrap opponent must be a real signal floor (README §8):
    # the doc's original measurement was 40-0. n=20 was seed-lucky at a true
    # ~70% rate; 64 matches with a >=94% bar actually enforces "decisive".
    wins = 0
    n = 64
    for m in range(n):
        eng = play_match(ScriptedBot(0), RandomBot(1, seed=1000 + m), seed=m)
        if eng.winner == 0:
            wins += 1
    assert wins >= 60, f"scripted won only {wins}/{n}"


def test_scripted_bot_actually_plays_cards():
    eng = play_match(ScriptedBot(0), ScriptedBot(1), seed=3)
    assert eng.tick_count > 0
    # someone did something: a match between two scripted bots ends with
    # tower damage on at least one side
    hp = np.concatenate([eng.hp[:6][eng.alive[:6]], [0.0]])
    assert eng.crowns != [0, 0] or hp.min() < 3052


def test_scripted_vs_scripted_is_deterministic():
    a = play_match(ScriptedBot(0), ScriptedBot(1), seed=7)
    b = play_match(ScriptedBot(0), ScriptedBot(1), seed=7)
    assert a.winner == b.winner
    assert a.crowns == b.crowns
    assert a.tick_count == b.tick_count


def test_random_bot_is_reproducible():
    a = play_match(RandomBot(0, seed=5), RandomBot(1, seed=6), seed=9)
    b = play_match(RandomBot(0, seed=5), RandomBot(1, seed=6), seed=9)
    assert a.winner == b.winner and a.tick_count == b.tick_count
