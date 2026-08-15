import numpy as np

from crsim import cards
from crsim.engine import Engine


def make_engine(**kw):
    kw.setdefault("shuffle", False)
    return Engine(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0, **kw)


def run_ticks(eng, n):
    for _ in range(n):
        if eng.done:
            break
        eng.tick()


# --- elixir economy -------------------------------------------------------

def test_elixir_starts_at_five():
    eng = make_engine()
    assert eng.elixir[0] == 5.0
    assert eng.elixir[1] == 5.0


def test_elixir_regenerates_one_per_2_8_seconds():
    eng = make_engine()
    run_ticks(eng, 28)  # 2.8 s
    assert abs(eng.elixir[0] - 6.0) < 0.01


def test_elixir_caps_at_ten():
    eng = make_engine()
    run_ticks(eng, 28 * 10)
    assert eng.elixir[0] <= 10.0
    assert abs(eng.elixir[0] - 10.0) < 1e-5


def test_elixir_double_time_after_120s():
    eng = make_engine()
    run_ticks(eng, 1205)  # t = 120.5s
    eng.elixir[:] = 0.0
    run_ticks(eng, 28)  # 2.8 s at double rate
    assert abs(eng.elixir[0] - 2.0) < 0.01


def test_elixir_double_in_first_ot_minute_triple_in_last():
    # triple elixir starts only in the LAST minute of overtime (the
    # Nov-2019 rule); the first overtime minute stays at double
    eng = make_engine()
    run_ticks(eng, 1810)  # past 180 s, tied 0-0 -> overtime
    assert not eng.done
    assert eng.overtime
    eng.elixir[:] = 0.0
    run_ticks(eng, 28)
    assert abs(eng.elixir[0] - 2.0) < 0.01
    run_ticks(eng, 2400 - 1838)  # into the last minute (t >= 240)
    eng.elixir[:] = 0.0
    run_ticks(eng, 28)
    assert abs(eng.elixir[0] - 3.0) < 0.01


# --- hand / cycle ---------------------------------------------------------

def test_initial_hand_is_first_four_of_deck_when_shuffle_disabled():
    eng = make_engine()
    deck = cards.DECK_HOG_CYCLE
    assert list(eng.hand[0]) == deck[:4]
    assert eng.next_card[0] == deck[4]


def test_play_refills_the_played_slot_in_place():
    # Real CR refills the played slot in place; the other three hand
    # positions do not move (README §5, card-cycle bug).
    eng = make_engine()
    deck = cards.DECK_HOG_CYCLE
    eng.elixir[0] = 10.0
    assert eng.play(0, 1, 4.5, 8.0)
    assert list(eng.hand[0]) == [deck[0], deck[4], deck[2], deck[3]]
    assert eng.next_card[0] == deck[5]


def test_played_card_returns_after_four_intervening_plays():
    eng = make_engine()
    deck = cards.DECK_HOG_CYCLE
    for _ in range(5):
        eng.elixir[0] = 10.0
        eng.deal_t[:] = 0.0  # F2: skip the deal wait, cycle logic under test
        assert eng.play(0, 1, 4.5, 8.0)
    assert eng.hand[0][1] == deck[1]


def test_play_fails_without_elixir():
    eng = make_engine()
    eng.elixir[0] = 0.0
    assert not eng.play(0, 1, 4.5, 8.0)
    assert list(eng.hand[0]) == cards.DECK_HOG_CYCLE[:4]


# --- match frame ----------------------------------------------------------

def test_noop_match_is_a_full_hp_draw_at_300s():
    eng = make_engine()
    run_ticks(eng, 3005)
    assert eng.done
    assert eng.winner == -1
    assert eng.crowns == [0, 0]
    assert np.all(eng.hp[:6] == eng.max_hp[:6])
    assert abs(eng.t - 300.0) < 0.2


def test_towers_have_documented_hp():
    eng = make_engine()
    # slots 0-5 are towers and are never reused: k0, pL0, pR0, k1, pL1, pR1
    assert eng.hp[0] == 4824 and eng.hp[3] == 4824
    for i in (1, 2, 4, 5):
        assert eng.hp[i] == 3052
