from crsim import cards


def test_card_pool_size_matches_contract():
    # N_SCALAR = 14 + 5*N_CARDS (4 hand one-hots + next card)
    assert cards.N_CARDS == 18
    assert len(cards.CARDS) == 18
    assert set(cards.CARDS.keys()) == set(range(18))


def test_decks_are_eight_cards_from_the_pool():
    for deck in (cards.DECK_HOG_CYCLE, cards.DECK_GIANT_BEATDOWN,
                 cards.DECK_GIANT_A3):
        assert len(deck) == 8
        assert len(set(deck)) == 8
        for cid in deck:
            assert cid in cards.CARDS


def test_hog_cycle_contains_its_archetype_cards():
    names = {cards.CARDS[cid].name for cid in cards.DECK_HOG_CYCLE}
    assert "Hog Rider" in names
    assert "Cannon" in names
    assert "Fireball" in names


def test_giant_beatdown_contains_its_archetype_cards():
    names = {cards.CARDS[cid].name for cid in cards.DECK_GIANT_BEATDOWN}
    assert "Giant" in names


def test_stats_are_sane():
    assert cards.CARDS, "card pool must not be empty"
    for card in cards.CARDS.values():
        assert 1 <= card.cost <= 10
        if card.ctype == cards.SPELL:
            assert card.radius > 0
            assert card.dmg > 0
        else:
            assert card.hp > 0
        if card.ctype == cards.TROOP:
            assert card.speed > 0
        if card.ctype == cards.BUILDING:
            assert card.lifetime > 0


def test_win_conditions_are_building_only():
    for name in ("Hog Rider", "Giant"):
        assert cards.CARD_BY_NAME[name].building_only
