"""Card database. ALL card stats live here so a rebalance is a one-file edit.

Stats are approximate tournament-standard (level 11) values from community
wikis — verify against statsroyale before trusting a trained policy on the
live client (README §3.11).
"""

CARDS = {}
CARD_BY_NAME = {}
N_CARDS = 0

DECK_HOG_CYCLE = []
DECK_GIANT_BEATDOWN = []
