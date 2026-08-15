# Duel-harness reference vectors (L11, Aug 2026) — for tests/test_duels.py

Computed 2026-08-15 from cards.py stats + community lore cross-check.
The full hits-to-kill matrix is pure arithmetic — regenerate from
cards.py when writing the tests (n = ceil(hp/dmg), TTK = (n-1)*hitspeed).
Below: the lore-anchored vectors that are NOT derivable from stats alone.

## Canonical duels (toe-to-toe unless noted)
- Mini PEKKA one-shots Musketeer (755 > 721) — famous breakpoint.
- Mini PEKKA beats Knight (3 swings/3.2s), survives ~827.
- Mini PEKKA beats Valkyrie (~635 left), beats Hog (~799 left).
- Valkyrie one-swing clears a whole Skeletons or Goblins pack (splash).
- Valkyrie CANNOT touch Minions (ground-only splash).
- Musketeer beats Baby Dragon: toe-to-toe only ~49hp left (thin — test
  the ranged case: with 2 free shots ~385 left).
- Musketeer vs Mega Minion: TICK-ORDER COIN FLIP toe-to-toe — do not
  assert a winner until F4 first-hit delays land (then Musk wins via
  range + faster first hit). BAND-TEST.
- Mega Minion beats Baby Dragon (~333 left).
- Skeleton pack (surround, no tower) loses to Mini PEKKA; MP takes ~490.
- Barbarians shred Giant (~7s), >=4 barbs survive.
- Bomber alone LOSES to Barbarians (contact volley kills it); wins with
  tower support.
- Lone Giant vs Princess Tower: within ONE SWING of either outcome
  (margin ~16hp over ~28s) — BAND-TEST: tower dead or <=350hp, Giant
  dies, 27-30s.
- Lone Hog vs undefended tower: ~5 swings ≈ 1585 damage before dying.
- Hog vs tower + center Cannon: 0-2 tower swings, Cannon usually dies.

## Spell breakpoints (exact at current stats)
- Zap 192: kills Skeletons, Spear Gobs; Goblins SURVIVE at 10hp
  (post-2018 classic), Minions survive 38, Ice Spirit 23.
- Arrows 366: kills everything <=304 (incl. Archers, Bomber, Minions);
  Barbarians survive at ~350 (716hp x5? — per-unit 716: NOT killed),
  Musketeer survives 355.
- Fireball 688: Musketeer survives at 33 (famous), Barbarians at 28
  (716-688; was the famous 3hp sliver pre-Aug-2026 buff), kills
  Archers/Goblins/Minions/Ice Spirit/Spear Gobs/Bomber.
- Fireball+Zap 880: kills Musketeer, Barbarians, Mega Minion (837).
- Zap + 1 tower hit (301): kills Minions; Archers survive at 3.
- Crown chip: Fireball 172, Zap 48, Arrows 73 (x0.25/0.25/0.20).

## Elixir-trade anchors
- Skeletons(1)+tower fully counter Mini PEKKA(4): +3.
- Cannon(3)+tower vs Hog(4): +1, Hog gets 0-2 swings.
- Bomber(3)+tower vs Barbarians(5): +2.
- Fireball(4) vs Barbarians(5): +1 (leaves slivers).
- Anti-patterns: Zap vs Goblins (survive), Fireball vs lone Archers (-1).

NOTE (post-agent correction): Barbarians are 716hp since 4/8/2026 — the
agent's table used 691, so barb rows above are adjusted; re-verify the
"Fireball leaves barbs at 28" margin when writing tests.
