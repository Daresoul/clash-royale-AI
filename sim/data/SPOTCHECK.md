# Spot-check audit — dump (Dec 2023) vs live game (checked 2026-08-15)

Backlog A4 ritual for every card in the 18-card pool + towers. Sources:
Clash Royale wiki current stat tables and per-card balance histories
(fandom, via browser; RoyaleAPI is bot-gated). cards.py carries the
CURRENT column; tests/test_cards_verified.py pins it.

## Balance changes since the dump that hit our pool

| Date | Card | Change |
|---|---|---|
| 3/1/2024 | Goblins | deploy 1.0 -> 1.2s (reverted 9/4/2025) |
| 17/6/2024 | Giant | range 1.6 -> 1.2 (dump already had 1.2; game-file range field ≠ displayed range pre-change) |
| 6/8/2024 | Arrows | crown 30% -> 25% |
| 8/1/2025 | Mini PEKKA | dmg +5% |
| 8/1/2025 | Baby Dragon | splash radius 1.2 -> 1.5 |
| 4/2/2025 | Musketeer | first-attack 0.8 -> 0.7s (B4 material) |
| 4/3/2025 | Arrows | radius 4.0 -> 3.5 |
| 4/3/2025 | Cannon | hitspeed 0.9 -> 1.0 (dump had 0.9) |
| 31/3/2025 | many | Q1 stat normalization, sub-1% (Musketeer 721/217, Giant, Hog, Valk, Fireball 688, MM dmg -> 312) |
| 31/3/2025 | Mini PEKKA | dmg -3.05% then +5% same day |
| 9/4/2025 | Goblins | deploy back to 1.0s; first-attack 0.4 -> 0.6s |
| 8/7/2025 | Ice Golem | hp +10% -> 1315 |
| 8/7/2025 | Ice Spirit | freeze 1.2 -> 1.1s (B2 material) |
| 8/7/2025 | Mini PEKKA | hp +5% |
| 4/8/2025 | Archers | dmg +5% -> 112 |
| 4/8/2025 | Minions | hp +16%, range 1.6 -> 2.5 (then hp -14% on 7/8) |
| 1/9/2025 | Minions | hitspeed 1.0 -> 1.1 |
| 6/10/2025 | Minions | dmg -9% -> 107 |
| 6/10/2025 | Skeletons | hitspeed 1.0 -> 1.1 |
| 6/10/2025 | Ice Golem | death slow -35% -> -30% (B2/B5 material) |
| 12/1/2026 | Mini PEKKA | hp -3% -> 1433 |
| 2/2/2026 | Giant | hp -3% -> 3968 |
| 2/2/2026 | Minions | hitspeed 1.1 -> 1.2 |
| 6/4/2026 | Cannon | dmg -5% -> 201 (DERIVED: wiki table stale at check; re-verify in-game) |
| 1/6/2026 | Fireball, Zap | crown 30% -> 25% |
| 1/6/2026 | Arrows | crown 25% -> 20% |
| 6/7/2026 | Baby Dragon | dmg +4% -> 168 |
| 4/8/2026 | Goblins | dmg +4% -> 125 |
| 4/8/2026 | Ice Spirit | hp -6% -> 215 |

December 2025 "Musketeer damage +50%" is the HERO variant, not the base
card. Evolution-only changes ignored (evolutions not modeled until B9).

## Dump defects found (do not trust these fields)

- **Tower `hitpoints_per_level` tables** follow the generic Common
  multiplier curve — NOT real tower scaling. Real L11: King 4824/109,
  Princess 3052/109 (wiki). Only the L1 bases (2400/1400) match reality.
- **Swarm counts** are absent (`summon_number` empty for Skeletons,
  Goblins, Minions; only Archers has 2). Hand table, wiki-verified:
  Skeletons 3, Goblins **4**, Minions 3, Archers 2.
- **Rounding**: the game FLOORS level scaling (base*mult//100), matching
  the dumps' own `*_per_level` tables; but Supercell's Q1-2025
  normalization re-based several cards, so wiki L11 values now beat
  dump-derived ones where they differ by 1.
- **Arrows wave count** (3) is not in the dumps.

## Deferred to B8 (edge-based ranges + bodies, atomically)

The dumps' melee ranges (0.5-0.8) and collision radii (~0.5 uniform) are
edge-based. Under center-based semantics they make melee unreachable
(Skeleton body 0.5 + Giant 0.75 = 1.25 min separation > 0.5 range).
cards.py keeps v1-pragmatic ranges/bodies until B8 converts both.

## Arena 0-3 expansion cards — wiki-verified L11 values (2026-08-15)

| Card | HP | Dmg | HS | Range | Speed | Count | Mechanics |
|---|---|---|---|---|---|---|---|
| Spear Goblins | 133 | 81 | **1.6** (4/8/2026) | 5.0 | 120 | x3 | plain ranged, first-hit 0.5 |
| Barbarians | **716** (4/8/2026 +4%; wiki table lagged the notes) | 191 | **1.4** (2/3/2026) | melee | 60 | x5 | plain melee, star-of-5 formation |
| Bomber | 304 | 225 | 1.8 | 4.5 | 60 | x1 | splash 1.5, ground-only (targeting AND aoe), no min range |
| Goblin Hut | **1180** (24/10/2025 -4%) | — | — | — | — | — | **REACTIVE since May 2025**: dormant, 6-tile gate, 1 SpearGob/2.2s only while enemy in radius; decays while dormant; 30s life; death spawn 1 |
| Goblin Cage | 780 | — | — | — | — | — | 20s life, no attack; death -> Goblin Brawler 1080hp/337dmg/1.1s/Fast/ground-only/mass 2/deploy 0.5 |
| Tombstone | 529 | — | — | — | — | — | 2x Skeleton / **3.5s RESOLVED** (the 4s infobox is the HERO Tombstone variant), 30s life, death 4x Skeleton |
| Battle Ram | 967 | 286 (charged slam 573) | KAMIKAZE (one slam, breaks) | melee | 60->120 after **3.0 tiles** (wiki 3.5 is pre-2023) | x1 | bldg-only; stun/knockback resets charge, slow doesn't; death 2x Barbarian (0.6t apart, 1.0s deploy) |

Corrections applied to shipped cards from this sweep:
- **Ice Golem death slow duration = 2.0s** (wiki infobox: radius 2,
  -30%, 2 sec) — dump buff_time 1500 was stale; cards.py updated.
- Ice Golem nova radius 2.0, damage 84, -30% all confirmed.
- Zap stun 0.5s, Ice Spirit freeze 1.1s / splash 1.5 / range 2.5 / hits
  air: all confirmed by infoboxes.

## Open items

- Cannon dmg 201 is derived (212 x 0.95); confirm in-game.
- Ice Spirit is a stat-proxy (hitspeed 2.5 single-attacker) until B2
  models jump+freeze(1.1s)+die.
- First-attack delays recorded for B4: Knight 0.7 (wiki 0.5?), Musketeer
  0.2 data vs 0.7 wiki first-hit — semantics differ (load vs first-hit);
  resolve in B4.
