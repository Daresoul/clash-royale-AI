# Clash Royale RL Agent — Project Context

> This file is the cold-start context for anyone (human or agent) picking this
> project up. It records **what has been decided and why**, **what has been
> measured**, and **what is still open**. Its main job is to stop settled
> questions from being re-litigated and stop measured numbers from being
> re-guessed.

---

## 1. Goal

Train a reinforcement-learning agent to play Clash Royale, and deploy it against
the live game client, which we do not control and cannot instrument.

Three layers, developed largely independently:

| Layer | Purpose | Status |
|---|---|---|
| **Simulator** | Fast headless CR mechanics for self-play training | Rebuilt in `sim/`, 56 tests green, benchmarked on M1 Pro |
| **Policy** | Network + training loop | Network built in the original sandbox only — not yet in this repo; training loop not started |
| **Perception** | Screen → structured state on the real client | Not started; design settled |

This is a monorepo: `sim/` (the simulator package, exists), `training/`
(policy + PPO loop, future), `perception/` (capture + detector + game loop,
future). The original sandbox implementation was never exported; `sim/` is a
from-scratch rebuild against this document (2026-08-10), TDD, with the
validated invariants reproduced and the measured numbers re-taken on real
hardware (§4.3, §5).

The layers connect through **one contract**: the observation tensor. The policy
never knows whether its input came from the simulator or from a screenshot.
Getting that contract right is the whole sim-to-real strategy.

**Build order** (settled — see §3.12): sim → training → perception, as a
*dependency* order. As a *schedule*, perception is built during the first
training run, not strictly after it.

---

## 2. Why the architecture looks like this

This section is longer than it strictly needs to be, because every unusual
choice downstream follows from one constraint. If you understand this section
you will not be tempted to "simplify" things that look over-engineered.

### 2.1 The binding constraint is sample count, not compute

Modern RL on a game this complex needs on the order of 10^5–10^6 episodes. The
real Clash Royale client yields roughly **20 matches per hour per instance**,
gated by matchmaking queues, with no reset function and no fast-forward. Even
with flawless perception and a perfect action interface, training against the
live client is decades of wall-clock time. It is not a tuning problem; it is off
by four to five orders of magnitude.

Everything else in this project is a consequence of that number.

### 2.2 Consequence: a simulator, not the real game

Since the real client cannot supply the samples, we write the mechanics
ourselves and self-play at high speed. CR mechanics are well documented by the
community (unit stats, targeting rules, hitspeeds, elixir rates, tower
behaviour), so a serviceable simulator is weeks of work rather than years.

The real client's role shrinks to **deployment and evaluation only**. It is not
in the training loop.

### 2.3 Consequence: structured state, not pixels

A natural instinct is to feed the agent screenshots, as DQN did on Atari. That
worked on Atari because the emulator *is* a renderer — pixels were the cheapest
observation available, produced for free at thousands of frames per second.

Here the situation is inverted. Our simulator's entire speed advantage comes
from **not rendering**. Requiring pixels would mean building a
Clash-Royale-quality renderer inside the training loop, which would:

- destroy the throughput that justifies having a simulator at all, and
- change the transfer problem from *"did I model the mechanics correctly?"* to
  *"does my renderer look like Clash Royale?"* — which then includes sprite
  animations, spell particles, arena skins, tower skins, evolution glows,
  emotes, and UI overlays. That is a strictly worse problem to own and it is not
  the problem we care about.

So perception emits structured state, and the sim-to-real gap is localised in
one component that can be **measured in isolation against ground truth** —
something that is impossible with an end-to-end pixel model.

Note also that this matches what every headline result in complex games actually
did. OpenAI Five used the Dota bot API. AlphaStar used SC2LE's structured unit
lists plus spatial feature layers (PySC2 exposes an RGB interface; they did not
use it). Gran Turismo Sophy read car and track state. Pixel-based agents cluster
into benchmarks where pixels are the *thesis* (Atari, Procgen) and cases where
pixels were genuinely forced because the training data was video (OpenAI's VPT
on Minecraft) or because no API existed across many titles (DeepMind's SIMA).

Our spatial observation format is structurally the same idea as AlphaStar's
feature layers: a grid where each channel holds a structured quantity per cell.

### 2.4 Consequence: batch across environments, not just across cores

Profiling the single-environment engine showed it spends **almost all of its
time on numpy call overhead, not arithmetic**. Each tick touches ~30 entities,
and at that size a numpy call costs more than the work it does.

That finding determines the optimisation strategy. Multiprocessing across 8
cores buys ~8x. Batching B environments into shared arrays makes each numpy call
do B times the work for the same fixed overhead, which is worth far more. The
two compose, so do batching first.

This is why `batch.py` exists alongside `engine.py`, and why its arrays are
**column-major** `(NCOL, B, E)` rather than the more obvious `(B, E, NCOL)`:
that layout makes `e[HP]` a contiguous `(B, E)` array, which is what allows
in-place scatter-add (`np.add.at` on a reshaped view) to work without copying.

### 2.5 Consequence: keep the reference implementation

`engine.py` (single match, readable) is intentionally retained even though
`batch.py` is what training will use. It is the oracle. The batched engine is
validated against it, and that validation has already caught two real bugs
(see §5). Do not delete `engine.py` to "reduce duplication."

---

## 3. Settled decisions — do not re-litigate

Each of these was decided for a specific reason. If you want to reverse one,
the reason is what you need to argue with.

### 3.1 Self-play, not learning from battle logs

The official Supercell API (`developer.clashroyale.com`) returns decks, crowns,
trophies and timestamps. It **never returns the action sequence** — no "at
t=12.3s, Hog Rider at tile (14,17)." Without state-action pairs there is no
imitation learning and no offline RL. Logs are useful for deck priors and meta
distribution, nothing more.

*Caveat worth knowing:* trajectories can be reconstructed by running a
perception stack over match **video**, and a public dataset doing this exists
(see §10). That makes offline RL possible via the VPT route. It caps you near
demonstrator level and is deck-specific, so self-play stays primary — but it is
a legitimate way to initialise or sanity-check a policy. The same dataset also
serves as a **sim-fidelity oracle** (§6.4).

### 3.2 Action space is `(hand slot, grid cell)`, not `(card, grid cell)`

This is the single most important design decision in the policy interface.

You only ever hold four cards. Indexing the action by **hand slot** rather than
card identity means the action space does not grow when the card pool expands
from 8 cards to all ~120. Only the observation grows (the hand one-hots).

Current action space: `1 + 4 * 9 * 16 = 577`. It stays 577 at coarse
resolution; a full-resolution grid (§3.10) makes it `1 + 4 * 18 * 32 = 2305`.
Neither grows with the card pool.

### 3.3 Spatial action head, not a flat softmax

577 outputs is small — ImageNet does 1000, language models do 100,000+ in real
time. "The output layer is too big" is not a real constraint here.

But a *dense* layer over the flattened feature map is still the wrong design,
for a different reason: it treats neighbouring cells as unrelated classes and
throws away spatial structure. A 1x1 conv emitting one channel per hand slot
keeps the grid intact and is translation-aware.

Measured difference (see §4.3): **325 parameters vs 5,318,209** for the same
job. Same trunk either way.

If further refinement is ever wanted, the action can be factorised
autoregressively — `P(slot)` then `P(cell | slot)`, as AlphaStar does for spatial
arguments. At 577 actions this is an optimisation, not a requirement, and it
should not be attempted before a flat-sampled spatial head is working.

### 3.4 The policy outputs a distribution and we sample from it

Not an argmax. Sampling gives exploration during training and varied,
non-exploitable play at deployment. `greedy=True` exists in `policy.act()` as a
debugging tool only.

### 3.5 Illegal actions are masked, not learned

`env.action_mask(side)` returns a boolean mask; the policy applies `-1e9` to
illegal logits before the softmax. The network never spends capacity learning
that you cannot deploy across the river. Verified: 2000 samples from a masked
distribution produced **zero** illegal actions.

### 3.6 Perception: fixed-geometry CV for scalars, learned model for units

- **OpenCV / fixed crops** for elixir, hand cards, tower HP bars, match timer.
  Deterministic, debuggable, no labels, no GPU. Do not train a model to read a
  progress bar.
- **Learned detector** for units on the field. Template matching dies on
  animation frames (unit × walk/attack/death × facing), occlusion inside clumps,
  and spell/particle overlay — and those co-occur exactly when placement
  precision matters most.

Read tower HP as **bar fill fraction**, not OCR. It is more robust and the
observation wants a fraction anyway.

### 3.7 Do not train the unit detector from scratch — and the problem is small

An MIT-licensed dataset of sprite cut-outs plus a synthetic-composite generator
plus pretrained YOLOv8 weights already exist (§10). Use them.

Synthetic compositing works unusually well for this problem: the game itself is
compositing sprites onto a fixed background, so a synthetic frame is produced by
*the same process* as a real one. The lighting/shadow/perspective mismatch that
normally limits cut-and-paste on natural images does not exist here.

**Our detection problem is much smaller than KataCR's.** They needed ~150
classes (every unit in the game) and had to split across multiple detectors by
sprite-size band. The curriculum locks a fixed 8-card mirror deck first (§8),
so at deployment we need roughly **16–20 classes**: both sides' units for one
deck, towers, and a handful of spell effects. A single small detector over ~20
known classes on a fixed background is a far easier problem — higher accuracy,
faster inference, less training data. Their multi-detector complexity is
inherited only when the card pool expands, which is deliberately last.

The path, in order of increasing effort:
1. Try KataCR's released weights as-is (zero training).
2. If accuracy on our deck's classes disappoints, retrain a small YOLO on their
   synthetic generator **restricted to our classes**.
3. Validate on the Roboflow real-frame set (§10) as held-out real data.

Whatever detector results, its **measured error profile** is what gets injected
into training run 2 (§3.12) — the detector and the sim meet there, not at
deployment.

### 3.8 Screen capture — not memory reading, not packet interception

There are three ways to get state out of a game you do not control. Two were
evaluated and rejected; this is recorded because they are the obvious things to
suggest and the reasons are not obvious.

**Memory reading** would give clean, exact state for free — no CV, no detector,
no error profile. Rejected because it requires root or process injection against
Supercell's anti-cheat, the struct offsets break on every patch (so you are
re-reversing the memory layout continuously, not once), and it carries a
near-certain account ban.

**Packet interception** was rejected because the protocol is encrypted with
certificate pinning, and — more fundamentally — the game is *server-authoritative*.
You would be doing significant work to obtain data that is already rendered on
screen in front of you.

**Screen capture** is therefore not a shortcut or a fallback. For a closed
client, constructing the interface yourself is the standard and correct answer;
it is the same interface Blizzard handed DeepMind as SC2LE, except we build it.

### 3.9 Minimum-viable collision goes in *before* any training run we keep

Previously deferred (old §7.3); upgraded to required. The reason is not
fidelity in the abstract — it is that **RL policies ruthlessly exploit what the
sim gets wrong** (§6.2). With no collision, the policy can stack five units on
one tile into an impossible deathball; if that wins in sim, the policy *will*
converge on it, and the strategy is pure fiction on the real client.

Minimum viable = soft radial separation among ground units with mass weighting
from `cards.py` (heavier displaces lighter, air exempt), or at the very least a
per-cell occupancy cap. Full push physics can come later.

Implementation notes (from feasibility analysis):
- ~100–200 lines per engine. O(n²) is trivial at ~30 live entities; in the
  batched layout it is a broadcasted `(B, 64, 64)` distance computation. Expect
  roughly **2–4× per-tick cost** in the batched engine — priced against the
  batched throughput number (§11 step 1).
- **Both engines must use the same simultaneous (Jacobi-style) resolution**:
  compute all displacements from pre-tick positions, then apply. Sequential
  pair-by-pair in `engine.py` vs simultaneous in `batch.py` diverges
  immediately and kills the agreement test. Same class of bug as the
  slot-allocation one §5 already caught — pick the convention first, implement
  it twice identically.
- Collision couples every unit's position to every other's, so the bit-exact
  agreement window will shrink. Holding the 500-tick bar should remain
  achievable with the simultaneous scheme.
- The physics constants cannot be verified on paper (community wikis give
  approximate radii/mass classes only). Implement behind a config flag now,
  tune later against replay divergence (§6.4).

### 3.10 Grid resolution: config switch now, train coarse first

(Resolves old §7.2.) The engine already runs continuous coordinates
internally; the grid is purely the action/observation discretisation, so the
switch is nearly free (~325 head params either way) and nothing should
hard-code 144 cells.

Train at coarse 9×16 first, for two reasons:
1. **Exploration/credit assignment**, not parameter count: 2,305 actions is
   architecturally free, but each specific placement gets 4× less data early
   on. The conv head's translation-awareness blunts this a lot, but coherent
   play still arrives later.
2. **Tile precision has nothing to push against yet.** Most of what makes
   tile-exact placement valuable (building pulls, tank screening,
   body-blocking) runs through collision. Precision without those mechanics is
   precision against fake geometry. **Tile precision and collision fidelity
   should land together.**

Softly held: if batched throughput comes back huge, trying full resolution from
the start costs one training run.

### 3.11 Domain-randomise mechanics parameters during training

CR interactions are **threshold-based**: whether a spell one-shots a unit,
whether a Musketeer kills a Hog before it reaches the tower. A few percent of
HP error flips those breakpoints, and the policy learns spell values and
defensive commitments that are simply wrong.

Two-part mitigation:
1. **Verify card stats** against statsroyale / the wiki before any run we keep
   (a day of grunt work; not optional).
2. **Jitter stats, speeds, and timings a few percent per episode** — the
   standard sim-to-real domain-randomisation result. The policy learns
   "Fireball *usually* nearly kills a Musketeer" instead of memorising a false
   breakpoint; wrong constants become robustness instead of exploits. A few
   lines in `cards.py` loading. This is the mechanics-level twin of the
   perception-noise injection in §11.

### 3.12 Two training runs are inherent to the plan

The deployable policy must be trained on *degraded* observations — the
detector's real error profile plus real observation delay injected into the sim.
That error profile cannot be known until perception exists. So:

- **Run 1** — clean state. Validates the training loop, produces a policy that
  plays coherently, becomes a league seed. Partly a plumbing shakedown; its
  fidelity shortcuts are acceptable.
- **Run 2** — perception-shaped noise + measured delay. The one that ships.

Perception is built **during** run 1, not after it: training runs are
unattended machine time, the layers are independent by design, and run 2's
input (the error profile) is exactly what the perception groundwork produces.
Budgeting only one run means either deploying a clean-state policy that
underperforms, or discovering the retrain at the worst time.

The one perception concern that cannot wait: the **timing model** (§7.1) must
be in the env before any run we keep — a policy trained with instant reflexes
and redeployed with ~300 ms of latency loses the reactions it learned.

---

## 4. What exists now

### 4.1 File map

```
sim/                  the simulator package (numpy only)
  crsim/
    cards.py        Card database, 16-card pool. Approximate tournament-standard
                    (level 11) stats. ALL stats live here so a rebalance is a
                    one-file edit. Two archetype decks (hog cycle, giant beatdown).
    engine.py       Single-match reference engine. Readable. The oracle.
    batch.py        Batched engine, B matches in lockstep, (NCOL, B, E) layout.
                    What training should use.
    env.py          Gym-style wrapper: observation encoding, action decode,
                    action masking, reward shaping. Perspective-flips the board
                    for side 1 so both players always see themselves at the
                    bottom (without this, self-play learns the game twice).
    batch_env.py    Batched training env over batch.py: vectorised obs/masks/
                    rewards + auto-reset (finished matches are reinitialised in
                    place so all B slots stay hot). Validated against env.py
                    the same way batch.py is validated against engine.py.
                    THE interface training rollouts consume.
    bots.py         RandomBot, ScriptedBot (single-env baselines).
    batch_bots.py   BatchRandomBot, BatchScriptedBot (vectorised ports).
  tests/
    test_agreement.py   Validates batch.py against engine.py. Run this after ANY
                        mechanics change to either engine. Also a pytest module.
    test_*.py           Unit tests: cards, engine core, combat, bots, env, bench.
  benchmark.py      Throughput measurement, separates engine cost from obs cost.
training/             future: policy (conv trunk + spatial head), PPO + league.
                      policy.py from the sandbox build was never exported and
                      must be rebuilt here (sizing numbers in §4.3 are its spec).
perception/           future: capture_bench.py, CV scalars, detector, homography.
```

Planned but not yet written: the duel harness (§6.4), the rollout visualiser
(§6.4), the PPO loop.

### 4.2 Key constants

| Constant | Value | Notes |
|---|---|---|
| `TPS` | 10 | Real game is 60. 10 Hz is enough fidelity (hitspeeds 0.8–1.8s, speeds 0.75–2.0 tiles/s) and 6x cheaper. |
| `action_every` | 0.2 s | Agent decision rate = 5 Hz. **Likely needs changing — see §7.1.** |
| `GRID_W, GRID_H` | 9, 16 | 2x2 tiles per cell. Arena is 18x32 tiles. To become a config switch (§3.10). |
| `N_SPATIAL` | 11 | Observation channels |
| `N_SCALAR` | 94 | elixir, rates, time, 4 hand one-hots, next card, 6 tower HP, crowns, overtime flag |
| `N_ACTIONS` | 577 | `1 + 4 * 9 * 16` (2305 at full resolution) |
| `MAX_ENTITIES` / `MAX_E` | 64 | Slots 0–5 are towers and are never reused |
| `RETARGET_PERIOD` | 0.3 s | Scan cadence only. Since B0.5 targeting is STICKY: locks break on target death/invalidity, not distance; defensive buildings also drop out-of-range targets; the fallback building march keeps scanning |
| Sight | per-card (5.5–9.5) | Aggro radius from game data (was a global 5.5 before A2) |
| Arena | 18 x 32 tiles | River at y=16, bridges at x=3.5 and x=14.5 |
| Towers | king 4824 HP, princess 3052 HP | Tournament level 11 (the old 4008/2534 were level-9 values). Side 0 at y≈2.5/6.5, side 1 at y≈29.5/25.5 |
| Elixir | 2.8 s each, cap 10, start 5 | Double at t=120; triple only in the LAST minute of overtime (t≥240) — the Nov-2019 rule |
| Match | 180 s regular + 120 s overtime | Tied at expiry → lowest ABSOLUTE tower HP loses (real tiebreaker rule; fractions stay for reward shaping only). Simultaneous king kills = 3-3 draw |
| Building decay | hp/lifetime per second | Buildings drain continuously once deployed (wiki "Hitpoints lost per second"), not a hard timer cutoff |
| Spell crown factor | per-spell (0.20–0.25) | `crown_factor` in cards.py; the old global 0.35 was wrong (Fireball/Zap 0.25, Arrows 0.20 after the June-2026 nerfs) |

Reward shaping (in `env.py`): potential-based on crown differential
(`W_CROWN=1.0`) plus tower-HP differential (`W_TOWER=0.5`), a small elixir-leak
penalty (`W_LEAK=0.002`), and a `±3.0` terminal. Potential-based shaping is used
deliberately so it does not change the optimal policy. Sparse win/loss alone is
too thin for ~900-step episodes.

### 4.3 Measured numbers — do not re-derive these

Simulator numbers measured **2026-08-10 on the M1 Pro laptop, single process,
Python 3.11 / numpy 2.4**, on the rebuilt `sim/` package. (The older sandbox
numbers died with the sandbox implementation.)

**Simulator throughput** (`python benchmark.py 20` in `sim/`):

```
raw engine (no obs, no actions)     13.2 match/s     3946x realtime
engine + scripted policy             3.1 match/s      610x realtime
full env (obs both sides + masks)    1.4 match/s      405x realtime
```

**Batched engine throughput** (`python benchmark.py --batched`, scripted-vs-
random batch bots driving every match):

```
batched engine + bots (B=64)        37.6 match/s     7440x realtime
batched engine + bots (B=256)       33.7 match/s     6668x realtime
batched engine + bots (B=1024)      30.3 match/s     6010x realtime
```

**Training-rollout throughput** (`python benchmark.py --rollout`: full
`BatchCREnv` loop — obs + masks both sides every step, random mask-legal
actions, auto-reset):

```
rollout env, B=64      10.5 match/s   3150x realtime   328 env-steps/s   42k obs/s
rollout env, B=256      8.5 match/s   2530x realtime    66 env-steps/s   34k obs/s
```

Read of these numbers:
- **The true training budget is ~10.5 match/s per process** (the engine's
  37.6 minus obs/mask encoding, ~72% of the rollout loop). ~8 workers ⇒
  ~84 match/s ⇒ 10^6 matches ≈ 1.4 days. The policy must consume ~42k obs/s
  per process to keep up — trivial on a GPU, impossible on CPU (§7.6 note).
- **B=64 is the sweet spot on this machine** — throughput *falls* with larger
  B (memory-bandwidth bound, single core). Scale by running ~8 worker
  processes at B=64, not by raising B: ~300 match/s ⇒ **10^6 matches in
  roughly 1.5 days** on this laptop. The training budget is real. This also
  prices the 2–4× collision slowdown (§3.9) as affordable.
- Batched is ~27x the single full env. Target selection was the hot spot
  (67% of tick time as a full (B, 64, 64) pairwise matrix); windowing it to
  the highest live slot and using direct fancy-index gathers doubled
  throughput. The remaining profile is flat — further gains need
  restructuring, not tweaks.
- The single-env `CREnv` obs/mask path is loop-based Python and slow
  (1.4 match/s); it is the readable reference. Training rollouts must go
  through the batched engine (a batched obs encoder is `training/` work).

**Policy network** — numbers from the original sandbox build of `policy.py`,
kept as the spec for the `training/` rebuild (the code itself was never
exported; **do not treat these as measured on this repo**):

```
action space          : 577
obs                   : spatial 11x16x9 + 94 scalars
shared trunk          :    317,313 params
spatial head (conv1x1):        325 params
flat head (dense)     :  5,318,209 params
TOTAL spatial-head net:    317,638 params
```

**Policy latency**, 1 CPU thread:

```
batch 1  (deployment)      2.60 ms/fwd        384 obs/s
batch 256 (training)     281.22 ms/fwd        910 obs/s
```

2.6 ms on one CPU thread means the decision network is effectively free on a
modern GPU. Perception will be ~100% of the deployment latency budget.

**Sampling behaviour** (sandbox policy build, same caveat as above):

```
361 of 577 actions legal at that step
301 distinct actions sampled
entropy 5.49 nats (uniform over 361 legal = 5.89)
illegal actions sampled: 0
```

**Baseline sanity checks** (rebuilt sim, enforced by `tests/`):

```
ScriptedBot vs RandomBot (mirror deck)   64 - 0     ordering is correct
no-op vs no-op                           draw at 300s, full tower HP
mask <-> engine acceptance               identical for all 577 actions
```

`ScriptedBot` beating `RandomBot` 64–0 matters: a fresh policy gets almost no
reward gradient from random-vs-random, so `ScriptedBot` is the bootstrap
opponent. It got there by spell-chipping the weakest enemy tower near the
elixir cap (gate 6.0); without that it only won ~70% — RandomBot's stray
fireballs won HP tie-breaks at timeout. An earlier 20-match check had passed
19/20 on seed luck; the test now runs 64 matches with a ≥60 bar. Bot changes
must land in bots.py and batch_bots.py together (statistical equivalence
depends on the ports staying identical).

**ScriptedBot v2** (2026-08-14): seeded randomness so a policy cannot exploit
a fully deterministic teacher — placement jitter (±1 tile), 20% lane
switches, attack threshold drawn per decision from [7.0, 9.5], 70%
probabilistic spell chip — plus air-aware defense (cheapest targets-air
troop vs flyers, no building vs air) and a cheap support card behind the win
condition. Measurably stronger (kills RandomBot in 182s vs v1's 198s).
Deterministic given (seed, opponent), so all tests stay reproducible.

**Action mask coverage** (verified empirically, re-verified on the rebuild):

```
                       START          AFTER enemy left princess tower falls
Cannon (troop)         72/144 cells   92/144 cells  (opponent's left half opens)
Fireball (spell)      144/144 cells  144/144 cells  (whole arena from t=0)
```

So spells reach the entire board immediately, troops get the extended zone
behind a fallen enemy princess tower, and the policy never has to *learn* the
rule. It does have to learn to *exploit* the opening, which happens naturally
because matches run to completion.

---

## 5. Validated invariants

`tests/test_agreement.py` is the most important test in the repo. **Run it after
any mechanics change to either engine.**

It does two things, because bit-exactness across a full match is not achievable
here — the sim is chaotic, and float accumulation order in `np.add.at` differs
between the two implementations, so one tick's difference in one unit's death
shifts slot allocation and the games separate completely.

1. **Exact state agreement over the opening ticks** under a deterministic action
   schedule with deck shuffling disabled. The rebuild achieves **1500 ticks
   (150.0 seconds) — the entire test window** — of bit-exact agreement across
   entity positions, HP, cooldowns, deploy timers, retarget timers, targets,
   elixir, crowns and both hands. Threshold to pass is 500 ticks.
   What makes this possible (conventions shared by both engines): float32
   everywhere with identical expression shapes; **Jacobi (simultaneous)
   movement** — steps computed from the pre-tick snapshot then applied;
   damage accumulated in ascending entity-index order (`np.add.at` duplicate
   semantics = the reference loop); argmin first-index tie-breaks; lowest-free
   non-tower slot allocation. The batched engine may window pairwise work to
   the highest live slot — that is exact, dead trailing slots can never win.
2. **Statistical equivalence** over 128 matches per engine (scripted vs
   random; the matchup is currently degenerate at 128-0 — see the §5 note on
   diversifying it when collision lands):

```
                      single   batched    diff
side-0 win rate        1.000     1.000   0.000  ok
side-1 win rate        0.000     0.000   0.000  ok
draw rate              0.000     0.000   0.000  ok
mean crowns s0         1.000     1.000   0.000  ok
mean crowns s1         0.000     0.000   0.000  ok
mean duration (s)    198.051   198.329   0.278  ok
```

Because the scripted bot now wins every match, this distribution has little
discriminating power beyond durations/crowns; when collision lands, add a
random-vs-random comparison (richer outcome spread, exercises tie-breaks).

A third test is planned: the **duel harness** (§6.4), which validates the sim
against the *real game* rather than against itself.

### Bugs this test already caught

(Found in the original implementation. The 2026-08-10 rebuild encoded all
three as conventions from the start — and passed exact agreement on the first
run because of it. This list is why.)

- **Card cycle permutation.** The batched engine was shifting the whole hand
  left on play. Real CR refills the *played slot in place* and sends the played
  card to the back of the 8-card cycle; the other three hand positions do not
  move. This silently desynchronises which cards the policy thinks it holds.
  Fixed in `batch.py`'s `CYCLE_PERM`, which is written out explicitly for this
  reason.
- **Dead-target handling.** The two engines disagreed on whether a unit whose
  target died walks toward the corpse's stale coordinates or holds position.
  Both now hold position until the next retarget (≤0.3 s).
- **Entity slot allocation.** Aligned `MAX_ENTITIES` (128 → 64) and made both
  allocators pick the lowest free non-tower slot, because entity index is the
  tie-break for `argmin` in targeting — a different slot policy produces a
  different (still valid, but non-comparable) game.

### Bugs the agreement test CANNOT catch — the symmetry invariant

The agreement test validates the engines against *each other*; a bug both
share is invisible to it. Discovered the hard way (2026-08-14): **southbound
ground units froze forever at exactly y=16.0 mid-bridge** — the crossing
waypoint aimed at the river line itself, and the `y < 16` side-classifier
put a unit at 16.0 on the north side, so side-1 units "still needed to
cross" from their own position. Net effect: **all side-1 ground offense was
silently disabled**, in both engines, through every training run — it
surfaced only when identical policies played each other 32-0 by seat.
Fix: the bridge waypoint aims half a tile INTO the destination side.

`tests/test_symmetry.py` now enforces the invariant class: identical
observations from the symmetric start, mirror-exact action roundtrips, and
statistically side-balanced random play. **Any mechanics change must keep
these green alongside the agreement test** — one-directional unit tests are
not enough; every directional mechanic needs its mirror exercised.

---

## 6. Sim fidelity: gaps, transfer criteria, and how fidelity is measured

### 6.1 Known gaps

These are deliberate and documented in `batch.py`'s module docstring, in rough
order of concern:

1. ~~No unit pushing / collision.~~ **Collision v1 SHIPPED 2026-08-15**:
   mass-weighted soft radial separation among ground troops (per-card `body`
   radii in cards.py, mass = max HP, river guard, deterministic stacked-pair
   tie-break, bit-exact across engines via IEEE zero-padded sums). Cost: 36%
   of batched throughput (37.6 -> 24.0 match/s @ B=64) — as priced.
   Remaining in v2: bodies for buildings/towers + edge-based attack ranges
   (they arrive together — center-based ranges break if towers get bodies).
2. **Waypoint pathing, not grid pathing.** Ground units route to the nearest
   bridge if they need to cross, then go straight to target. They will not path
   around buildings. (~a week to fix properly; the most annoying remaining item.)
3. ~~No stun/slow/knockback.~~ **Stun/freeze SHIPPED 2026-08-15 (B2)**:
   per-entity stun timers; Zap stuns 0.5s, Ice Spirit is a real kamikaze
   (jump-range 2.5, hits air, 1.5 splash, 1.1s freeze, dies on attack).
   Conventions: stun = full stop, cooldowns keep ticking, locks persist,
   timers clamp at 0, attack gates read the pass-start stun snapshot
   (Jacobi, like movement). Still missing: slow effects (with B5) and
   knockback (B3).
4. **No spawner or charge mechanics.** A couple of days.
5. ~~Card stats are approximate level-11 values.~~ **VERIFIED 2026-08-15
   (A2+A4)**: cards.py regenerated from the game-data dumps and spot-checked
   against current wiki tables + balance history through Aug 2026
   (`sim/data/SPOTCHECK.md`, pinned by `tests/test_cards_verified.py`).
   Towers now tournament level 11 (4824/3052). Remaining stat caveats:
   Cannon damage 201 is derived (wiki table was stale), and attack
   ranges/body radii stay v1-pragmatic until B8 converts both to
   edge-based semantics together. Domain randomisation (§3.11) still
   applies at training time.
6. **No observation delay modelling.** See §7.1. Must precede any run we keep
   (§3.12).

Closing the full list is roughly **2–4 weeks** of sim work, with collision
carrying almost all of the throughput cost and pathing almost all of the
implementation pain. Not all of it is needed before run 1.

### 6.2 What "good enough" means — exploitability, not accuracy

The sim does not need to be accurate everywhere; it needs to be accurate **in
the dimensions the policy's decisions flow through**. An RL policy learns the
exact game it is given, including the bugs. Triage every inaccuracy into three
bins:

1. **Inaccuracies the policy exploits — fatal.** Impossible unit stacking, a
   spell that is secretly overpowered in sim. The policy builds its strategy
   *on* the error, and that strategy evaporates on the real client. Must fix.
2. **Inaccuracies the policy is robust to — harmless.** Movement speed off by
   5%, imperfect pathing curvature. The winning strategy does not change; the
   policy never notices. Domain randomisation (§3.11) deliberately moves errors
   from bin 1 into this bin.
3. **Missing mechanics that omit real skills — degrading, not breaking.** No
   stun means no Zap-timing; no pushing means naive defensive micro. The policy
   still plays a coherent game, with blind spots a good opponent punishes.

Definition: **the strategies that win in the sim must also be legal and winning
in the real game, and the sim must not reward strategies reality forbids.**

### 6.3 What must be right: the strategic skeleton

For the policy to be playing "Clash Royale" at all, the sim must get right:
elixir economy and rates, the card cycle, targeting rules, tower behaviour, and
the **interaction graph** — roughly who beats whom and at what elixir trade.

If those hold, the policy learns the real game's **macro layer** (elixir
advantage, lane pressure, counter-pushing, defend-vs-commit), and that layer
transfers, because it depends on the economy and the counter-table, not on
pixel-perfect physics. What degrades with fidelity is the **micro layer**:
exact placements, kiting, screening — only as good as the mechanics modeled.

This is the standard sim-to-real result from robotics: policies transfer from
simulators *known* to have wrong physics, provided the policy cannot over-fit
to the exact wrong values (§3.11) and the task-relevant structure is right.

**Expectation calibration.** Beating the in-game AI / mid-ladder is realistic
with the current design plus §3.9–§3.12. Top-ladder human parity is not, until
pushing, tile-precise placement, and stuns are in — high-level CR is
substantially *made of* those mechanics. That is fine; they are staged
additions, but nobody should expect the first trained policy to be that.

### 6.4 How fidelity is measured, cheapest first

Sim fidelity has no free oracle the way perception does (labeled frames), so we
build the measurements:

1. **Duel harness** (planned, add to `tests/`). Script 1v1 duels: spawn X vs Y
   in the sim, record who survives and with how much HP, compare against the
   community-documented interaction table (Musketeer kills Baby Dragon,
   Valkyrie clears a Skeleton Army, …). Automatable, runnable today, and it
   tests exactly the layer that must be right (§6.3). Passing the counter-table
   over the 8-card deck's pairwise matchups means the strategic layer the sim
   teaches is real.
2. **Rollout visualiser + human eyeball test** (planned). A dead-simple debug
   view of sim rollouts — matplotlib dots on the arena grid is plenty. This is
   *not* the renderer §2.3 warns against: it lives outside the training loop.
   A CR player watching ten matches of a trained policy spots degenerate or
   impossible play in minutes. Also wanted for debugging training anyway.
3. **Meta-principle probes.** Does the trained policy punish overcommitment,
   defend with positive elixir trades, counter-push? If sim-optimal play
   violates common CR knowledge, the sim is teaching the wrong game.
4. **Replay-divergence oracle.** Run the perception stack over real match video
   (the replay dataset, §10), seed the sim with the same board state and card
   plays, and measure divergence over the following seconds — who wins the
   bridge fight, how long the tower survives. Turns "is the sim faithful?" from
   a deploy-time surprise into a number, tells you *which* gap to close next
   with evidence, and doubles as real-frame exercise for the perception stack.
   Also the tuning signal for collision constants (§3.9).

---

## 7. Open questions

### 7.1 Action rate and observation delay are two different knobs

The env models **action rate** (`action_every`, currently 5 Hz). It does **not**
model **observation delay** — how stale the state you act on is.

Both need to match reality. The reference project (§10) reports ~120 ms decision
and ~240 ms perception fusion on an RTX 4060 laptop, i.e. roughly 3 decisions
per second, and shipped separate "with delay" and "no delay" policy variants —
which tells you this matters in practice.

The better fix than making perception faster is to **pipeline** it: start frame
N+1's perception while deciding on frame N. That converts latency into
throughput. The cost is acting on state that is one frame stale, which must then
be modelled in the sim or you will train a policy with reflexes it will not have
at deployment.

**Action item:** add an observation-delay buffer to `env.py` and set the action
rate from a real measurement, before spending GPU-days on training. Required
before any run we keep (§3.12).

### 7.2 Grid resolution — RESOLVED

Settled as §3.10: config switch now, train coarse first, full resolution lands
together with collision.

### 7.3 Collision / pushing — RESOLVED

Settled as §3.9: minimum-viable collision before any training run we keep;
full push physics staged later, tuned against replay divergence.

### 7.4 Perception latency — the levers, in rough order of payoff

Not yet exercised, but worth having written down before anyone starts
micro-optimising the wrong layer. None of these are disk I/O; nothing in this
pipeline should ever touch disk.

1. **Emulator instead of a phone.** Removes H.264 decode and the USB/wifi hop
   entirely; you capture a framebuffer instead. Probably the largest single win
   and it is free.
2. **One ML framework, not three.** The reference project runs JAX, PyTorch and
   PaddlePaddle in the same pipeline — separate runtimes, separate memory pools,
   no fused execution. Cross-framework dispatch overhead is likely a large chunk
   of their 240 ms.
3. **Drop OCR.** Template-match the timer against fixed digit crops instead of
   running a full detect-then-recognise OCR pipeline on it. PaddleOCR routinely
   costs 30–100 ms.
4. **Batch the detectors** into one forward pass rather than sequential calls.
5. **Keep the frame resident on the GPU** for the whole chain; one host→device
   transfer in, one small result transfer out. Pinned memory for the transfer.
6. **Shared memory instead of pickling** if perception stays split across
   processes. This is the one place where "keep it all in RAM" literally applies.
7. **Pipeline rather than accelerate** (§7.1) — often beats all of the above.

### 7.5 The observation encodes no unit identity

The 11 spatial channels describe a unit only as side x (ground/air/building)
x summed HP *fraction* — a full-HP Knight and a full-HP Skeleton both read
"1.0", absolute strength is invisible, co-located units sum (3 skeletons =
3.0), and the feedforward policy has no memory to track what it saw deployed.

Accepted for v1 because the mirror-deck curriculum (§8) shrinks the guessing
space (8 known cards; mass + air/ground + position is a usable fingerprint)
and because N_SPATIAL=11 keeps the perception contract small. It will bite
when the card pool expands — the right counter depends on *what* is attacking.

Upgrade path: identity channels (one plane per card type, or a per-cell
embedding — AlphaStar feature layers at full strength). Perception will
already have identities (the detector classifies ~20 classes; the current
format throws that away). NOTE: the obs format is a contract — changing it
touches env.py + batch_env.py + the network input + perception, and the
agreement/oracle tests, together.

### 7.6 Training algorithm details

PPO with a league is the default plan (§8) but the specifics — opponent pool
size, PFSP curve, entropy schedule, GAE parameters — are unchosen. This phase
is the research-flavoured part of the project: self-play RL is famously fiddly
(reward scale, entropy collapse, league drift into rock-paper-scissors), and it
is where estimates can quietly slip from weeks to months. The batched
throughput number decides how fast failed runs can be iterated through — one
more reason it is measurement number one.

---

## 8. Self-play curriculum

1. **Fixed mirror deck first.** One 8-card deck, both sides. Do not train across
   100+ cards until the policy can play eight competently. (This also shrinks
   the perception problem to ~20 classes — §3.7.)
2. **Bootstrap against `ScriptedBot`, not random.** Random-vs-random yields
   almost no reward gradient. `ScriptedBot` beats `RandomBot` 40–0, so it is a
   real signal floor. The first PPO loop needs no league — just this fixed
   opponent.
3. **Then league self-play** with an opponent pool: roughly 70% latest
   checkpoint, 30% sampled history. Pure latest-vs-latest cycles and collapses
   into rock-paper-scissors strategies. Run 1's final policy (§3.12) seeds the
   pool.
4. **PFSP weighting** — prioritise opponents you beat 30–70% of the time.
5. **Only then expand the card pool.** Remember the action space does not grow
   (§3.2); only the observation does.

Orthogonal to this ladder: the clean-run / degraded-run split (§3.12).

---

## 9. Traps and gotchas

**`adb exec-out screencap -p` is 150–400 ms per frame.** It PNG-encodes on the
device and ships megabytes over USB, every frame. People build bots on this and
wonder why they get 3 FPS. Use a desktop framebuffer grab against an emulator
window (typically sub-5 ms) or scrcpy's continuous H.264 stream. `capture_bench.py`
measures this on the target machine — run it before optimising anything else.

**Enemy elixir is not observable.** The sim hands the policy exact opponent
elixir (`s[1]`). On the real client you must reconstruct it from match time
minus the cards you saw them play. Miss one play and your estimate is
permanently off by that card's cost. Mitigations: re-anchor whenever they are
clearly capped at 10, and train with noise on that scalar so the policy does not
over-trust it.

**The tile→pixel mapping is not affine.** CR draws the arena with mild
perspective, so the far half is slightly narrower. A single homography (or a
small calibration lookup) fixes it, and since the camera is fixed you calibrate
once per emulator resolution. The same mapping runs in reverse for actions:
policy outputs a flat index → `(slot, x, y)` → homography → tap the card, then
tap the arena.

**Do not confuse "feature fusion time" with capture time.** The reference
project's ~240 ms is the whole perception stack (two YOLO detectors, two ResNet
classifiers, PaddleOCR, plus fusion across three ML frameworks and process
boundaries). The README does not break it down. Capture is probably 10–25 ms of
it; PaddleOCR is the likely hog. Measure your own stack rather than inheriting
that number.

**Reward from vision is a mistake nobody makes on purpose.** Even pixel-based
agents read score and terminal state from the emulator, not by OCR'ing the
screen. Get crowns and match end from the most reliable signal available.

**The policy exploits what the sim gets wrong.** See §6.2. Any mechanics
shortcut must be checked against the question "can a policy win *because of*
this shortcut?" — if yes, it is not a shortcut, it is a training-data bug.

---

## 10. External resources

**KataCR** — `github.com/wty-yy/KataCR`, MIT, ~440 stars. The most complete
public attempt at this problem, an undergraduate thesis. Full stack: YOLOv8
detection, ResNet classifiers for hand cards and elixir, PaddleOCR for text,
scrcpy for capture, and offline RL policies (StARformer, Decision Transformer).
Useful specifics from it:

- With ~150 classes, **one detector was not enough** — they moved to a
  combination of YOLOv8 detectors partitioned by sprite-size band. (This
  complexity does not apply to us initially — our fixed-deck problem is ~20
  classes, §3.7.)
- Reported ~120 ms per decision and ~240 ms feature fusion on an RTX 4060
  laptop. Their 120 ms decision cost comes from a sequence model over a 50-step
  history; a small conv net is orders of magnitude cheaper (see §4.3).
- **Calibrate expectations:** they showcase winning games against an in-game
  ~8000-trophy AI, but mean total reward across 20 test episodes was negative
  for every policy variant (best around −4.7 ± 3.1). The exact reward convention
  is not documented, so read that as "did not reach clear parity" rather than a
  precise figure. Perception is the easy half. Note also their policy pipeline
  (offline RL, capped near demonstrator level) is much weaker than self-play
  PPO — their result is our floor, not our ceiling.

**Clash-Royale-Detection-Dataset** — same author, MIT. 154 classes, 4,654 sprite
cut-outs tagged by faction, plus a `generator.py` that composites them into
labelled synthetic frames for YOLOv8 training. Pretrained detector weights
published. **This is the highest-value external asset for this project.**

**Clash-Royale-Replay-Dataset** — same author. Trajectories extracted from match
video. Relevant to §3.1's caveat, and the input to the replay-divergence
fidelity oracle (§6.4).

**Roboflow Universe** — several community CR detection sets, one with ~1,800
annotated images covering cards, HP bars and towers. Smaller than the synthetic
pipeline, but useful as held-out *real*-frame validation for a model trained on
synthetic data.

**Official API** — `developer.clashroyale.com`. Decks, crowns, trophies. No
actions. See §3.1.

---

## 11. Next steps, in priority order

Rough timeline: steps 1–7 are the pre-training package, ~**3–4 weeks** to the
first run we keep (run 1 could start earlier without collision, but see §3.9).
Steps 8–9 overlap by design.

1. ~~Measure batched throughput on real hardware.~~ **DONE 2026-08-10** —
   37.6 match/s at B=64 single-process on the M1 Pro; ~8 workers ⇒ 10^6
   matches in ~1.5 days (§4.3). The budget exists; collision is affordable.
2. **Verify card stats** against statsroyale / the wiki (§3.11). A day.
   Breakpoint errors corrupt learned spell/defense values.
3. **Fix the timing model.** Observation-delay buffer in `env.py`;
   `action_every` from a real measurement (§7.1). Before training, not after.
4. **Build the duel harness** (§6.4) and validate the 8-card deck's pairwise
   interaction table against community-known outcomes.
5. **Minimum-viable collision** in both engines (§3.9), same simultaneous
   resolution convention, `test_agreement.py` green, duel harness re-run.
6. **Make grid resolution a config switch** (§3.10). Train coarse first.
7. **Add mechanics-level domain randomisation** (§3.11) and the rollout
   visualiser (§6.4).
8. **PPO loop vs ScriptedBot → run 1** (clean state). One to two weeks of
   loop-building including the debugging vectorized RL always demands. League
   comes after the policy beats ScriptedBot reliably.
9. **During run 1: perception groundwork.** Pull the KataCR dataset and
   pretrained weights; fixed-geometry OpenCV scalars; homography calibration;
   `capture_bench.py` on the target machine. Try released weights before
   training any detector (§3.7).
10. **Measure the detector's error profile** — miss rate, false positives,
    localisation error, class confusion matrix. Validate on Roboflow real
    frames. Run the replay-divergence oracle (§6.4) as soon as the stack can
    read video.
11. **Inject the error profile + measured delay into the sim → run 2.** This is
    where transfer actually happens: domain randomisation at the *state* level,
    orders of magnitude cheaper than randomising renders. Run 2 is the
    deployable policy (§3.12).
12. **League self-play + PFSP** per §8; then expand the card pool (observation
    grows, action space does not — §3.2).

---

## 12. Health check commands

All from `sim/`:

```bash
# Full test suite (56 tests, ~75 s — the bot and equivalence tests play
# hundreds of full matches)
python3 -m pytest tests/ -q

# Validate the batched engine against the reference. Run after ANY mechanics
# change to either engine.
python3 tests/test_agreement.py          # expect OVERALL: PASS

# Simulator throughput (M1 numbers in §4.3)
python3 benchmark.py 20
python3 benchmark.py --batched           # B = 64, 256, 1024
python3 benchmark.py --rollout           # full training-rollout loop

# Planned (not yet written):
# python3 tests/test_duels.py            # counter-table vs known outcomes
# training/: policy sizing (compare_heads), latency
# perception/: capture_bench.py          # screen-capture backend latency
```

Dependencies: `numpy` for the sim (`torch` only once `training/` exists).
Nothing else is required for the simulator half.

---

## 12.5 Evaluation venues on the real client (verified 2026-08-14)

The ladder-economy concern (card levels beat skill on Trophy Road) does not
apply to the planned exam rooms — all verified current:
- **Classic / Grand Challenges**: permanent, queueable anytime, ALL cards and
  towers fixed at **level 11 (tournament standard — matches the sim's stat
  table)**, real human opponents, 10 / 100 gems per run. Metric of record:
  average wins per Classic run (12-win format).
- **Friendly battles / private tournaments**: free, tournament rules,
  arranged opponents — the venue for agent-vs-us and checkpoint testing.
- **Ranked** (ex-Path of Legends, renamed 2025): free always-on ladder,
  level-NORMALIZED (everyone at the cap — level 16 since May 2026). A second
  skill-pure venue; would need a level-16 stat table in cards.py.
- Tournament standard has been level 11 since Oct 2021 (was 9); the stat
  verification task (§11) targets level-11 values for the 16-card pool.

## 13. Document history

- **2026-08-15 (later)** — Data campaign A1+A2 shipped. carddata loader
  complete (aliases, projectile-resolved damage, buildings, projectile-
  spells, per-spell crown factors, floor-scaling matching the game).
  cards.py regenerated at L11 and spot-checked against Aug-2026 live values
  (sim/data/SPOTCHECK.md): towers to tournament L11 (4824/3052 — the old
  values were level-9), Goblins count 4, ~20 balance changes applied
  (Minions rework, Mini PEKKA 1433/755, Giant 3968, June-2026 spell crown
  nerfs: Fireball/Zap 0.25, Arrows 0.20). Engine mechanics: per-card sight
  ranges (Hog 9.5, Musketeer 6.0), real per-card mass in collision
  (replaces the max-HP proxy), per-spell crown factors (global 0.35
  removed). Both engines, agreement 1500/1500 bit-exact, 102 tests green.
  Ranges + body radii deliberately stay v1-pragmatic until B8 (the dumps'
  values are edge-based; adopting them under center-based semantics makes
  melee unreachable). SAME DAY: B0.5 sticky lock-on targeting shipped —
  troops keep their acquired target until death/invalidity (never switch
  to merely-nearer enemies), defensive buildings drop out-of-range locks,
  fallback building march still scans. This is what makes kiting,
  tank-screening and building pulls mechanically real; tile-exact pull
  placements get validated with B8's edge-based ranges. AND B1 troop
  splash damage: area centered on the target's position (Valkyrie 2.0
  360°, Baby Dragon 1.5), air-gated by the attacker's targets_air,
  friendlies exempt, towers chipped at full damage (crown factors are
  spell-only); batch twin preserves the (b, attacker, victim) ascending
  accumulation order through one np.nonzero scatter-add, so agreement
  stays bit-exact. 115 tests green, agreement 1500/1500. Next: B2 buffs
  (stun/slow/freeze).
- **2026-08-14 (night)** — Critical bug found and fixed: southbound ground
  units froze at y=16.0 mid-bridge (side-1 offense silently disabled — see
  §5's symmetry section). Found via league-run anomalies (identical nets
  going 32-0 by seat), isolated with a probe battery (obs symmetric ✓,
  action roundtrip ✓, random-vs-random 54-7 ✗, troops-only 57-0 with
  side-0 towers untouched ✗). Fixed in both engines; symmetry regression
  tests added (67+3 tests green, agreement still 1500/1500). Consequence:
  all models trained before the fix learned against opponents whose armies
  could not cross the river — stage-1 and first-league results are
  polluted; retraining from scratch required (cheap: ~3h per stage-1 run).
- **2026-08-14** — First trained agent (training side): PPO vs ScriptedBot
  reached 92% win rate in 1,000 iterations on the M1. The learned strategy
  is a pure spell-cycle (chip towers with Fireball/Zap, cycle cheap cards,
  win the HP tie-break at 300s — the same plan v1 ScriptedBot used). It
  transfers: 30/32 vs the new ScriptedBot v2, every match a 0-0 tie-break.
  Consequences for the sim/curriculum: (a) ScriptedBot upgraded to v2
  (randomized, air-aware, supported pushes — see §4.3) so fixed patterns
  can't be exploited verbatim; (b) the chip-only local optimum is exactly
  what league self-play (§8) exists to break — an opponent that also chips
  forces real tower kills; (c) if chip-stalling persists in the league,
  candidate levers: tie-break reward shaping or spell tower-damage factor
  (mechanics change — both engines + agreement test).
- **2026-08-11** — Training-facing sim infra completed: per-match clocks +
  in-place `reset_match` in the batched engine, and `batch_env.py`
  (vectorised obs/masks/rewards, perspective flip, auto-reset), validated
  exactly against `env.py` as oracle. `CREnv` terminal-bonus contract fixed
  (pays once, on the transition step). Rollout throughput measured: 10.5
  match/s per process at B=64 with obs both sides (§4.3) — obs encoding is
  ~72% of the loop. Settled: no game-engine rewrite (inverse problem:
  engines do 1 instance realtime with rendering; we need thousands,
  7000x, headless — and engine nondeterminism would kill the agreement
  test). Sim layer is now feature-complete for training run 1; next sim
  work is fidelity (§11 steps 2-7). Training loop is the next build, done
  hands-on with the user.
- **2026-08-10 (later)** — Simulator rebuilt from this document into the new
  monorepo (`sim/`), TDD, 56 tests green: cards (16-card pool), reference
  engine, batched engine, env, bots, benchmark. Exact agreement 1500/1500
  ticks (full test window); statistical equivalence PASS. Batched throughput
  measured on the M1 Pro (§11 step 1 done): 37.6 match/s at B=64
  single-process, best at small B — scale via worker processes. §4.3/§5/§12
  updated to the rebuilt implementation; policy numbers kept as sandbox spec.
  New conventions recorded: Jacobi movement, spell tower-damage factor 0.35,
  king activation on damage/princess loss, ScriptedBot spell-chip (64-0).
- **2026-08-10** — Strategy review. Confirmed the sim + structured-perception
  approach (no viable alternative exists; §2–§3 hold). New settled decisions:
  minimum-viable collision before any keepable run (§3.9), grid resolution as
  a config switch with coarse-first training (§3.10), mechanics-level domain
  randomisation + stat verification (§3.11), the two-run training plan with
  perception built during run 1 (§3.12), fixed-deck detection scoped to ~20
  classes starting from KataCR weights (§3.7). Reframed fidelity around
  exploitability with a measurement ladder — duel harness, visualiser, meta
  probes, replay-divergence oracle (§6). Expectation set: mid-ladder realistic,
  top-ladder gated on pushing/tile-precision/stuns. Next-steps reordered (§11).
- **Earlier** — original context document: architecture rationale, simulator +
  batched engine + env + policy built and validated, measured numbers in §4.3.
