# Clash Royale RL — handoff

Repo: `clash-royale-AI`, branch `feat/sim`. PPO agent vs a hand-coded ScriptedBot v2
in a custom vectorised sim. Everything below is measured, not assumed.

## The one result that matters

For months of runs the agent scored **zero crowns and ~0% win rate** vs the scripted
bot. The fix was **not** reward design — it was an exploration curriculum.

| model | win rate vs ScriptedBot (512 matches, 95% CI) |
|---|---|
| original reward, 500 iters | 0.002 ± 0.004 |
| + `W_ECON` reward term, 500 iters | 0.012 ± 0.009 |
| + hold-to-5 curriculum, 500 iters | 0.357 ± 0.042 |
| **`stage1_cont300_best.pt` ← BEST** | **0.383 ± 0.042** |

**What worked:** during rollout, mask out all card plays while elixir < 5, so only the
no-op is legal. This forces elixir to accumulate and makes multi-card pushes reachable.
Anneal the threshold to 0 over the first 80% of training. Implemented as `hold_thr` in
`util.collect` — a behavioural prior on the action mask, NOT reward shaping.

Why it was needed: only ~4-6% of decisions had any card affordable, and the agent
dumped every card the instant it could (mean elixir 1.1/10, two cards simultaneously
affordable 0.1% of the time). Combined pushes were structurally unreachable. After the
curriculum the policy *chooses* to hold: `P(no-op | card affordable)` = 0.87, and it
persists with the constraint fully removed.

## The open problem — START HERE

**Any continued training from `stage1_cont300_best.pt` destroys it.** Three runs now:

| continuation | result |
|---|---|
| vs scripted bot, 500 iters | 0.383 → peak 0.383 @300 → **0.078** @500 |
| league self-play, 500 iters | 0.383 → **0.000**, already 0.172 by iter 50 |
| league self-play after bug fix | 0.383 → **0.000**, already 0.008 by iter 50 |

In the league runs `wr_anchor` sits at 0.22-0.25 — it loses to its own starting weights.

### Leading hypothesis (untested)

`ENT = 0.01` holds an entropy equilibrium around `choice_ent` ≈ 1.5-2.0. The best policy
sits at **0.45**, far sharper than that, so continued training inflates it back toward
uniform rather than refining it. Evidence: in the league run `choice_ent` goes
0.45 → 1.06 → 2.11 over the first ~100 iterations while `wr_scripted` collapses
0.383 → 0.008 in lockstep, and `crowns_for` falls 33 → 5. It also explains why the league
collapses faster than the scripted continuation: in balanced self-play advantages are
near zero, so the entropy bonus is the only consistent directional force.

### The next experiment (~10 min, one variable)

```bash
cd training
PYTHONPATH=..:../sim python train.py \
  --resume checkpoints/stage1_cont300_best.pt \
  --iters 100 --ent 0.001 --eval-every 10 --eval-b 128 --tag _entlow
```

Watch `runs/*_entlow/eval.csv` and the `choice_ent` column in `log.csv`.

- **Hypothesis holds** if `choice_ent` stays near 0.45 and `wr_scripted` holds ~0.38.
- **Hypothesis dead** if it collapses by iteration 50 anyway — then the cause is
  elsewhere, and note the collapse happens with *completely flat* loss/entropy/`v_loss`
  diagnostics, so only the eval catches it.

Also worth trying: `--ent 0.0`, and LR annealing (currently a constant 2.5e-4, never
tested).

## Already ruled out — do not redo

- **Horizon widening** (λ 0.95→0.99, T 128→256): 500 iters, win rate 0.0003. Dead.
- **More iterations**: the original run did 3000, peaked at 1.4% around iter 2200, then
  *declined*. Not a compute problem.
- **Potential-based reward shaping alone** (`W_ECON`): improved defence (crowns conceded
  0.59 → 0.22) but zero offensive effect. Note potential shaping provably sums to zero
  around accumulate-then-spend, so it *cannot* create a preference for holding elixir —
  it fixes credit assignment, not exploration.
- **Opponent-swap defect**: was real (one opponent per iteration while a match spans ~11
  iterations, so V(s) was unlearnable). Fixed — per-slot opponents held for a whole
  episode. `|pg|` dropped 0.0065 → 0.0023 as predicted, but the collapse continued, so
  it was necessary and not sufficient.

## Measurement discipline (learned the hard way)

- **Use ≥512 matches.** A 32-match eval gave 8/32, 12/32, 13/32 and 15/32 on the *same
  weights* — 25% to 47%. An early "47%" claim was just the top of that noise; the true
  value is 0.357 ± 0.042.
- **Loss metrics do not detect collapse.** `v_loss`, `entropy` and `|pg|` were flat
  through a 5× performance drop. Only eval-vs-yardstick catches it.
- **`train.py` and `train_self_play.py` have different CSV columns** — the league log has
  an extra `opponent` column, shifting every field by one. Mis-indexing this produced a
  wrong conclusion once.
- Both trainers now keep the **eval-best** checkpoint, mirrored into `training/checkpoints/`.

## Reward function (`sim/crsim/env.py`)

```
W_CROWN  = 1.0     crown differential
W_TOWER  = 0.5     tower-HP differential
W_ECON   = 0.05    elixir in hand + elixir on board (added; potential-based)
W_LEAK   = 0.002   overflow penalty (NOT zero-sum — the one term that shifts the optimum)
TERMINAL = 3.0     win/loss
```

`_potential()` exists in BOTH `env.py` (single-match oracle) and `batch_env.py` (batched);
`tests/test_agreement.py` pins them bit-for-bit, so they change together. Watch dtypes —
`env.py` stores `crowns` as a Python list and `batch_env.py` as an ndarray, so NumPy 2
weak promotion silently gives float32 on one side and float64 on the other. All 156 tests
pass; run `python -m pytest sim/tests/ -q` after any reward change.

## Ideas not yet tried

1. **Skip no-choice steps.** ~95% of decisions have only the no-op legal. Recording only
   `mask.sum() > 1` steps (accumulating reward across the skipped ones) cuts the credit
   chain from ~1500 to ~90 decisions and makes γ^N = 0.76 instead of 0.011 — without
   touching decision granularity. Do NOT raise `ACTION_EVERY_TICKS` instead; 1 Hz breaks
   tank+support timing and reaction speed.
2. **Opponent curriculum.** Offense pays vs a passive opponent (1.06 crowns) and pays
   nothing vs the full bot (0.00). Ramp difficulty.
3. **Attack/defence asymmetry.** Split `W_TOWER`. The agent deals 21% tower damage while
   taking 36%, so it still wins mostly on HP tiebreaks.

## Performance notes (measured on an M1 Pro — re-measure on the tower)

At T=128, matches=64, MINIBATCH=512: **5.2 s/iter**, of which the PPO update is ~70%.
It is genuine convnet FLOPs, ~17% of the GPU's fp32 peak — minibatch size barely moves it
(512→2048 gained 5%), and CPU is 5.5× *slower* than MPS. Throughput scales sublinearly
with `matches`: 1483 samples/s at B=64, 1721 at B=128, 1797 at B=256. The sim itself is
only ~8% of the iteration, so rewriting it in a faster language caps out at ~9% by
Amdahl — not worth it. With a real GPU the update should speed up a lot; re-run the
sizing sweep and raise `matches` before anything else.

## Commands

```bash
# stage 1 vs scripted bot, with the curriculum that works
PYTHONPATH=..:../sim python train.py --iters 500 --hold 5.0 --hold-frac 0.8 \
  --eval-every 50 --eval-b 128

# league self-play (currently DEGRADES the policy — fix the collapse first)
PYTHONPATH=..:../sim python train_self_play.py \
  --resume checkpoints/stage1_cont300_best.pt --iters 500

python -m pytest sim/tests/ -q     # 156 tests, all must pass
```

Checkpoints in `training/checkpoints/` are tracked in git (~520 KB each).
`stage1_cont300_best.pt` is the best model — 0.383 ± 0.042. Don't overwrite it.
