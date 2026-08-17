"""League self-play trainer (README §8 stage 2).

The agent trains against a POOL of frozen opponents:
  - 10% ScriptedBot v2 (insurance against forgetting how to beat bots)
  - 60% the newest frozen snapshot of itself
  - 30% a uniform draw from the whole snapshot history
Every SNAP_EVERY iterations the current weights join the pool, so the ladder
grows beneath the agent as it climbs.

Win rate vs the live pool hovers ~50% BY DESIGN (you can't outscore yourself
on average) — progress is read from eval.csv instead: win rate vs the fixed
yardstick (ScriptedBot v2) and vs the frozen anchor (the pool's oldest
snapshot), plus crowns per finished match (offense — the number that shows
the chip-stall meta breaking).

Usage (from training/):
    PYTHONPATH=.. python train_self_play.py                    # FRESH start (random init)
    PYTHONPATH=.. python train_self_play.py --resume           # continue newest */final.pt
    PYTHONPATH=.. python train_self_play.py --resume runs/<run>/final.pt --iters 2000
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
sys.path.insert(0, str(HERE))

from crsim.batch_env import BatchCREnv
from crsim.env import N_SCALAR
from crsim.batch_bots import BatchScriptedBot
from network import Network
from util import gae, ppo_update

# --- config (same trainer constants as train.py) -----------------------------
T = 128
GAMMA = 0.997
LAM = 0.95
CLIP = 0.2
LR = 2.5e-4
VF = 0.5
ENT = 0.01
EPOCHS = 4
MINIBATCH = 512
matches = 64
SNAP_EVERY = 50     # freeze current weights into the pool every N iterations
EVAL_EVERY = 50     # yardstick evaluation cadence
EVAL_B = 128        # matches per eval opponent. 16 gave a +-0.24 95% CI at
                    # p~0.38 — wide enough to hide a 5x collapse. 128 gives
                    # +-0.084, which is the resolution needed to read the
                    # yardstick curve at all. Costs ~1s/iter amortised.
P_SCRIPTED = 0.10   # opponent mix
P_NEWEST = 0.60
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
bufferSize = T * matches


# --- opponents ----------------------------------------------------------------

class FrozenPolicy:
    """A past self playing side 1 through the perspective flip. No gradients,
    ever — it acts, it never learns."""

    def __init__(self, ckpt_path, dev):
        self.name = Path(ckpt_path).stem
        self.net = Network().to(dev)
        self.net.load_state_dict(torch.load(ckpt_path, map_location=dev))
        self.net.eval()
        self.dev = dev

    def act(self, env):
        sp, sc = env.obs(1)
        mask = torch.as_tensor(env.action_mask(1), device=self.dev)
        with torch.no_grad():
            logits, _ = self.net(torch.as_tensor(sp, device=self.dev),
                                 torch.as_tensor(sc, device=self.dev))
        dist = torch.distributions.Categorical(
            logits=logits.masked_fill(~mask, -1e9))
        return dist.sample().cpu().numpy()

    def act_on(self, env, idx, sp, sc, mask, out):
        """Act for just the matches in idx, writing into out. Observations are
        built once by the caller and sliced here, so N opponents cost N forward
        passes over disjoint slices — not N full-batch passes."""
        m = torch.as_tensor(mask[idx], device=self.dev)
        with torch.no_grad():
            logits, _ = self.net(torch.as_tensor(sp[idx], device=self.dev),
                                 torch.as_tensor(sc[idx], device=self.dev))
        dist = torch.distributions.Categorical(
            logits=logits.masked_fill(~m, -1e9))
        out[idx] = dist.sample().cpu().numpy()


class ScriptedOpponent:
    """BatchScriptedBot wearing the same .act() interface (it plays directly
    into the engine, so its 'actions' are all no-ops)."""

    def __init__(self, seed=0):
        self.name = "scripted_v2"
        self.bot = BatchScriptedBot(1, seed=seed)

    def act(self, env):
        self.bot.maybe_play(env.eng)
        return np.zeros(env.B, dtype=np.int64)

    def act_on(self, env, idx, sp, sc, mask, out):
        # plays straight into the engine for its matches only; `out` stays 0
        # for those slots because its "actions" are all no-ops
        self.bot.maybe_play(env.eng, only=idx)


# --- rollout against an arbitrary opponent --------------------------------------

def collect_vs(env, n, slot_opp, draw_opponent):
    """slot_opp[b] is the opponent match b is playing THIS episode; it is
    redrawn only when that match resets.

    Previously one opponent was drawn per ITERATION and applied to all 64
    matches. A match runs ~1470 decisions = ~11.5 iterations at T=128, so a
    single episode was played against ~11 different opponents in sequence.
    That makes V(s) unlearnable in principle — you cannot predict a state's
    return when the opponent will be swapped 11 times before the terminal —
    and it inflates advantages, which showed up as |pg| running 3x the
    scripted-bot runs while the policy diffused (choice_ent 0.83 -> 1.96) and
    the agent unlearned its way from 0.383 to 0.000 vs the yardstick."""
    buf = {
        "spatial": torch.zeros(T, matches, 11, 16, 9),
        "scalars": torch.zeros(T, matches, N_SCALAR),
        "masks": torch.zeros(T, matches, 577, dtype=torch.bool),
        "actions": torch.zeros(T, matches, dtype=torch.int64),
        "logprobs": torch.zeros(T, matches),
        "values": torch.zeros(T, matches),
        "rewards": torch.zeros(T, matches),
        "dones": torch.zeros(T, matches),
    }
    wins = losses = ended = 0
    crowns_for = crowns_against = 0
    for t in range(T):
        sp, sc = env.obs(0)
        mask = env.action_mask(0)
        buf["spatial"][t] = torch.as_tensor(sp)
        buf["scalars"][t] = torch.as_tensor(sc)
        buf["masks"][t] = torch.as_tensor(mask)

        mask_dev = buf["masks"][t].to(device)
        with torch.no_grad():
            logits, value = n(buf["spatial"][t].to(device),
                              buf["scalars"][t].to(device))
        dist = torch.distributions.Categorical(
            logits=logits.masked_fill(~mask_dev, -1e9))
        a = dist.sample()
        buf["actions"][t] = a.cpu()
        buf["logprobs"][t] = dist.log_prob(a).cpu()
        buf["values"][t] = value.cpu()

        # build side-1 observations ONCE, then dispatch each distinct opponent
        # over the slots it owns
        sp1, sc1 = env.obs(1)
        mask1 = env.action_mask(1)
        a1 = np.zeros(env.B, dtype=np.int64)
        groups = {}
        for b, o in enumerate(slot_opp):
            groups.setdefault(id(o), (o, []))[1].append(b)
        for o, idxs in groups.values():
            o.act_on(env, np.asarray(idxs), sp1, sc1, mask1, a1)

        _, (r0, _), done, info = env.step(buf["actions"][t].numpy(), a1)

        buf["rewards"][t] = torch.as_tensor(r0, dtype=torch.float32)
        buf["dones"][t] = torch.as_tensor(done, dtype=torch.float32)
        wins += int(((info["winner"] == 0) & done).sum())
        losses += int(((info["winner"] == 1) & done).sum())
        ended += int(done.sum())
        crowns_for += int(info["crowns"][0][done].sum())
        crowns_against += int(info["crowns"][1][done].sum())

        # a finished match gets a fresh opponent for its NEW episode; matches
        # still in progress keep theirs
        for b in np.nonzero(done)[0]:
            slot_opp[b] = draw_opponent()

    with torch.no_grad():
        sp, sc = env.obs(0)
        _, last_value = n(torch.as_tensor(sp, device=device),
                          torch.as_tensor(sc, device=device))
    return buf, last_value.cpu(), dict(wins=wins, losses=losses, ended=ended,
                                       crowns_for=crowns_for,
                                       crowns_against=crowns_against)


def evaluate(n, opponent, seed):
    """Fresh matches to completion vs one opponent; returns (win rate,
    crowns for/against per match)."""
    env = BatchCREnv(EVAL_B, seed=seed, auto_reset=False)
    for _ in range(1700):
        sp, sc = env.obs(0)
        mask = torch.as_tensor(env.action_mask(0), device=device)
        with torch.no_grad():
            logits, _ = n(torch.as_tensor(sp, device=device),
                          torch.as_tensor(sc, device=device))
        dist = torch.distributions.Categorical(
            logits=logits.masked_fill(~mask, -1e9))
        a = dist.sample().cpu().numpy()
        a1 = opponent.act(env)
        env.step(a, a1)
        if env.eng.done.all():
            break
    w = env.eng.winner
    return ((w == 0).mean(), float(env.eng.crowns[0].mean()),
            float(env.eng.crowns[1].mean()))


# --- main -----------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", nargs="?", const="newest", default=None,
                    help="continue from a checkpoint: bare --resume picks "
                         "the newest */final.pt (by mtime, league runs "
                         "included); or pass an explicit path. Default: "
                         "fresh random init.")
    ap.add_argument("--iters", type=int, default=1000)
    args = ap.parse_args()

    n = Network().to(device)
    if args.resume:
        if args.resume == "newest":
            ckpts = list((HERE / "runs").glob("*/final.pt"))
            assert ckpts, "no */final.pt to resume from"
            init = str(max(ckpts, key=lambda p: p.stat().st_mtime))
        else:
            init = args.resume
        n.load_state_dict(torch.load(init, map_location=device))
        print(f"resuming from {init} | device {device}")
    else:
        print(f"fresh start (random init) | device {device}")
    opt = torch.optim.Adam(n.parameters(), lr=LR, eps=1e-5)
    env = BatchCREnv(matches, seed=0)
    rng = np.random.default_rng(0)

    RUN_DIR = HERE / "runs" / time.strftime("league_%Y%m%d_%H%M%S")
    RUN_DIR.mkdir(parents=True)
    # the pool starts as a copy of the warm-start weights (snapshot 0)
    pool = [RUN_DIR / "pool_00000.pt"]
    torch.save(n.state_dict(), pool[0])
    frozen_cache = {}

    def frozen(path):
        if path not in frozen_cache:
            frozen_cache[path] = FrozenPolicy(path, device)
        return frozen_cache[path]

    # ONE shared scripted bot for every scripted slot: its maybe_play does a
    # full-batch threat scan, so a separate instance per slot would repeat
    # that scan once per slot for no behavioural gain.
    scripted = ScriptedOpponent(seed=int(rng.integers(1_000_000)))

    def draw_opponent():
        """The README mix, sampled PER EPISODE rather than per iteration."""
        r = rng.random()
        if r < P_SCRIPTED:
            return scripted
        if r < P_SCRIPTED + P_NEWEST:
            return frozen(pool[-1])
        return frozen(pool[int(rng.integers(len(pool)))])

    slot_opp = [draw_opponent() for _ in range(matches)]

    log = RUN_DIR / "log.csv"
    log.write_text("iteration,opponent,loss,pg,v_loss,entropy,choice_ent,"
                   "wins,losses,ended,crowns_for,crowns_against\n")
    ev = RUN_DIR / "eval.csv"
    ev.write_text("iteration,wr_scripted,cf_scripted,ca_scripted,"
                  "wr_anchor,cf_anchor,ca_anchor\n")

    from tqdm import tqdm
    progress = tqdm(range(args.iters), desc="league", unit="iter")
    for it in progress:
        buf, last_value, st = collect_vs(env, n, slot_opp, draw_opponent)
        adv, returns = gae(buf, last_value, T, matches, GAMMA, LAM)
        loss, pg, v_loss, entropy, choice_ent = ppo_update(
            buf, adv, returns, bufferSize, EPOCHS, MINIBATCH, CLIP, VF, ENT,
            opt, n, device)

        # the batch now holds a MIX of opponents, so log its composition
        # instead of a single name: how many distinct, and how many scripted
        n_distinct = len({id(o) for o in slot_opp})
        n_scripted = sum(1 for o in slot_opp if o is scripted)
        opp_desc = f"mix{n_distinct}_scr{n_scripted}"
        with open(log, "a") as f:
            f.write(f"{it},{opp_desc},{loss:.6f},{pg:.6f},{v_loss:.6f},"
                    f"{entropy:.4f},{choice_ent:.4f},{st['wins']},"
                    f"{st['losses']},{st['ended']},{st['crowns_for']},"
                    f"{st['crowns_against']}\n")
        progress.set_postfix(opp=opp_desc, ce=f"{choice_ent:.2f}",
                             WL=f"{st['wins']}-{st['losses']}",
                             cr=f"{st['crowns_for']}-{st['crowns_against']}")

        if (it + 1) % SNAP_EVERY == 0:
            snap = RUN_DIR / f"pool_{it + 1:05d}.pt"
            torch.save(n.state_dict(), snap)
            pool.append(snap)

        if (it + 1) % EVAL_EVERY == 0:
            n.eval()
            wr_s, cf_s, ca_s = evaluate(n, ScriptedOpponent(seed=7), seed=10_000 + it)
            wr_a, cf_a, ca_a = evaluate(n, frozen(pool[0]), seed=20_000 + it)
            n.train()
            with open(ev, "a") as f:
                f.write(f"{it + 1},{wr_s:.3f},{cf_s:.2f},{ca_s:.2f},"
                        f"{wr_a:.3f},{cf_a:.2f},{ca_a:.2f}\n")

    torch.save(n.state_dict(), RUN_DIR / "final.pt")
    print(f"done — league run in {RUN_DIR} (pool of {len(pool)} snapshots)")
