import numpy as np                     # rollout buffers, GAE math
import torch
import torch.nn as nn                  # Conv2d, Linear — the policy network
from torch.distributions import Categorical   # sampling + log_prob + entropy
# plus: torch.optim.Adam, and our sim's BatchCREnv / BatchScriptedBot

import sys, os

from training.network import Network
from training.util import collect, gae, ppo_update

sys.path.insert(0, os.path.abspath("../sim"))
from crsim.batch_env import BatchCREnv
from crsim.batch_bots import BatchScriptedBot
from crsim.env import N_SPATIAL, N_SCALAR   # 11 and 94, for the model's input sizes

T = 128 # rollout length, amount of actions till pause
GAMMA = 0.997 # How much we care for actions in the future
LAM = 0.95 # How much to value V from the model (0 fully trust V)
CLIP = 0.2 # How much max percentage certainty the probabilities have
LR = 2.5e-4
VF = 0.5    # weight of the critic's loss vs the policy's (shared-trunk balance)
ENT = 0.01  # small reward for staying exploratory (anti-certainty wage)
            # overridden by --ent below
EPOCHS = 4
MINIBATCH = 512
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
matches = 64     # parallel games; 64 = this machine's measured sweet spot per process

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--iters", type=int, default=3000,
                 help="rollout+update cycles (each = T*matches decisions)")
_ap.add_argument("--tag", default="", help="suffix for the run directory")
_ap.add_argument("--hold", type=float, default=0.0,
                 help="accumulation curriculum: starting elixir threshold "
                      "below which only the no-op is legal (5.0 is the "
                      "measured optimum; 0 disables)")
_ap.add_argument("--hold-frac", type=float, default=0.8,
                 help="fraction of training over which --hold anneals to 0")
_ap.add_argument("--resume", default=None,
                 help="continue from a checkpoint (path to a .pt state dict); "
                      "default is a fresh random init")
_ap.add_argument("--ent", type=float, default=0.01,
                 help="entropy bonus. 0.01 holds an equilibrium around "
                      "choice_ent 1.5-2.0; a policy sharper than that gets "
                      "inflated back toward uniform, which is how a 0.383 "
                      "checkpoint decayed to 0.000 in ~50 iterations")
_ap.add_argument("--eval-every", type=int, default=50,
                 help="yardstick evaluation cadence (0 disables)")
_ap.add_argument("--eval-b", type=int, default=128,
                 help="matches per evaluation; 128 gives ~+-0.084 at p~0.4")
_args = _ap.parse_args()

ENT = _args.ent
ITERATIONS = _args.iters   # rollout+update cycles per run (each = T*matches decisions)
SAVE_EVERY = 100    # checkpoint cadence (iterations)
bufferSize = T*matches

print(f"Constants set | buffer {bufferSize} decisions/iteration | device {device}")

n = Network().to(device)
if _args.resume:
    n.load_state_dict(torch.load(_args.resume, map_location=device))
    print(f"resuming from {_args.resume}")
else:
    print("fresh start (random init)")

env = BatchCREnv(matches, seed=0)
opp = BatchScriptedBot(1)

print("Game environment setup complete")

# eps=1e-5 is the PPO-literature convention (CleanRL, baselines)
opt = torch.optim.Adam(n.parameters(), lr=LR, eps=1e-5)

print("Optimizer setup complete")

import time
from pathlib import Path
from tqdm import tqdm

# each run gets its own folder: stats log + checkpoints, nothing on stdout
RUN_DIR = Path(__file__).parent / "runs" / (time.strftime("run_%Y%m%d_%H%M%S")
                                            + _args.tag)
RUN_DIR.mkdir(parents=True, exist_ok=True)
log_path = RUN_DIR / "log.csv"
with open(log_path, "w") as f:
    f.write("iteration,loss,pg,v_loss,entropy,choice_ent,wins,losses,collect_s,update_s,hold\n")
print(f"logging to {log_path}")
if _args.hold > 0:
    print(f"accumulation curriculum: hold {_args.hold:.1f} elixir, annealing "
          f"to 0 by iteration {int(_args.hold_frac * ITERATIONS)}")

CKPT_DIR = Path(__file__).parent / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)
eval_path = RUN_DIR / "eval.csv"
with open(eval_path, "w") as f:
    f.write("iteration,wr_scripted,crowns_for,crowns_against\n")
best_wr = -1.0


def evaluate(net, seed, B):
    """Fresh matches to completion vs ScriptedBot v2. This is the ONLY honest
    progress signal: loss/entropy/v_loss stayed flat through a 5x collapse,
    so a run can degrade silently while every logged metric looks healthy."""
    ev = BatchCREnv(B, seed=seed, auto_reset=False)
    ebot = BatchScriptedBot(1, seed=seed + 7)
    for _ in range(1700):
        sp, sc = ev.obs(0)
        m = torch.as_tensor(ev.action_mask(0), device=device)
        with torch.no_grad():
            lg, _ = net(torch.as_tensor(sp, device=device),
                        torch.as_tensor(sc, device=device))
        a = Categorical(logits=lg.masked_fill(~m, -1e9)).sample().cpu().numpy()
        ebot.maybe_play(ev.eng)
        ev.step(a, np.zeros(B, dtype=np.int64))
        if ev.eng.done.all():
            break
    w = ev.eng.winner
    return (float((w == 0).mean()), float(ev.eng.crowns[0].mean()),
            float(ev.eng.crowns[1].mean()))


progress = tqdm(range(ITERATIONS), desc="training", unit="iter")
for iteration in progress:
    t0 = time.perf_counter()
    # linear anneal to 0 over the first hold_frac of training, then free
    hold = _args.hold * max(0.0, 1.0 - iteration
                            / max(1.0, _args.hold_frac * ITERATIONS))
    buf, last_value, wins, losses = collect(T, matches, env, n, opp, device,
                                            hold_thr=hold)
    t1 = time.perf_counter()
    adv, returns = gae(buf, last_value, T, matches, GAMMA, LAM)
    loss, pg, v_loss, entropy, choice_ent = ppo_update(buf, adv, returns, bufferSize, EPOCHS, MINIBATCH, CLIP, VF, ENT, opt, n, device)
    t2 = time.perf_counter()

    with open(log_path, "a") as f:
        f.write(f"{iteration},{loss:.6f},{pg:.6f},{v_loss:.6f},{entropy:.4f},"
                f"{choice_ent:.4f},{wins},{losses},{t1 - t0:.2f},{t2 - t1:.2f},"
                f"{hold:.2f}\n")
    progress.set_postfix(ce=f"{choice_ent:.2f}", vl=f"{v_loss:.4f}", WL=f"{wins}-{losses}")

    if _args.eval_every and (iteration + 1) % _args.eval_every == 0:
        n.eval()
        wr, cf, ca = evaluate(n, 10_000 + iteration, _args.eval_b)
        n.train()
        with open(eval_path, "a") as f:
            f.write(f"{iteration + 1},{wr:.4f},{cf:.2f},{ca:.2f}\n")
        if wr > best_wr:            # keep the BEST, not just the last
            best_wr = wr
            torch.save(n.state_dict(), RUN_DIR / "best.pt")
            torch.save(n.state_dict(), CKPT_DIR / f"{RUN_DIR.name}_best.pt")
        progress.write(f"  [eval] iter {iteration + 1}: wr={wr:.3f} "
                       f"crowns {cf:.2f}-{ca:.2f}  (best {best_wr:.3f})")

    if (iteration + 1) % SAVE_EVERY == 0:
        torch.save(n.state_dict(), RUN_DIR / f"ckpt_{iteration + 1:05d}.pt")

torch.save(n.state_dict(), RUN_DIR / "final.pt")
print(f"done — checkpoints and log in {RUN_DIR}")