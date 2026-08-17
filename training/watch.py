"""Watch a trained agent play one match vs ScriptedBot — graphical replay
plus a full decision log.

Usage (from training/):
    PYTHONPATH=.. python watch.py                          # newest final.pt, live window
    PYTHONPATH=.. python watch.py --ckpt runs/<run>/ckpt_00100.pt --seed 3
    PYTHONPATH=.. python watch.py --greedy                 # argmax instead of sampling
    PYTHONPATH=.. python watch.py --save match.gif --stride 4   # headless export

Left: the arena (blue = agent, red = scripted bot; squares = towers, dots =
units sized by HP, gold star = the agent's latest card play). Right: the
critic's live opinion (V) with a cursor, and a HUD. After the match, every
card the agent played is printed with its probability and V at that moment.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
sys.path.insert(0, str(HERE))

from crsim import batch, cards
from crsim.batch_env import BatchCREnv
from crsim.batch_bots import BatchScriptedBot
from crsim.env import decode
from network import Network


def newest_checkpoint():
    ckpts = sorted((HERE / "runs").glob("run_*/final.pt"))
    if not ckpts:
        ckpts = sorted((HERE / "runs").glob("run_*/ckpt_*.pt"))
    return ckpts[-1] if ckpts else None


def snapshot(eng):
    maxhp = np.maximum(eng.e[batch.MAXHP, 0], 1e-6)
    return dict(
        alive=eng.alive[0].copy(),
        x=eng.e[batch.X, 0].copy(),
        y=eng.e[batch.Y, 0].copy(),
        hp=(eng.e[batch.HP, 0] / maxhp).clip(0, 1),
        side=eng.side[0].copy(),
        elixir=(float(eng.elixir[0, 0]), float(eng.elixir[1, 0])),
        t=float(eng.tick_counts[0]) * 0.1,
        crowns=(int(eng.crowns[0, 0]), int(eng.crowns[1, 0])),
    )


def record(ckpt, seed, greedy, max_steps=1700):
    """Play one match, agent (side 0) vs ScriptedBot (side 1). Returns the
    per-step arena frames, the V curve, the agent's plays, and the winner."""
    n = Network()
    n.load_state_dict(torch.load(ckpt, map_location="cpu"))
    n.eval()
    env = BatchCREnv(1, seed=seed, auto_reset=False)
    opp = BatchScriptedBot(1, seed=seed + 1)
    frames = [snapshot(env.eng)]
    values, plays = [], []
    winner = None
    for step in range(max_steps):
        sp, sc = env.obs(0)
        mask = env.action_mask(0)
        with torch.no_grad():
            logits, v = n(torch.as_tensor(sp), torch.as_tensor(sc))
        masked = logits.masked_fill(~torch.as_tensor(mask), -1e9)
        probs = torch.softmax(masked, dim=1)[0]
        a = int(probs.argmax()) if greedy \
            else int(torch.distributions.Categorical(probs=probs).sample())
        values.append(float(v[0]))
        if a != 0:
            slot, x, y = decode(0, a)
            cid = int(env.eng.cycles[0, 0, slot])
            plays.append(dict(step=step, t=frames[-1]["t"],
                              name=cards.CARDS[cid].name, x=float(x),
                              y=float(y), p=float(probs[a]),
                              noop_p=float(probs[0]), v=float(v[0])))
        opp.maybe_play(env.eng)
        _, _, done, info = env.step(np.array([a], dtype=np.int64),
                                    np.zeros(1, dtype=np.int64))
        frames.append(snapshot(env.eng))
        if done[0]:
            winner = int(info["winner"][0])
            break
    return frames, values, plays, winner


def print_report(frames, values, plays, winner, ckpt):
    last = frames[-1]
    who = {0: "AGENT WINS", 1: "scripted bot wins", -1: "draw",
           None: "time limit (no result)"}[winner]
    print(f"\n=== match report — {Path(ckpt).parent.name}/{Path(ckpt).name} ===")
    print(f"result: {who} | crowns {last['crowns'][0]}-{last['crowns'][1]} "
          f"| duration {last['t']:.0f}s | agent plays: {len(plays)}")
    print(f"V: start {values[0]:+.2f}  mean {np.mean(values):+.2f}  "
          f"end {values[-1]:+.2f}\n")
    print("decision log (every card the agent played):")
    print(f"{'t':>7}  {'card':<12} {'at (x,y)':<12} {'prob':>6} {'vs noop':>8} {'V':>7}")
    for p in plays:
        print(f"{p['t']:6.1f}s  {p['name']:<12} "
              f"({p['x']:4.1f},{p['y']:4.1f})  {p['p']*100:5.1f}% "
              f"{p['noop_p']*100:7.1f}% {p['v']:+7.2f}")


def animate(frames, values, plays, save=None, stride=1):
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    fr = frames[::stride]
    fig = plt.figure(figsize=(9, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.2], height_ratios=[3, 1])
    ax_arena = fig.add_subplot(gs[:, 0])
    ax_v = fig.add_subplot(gs[0, 1])
    ax_hud = fig.add_subplot(gs[1, 1])
    ax_hud.axis("off")

    ax_arena.set_xlim(0, 18)
    ax_arena.set_ylim(0, 32)
    ax_arena.set_aspect("equal")
    ax_arena.axhspan(15.5, 16.5, color="#7ec8e3", alpha=0.6)      # river
    for bx in (3.5, 14.5):                                        # bridges
        ax_arena.axvspan(bx - 0.7, bx + 0.7, ymin=15.5 / 32, ymax=16.5 / 32,
                         color="#b5651d", alpha=0.9)
    ax_arena.set_title("blue = agent (bottom)  |  red = scripted bot")
    scat = ax_arena.scatter([], [])
    star, = ax_arena.plot([], [], marker="*", ms=20, color="gold",
                          mec="black", ls="")

    ax_v.plot(values, lw=1)
    ax_v.axhline(0, color="gray", lw=0.5)
    ax_v.set_title("V — critic's live opinion")
    cursor = ax_v.axvline(0, color="red", lw=1)
    hud = ax_hud.text(0.0, 0.5, "", fontsize=11, family="monospace",
                      va="center")

    tower_idx = np.arange(batch.MAX_E) < 6

    def update(i):
        f = fr[i]
        sel = f["alive"]
        sizes = np.where(tower_idx[sel], 90 + 500 * f["hp"][sel],
                         20 + 140 * f["hp"][sel])
        colors = np.where(f["side"][sel] == 0, "#2b6fd6", "#d64b2b")
        scat.set_offsets(np.c_[f["x"][sel], f["y"][sel]])
        scat.set_sizes(sizes)
        scat.set_color(colors)
        step_now = i * stride
        recent = [p for p in plays if 0 <= step_now - p["step"] <= 8]
        if recent:
            star.set_data([recent[-1]["x"]], [recent[-1]["y"]])
        else:
            star.set_data([], [])
        cursor.set_xdata([min(step_now, len(values) - 1)])
        last_play = f"last: {recent[-1]['name']} ({recent[-1]['p']*100:.0f}%)" \
            if recent else "last: —"
        hud.set_text(f"t = {f['t']:5.1f}s   crowns {f['crowns'][0]}-{f['crowns'][1]}\n"
                     f"elixir  agent {f['elixir'][0]:4.1f} | bot {f['elixir'][1]:4.1f}\n"
                     f"{last_play}")
        return scat, star, cursor, hud

    ani = animation.FuncAnimation(fig, update, frames=len(fr), interval=100)
    plt.tight_layout()
    if save:
        ani.save(save, writer=animation.PillowWriter(fps=10))
        print(f"saved {save}")
    else:
        plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=None, help="checkpoint .pt (default: newest final.pt)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    ap.add_argument("--save", default=None, help="save GIF instead of opening a window")
    ap.add_argument("--stride", type=int, default=1, help="animate every k-th step")
    args = ap.parse_args()

    ckpt = args.ckpt or newest_checkpoint()
    if ckpt is None:
        sys.exit("no checkpoint found — train first or pass --ckpt")
    print(f"loading {ckpt}")
    frames, values, plays, winner = record(ckpt, args.seed, args.greedy)
    print_report(frames, values, plays, winner, ckpt)
    animate(frames, values, plays, save=args.save, stride=args.stride)
