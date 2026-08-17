import torch
from torch import nn
from torch.distributions import Categorical
import numpy as np
from crsim.env import N_SCALAR


def gae(buf, last_value, T, matches, GAMMA, LAM):
    """Generalized Advantage Estimation: for every stored action, sum the
    surprises that followed it, fading by GAMMA*LAM per step, stopping at
    episode ends. Returns (advantages, returns), both (T, matches)."""
    adv = torch.zeros(T, matches)
    running = torch.zeros(matches)
    next_value = last_value
    for t in reversed(range(T)):                      # credit flows backwards
        nonterminal = 1.0 - buf["dones"][t]           # 0 where a match ended
        delta = (buf["rewards"][t]                    # what this step brought
                 + GAMMA * next_value * nonterminal   # + the future's promise
                 - buf["values"][t])                  # - what was predicted
        running = delta + GAMMA * LAM * nonterminal * running   # fading echo
        adv[t] = running
        next_value = buf["values"][t]
    returns = adv + buf["values"]     # regression target for the value head
    return adv, returns

def ppo_update(buf, adv, returns, bufferSize, EPOCHS, MINIBATCH, CLIP, VF, ENT, opt, n, device):
    # buffer lives on CPU; each minibatch commutes to the GPU for its
    # forward/backward and only scalar stats come back
    flat = {k: v.flatten(0, 1) for k, v in buf.items()}
    flat_returns = returns.flatten(0, 1)
    norm_adv = (adv.flatten() - adv.mean()) / (adv.std() + 1e-8)
    # stats accumulate ON DEVICE: reading them with .item() per minibatch cost
    # 5 GPU syncs x 64 minibatches = 320 pipeline drains per iteration
    # (measured: -10% on the update, -6.3% on the whole iteration)
    n_steps = EPOCHS * ((bufferSize + MINIBATCH - 1) // MINIBATCH)
    stats = torch.zeros(n_steps, 5, device=device)
    step_i = 0
    for epoch in range(EPOCHS):
        perm = torch.randperm(bufferSize)
        for start in range(0, bufferSize, MINIBATCH):
            idx = perm[start:start + MINIBATCH]

            mb_spatial = flat["spatial"][idx].to(device)
            mb_scalars = flat["scalars"][idx].to(device)
            mb_masks = flat["masks"][idx].to(device)
            mb_actions = flat["actions"][idx].to(device)
            mb_logprobs = flat["logprobs"][idx].to(device)
            mb_advantages = norm_adv[idx].to(device)
            mb_returns = flat_returns[idx].to(device)

            logits, values = n(mb_spatial, mb_scalars)
            masked_logits = logits.masked_fill(~mb_masks, -1e9)
            cat = Categorical(logits=masked_logits)
            new_logprobs = cat.log_prob(mb_actions)
            ent_all = cat.entropy()
            entropy = ent_all.mean()
            # mean entropy is diluted by broke steps (only no-op legal ->
            # entropy 0); the real exploration gauge is entropy where a
            # choice existed. Fresh policy: ~4-5. If THIS collapses, so did
            # exploration.
            # masked mean instead of ent_all[has_choice].mean(): boolean
            # indexing needs the output size on the host, and .any() needs a
            # Python bool — two more syncs. Same value, no round trip.
            has_choice = (mb_masks.sum(-1) > 1).to(ent_all.dtype)
            choice_entropy = ((ent_all * has_choice).sum()
                              / has_choice.sum().clamp(min=1.0))
            ratio = torch.exp(new_logprobs - mb_logprobs)


            pg = -torch.min(ratio * mb_advantages,
                    torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * mb_advantages).mean()
            v_loss = ((values - mb_returns) ** 2).mean()
            loss = pg + VF * v_loss - ENT * entropy

            opt.zero_grad()                                   # erase last step's gradients
            loss.backward()                                   # compute fresh ones
            nn.utils.clip_grad_norm_(n.parameters(), 0.5)     # cap freak gradients
            opt.step()                                        # Adam nudges the weights
            stats[step_i] = torch.stack((loss.detach(), pg.detach(),
                                         v_loss.detach(), entropy.detach(),
                                         choice_entropy.detach()))
            step_i += 1
    return stats.mean(0).cpu().numpy()     # ONE sync per iteration, not 320

def collect(T, matches, env, n, opp, device, hold_thr=0.0):
    """hold_thr > 0 applies the accumulation curriculum: below that much
    elixir the no-op is the ONLY legal action, so elixir has to build up and
    multi-card pushes become reachable. Measured on a trained policy, forcing
    hold-to-5 lifts tower damage dealt from 9.2% to 23.2% and raises the
    fraction of steps where two cards are affordable from 0.1% to 2.9%.

    This is a behavioural prior, not reward shaping — it changes which states
    get VISITED. Potential-based shaping provably cannot do that (it sums to
    zero around accumulate-then-spend), which is why the W_ECON term left
    mean elixir at 1.16/10 and the combo rate at 0.1%.

    Anneal it to 0 over training so the policy takes the decision over itself;
    left on permanently it never learns to CHOOSE to hold, because holding was
    never a choice."""
    # buffer stays on CPU (numpy land); observations visit the GPU for the
    # forward, decisions come back via .cpu() for storage and the env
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
    wins = 0
    losses = 0
    for t in range(T):
        sp, sc = env.obs(0)
        mask = env.action_mask(0)
        if hold_thr > 0.0:
            # only the no-op (index 0) stays legal below the threshold
            mask = mask.copy()
            mask[env.eng.elixir[0] < hold_thr, 1:] = False
        buf["spatial"][t] = torch.as_tensor(sp)
        buf["scalars"][t] = torch.as_tensor(sc)
        buf["masks"][t] = torch.as_tensor(mask)

        mask_dev = buf["masks"][t].to(device)
        with torch.no_grad():
            logits, value = n(buf["spatial"][t].to(device),
                              buf["scalars"][t].to(device))
        masked = logits.masked_fill(~mask_dev, -1e9)
        dist = Categorical(logits=masked)

        a = dist.sample()
        buf["actions"][t] = a.cpu()
        buf["logprobs"][t] = dist.log_prob(a).cpu()
        buf["values"][t] = value.cpu()
        a_numpy = buf["actions"][t].numpy()

        opp.maybe_play(env.eng)
        _, (r0, _), done, info = env.step(a_numpy, np.zeros(matches, dtype=np.int64))

        buf["rewards"][t] = torch.as_tensor(r0, dtype=torch.float32)
        buf["dones"][t] = torch.as_tensor(done, dtype=torch.float32)
        wins += int(((info["winner"] == 0) & done).sum())
        losses += int(((info["winner"] == 1) & done).sum())

    # dedented: runs ONCE, after all 128 steps — appraise the frontier state
    with torch.no_grad():
        sp, sc = env.obs(0)
        _, last_value = n(torch.as_tensor(sp).to(device),
                          torch.as_tensor(sc).to(device))
    return buf, last_value.cpu(), wins, losses