"""Batched training env over BatchEngine: vectorised observations, action
masks, reward shaping and auto-reset for B matches at once. This is the sim's
public API for training rollouts (numpy only — torch stays in training/).

Validated against env.CREnv (the single-match oracle) by
tests/test_batch_env.py — the same pattern as tests/test_agreement.py: every
observation, mask, reward and done flag must match the single env exactly for
the same match. Change encoding here and there together.

Auto-reset: matches that finish during a step report done=True with the
terminal reward, then the slot is reinitialised in place and the returned
observation is the fresh episode's first (standard vector-env semantics), so
all B slots stay hot forever.
"""

import numpy as np

from . import batch, cards, engine as E
from .batch import BatchEngine
from .cards import SPELL
from .env import (ACTION_EVERY_TICKS, CELLS, N_SCALAR, N_SPATIAL, TERMINAL,
                  W_CROWN, W_ECON, W_LEAK, W_TOWER, decode)
from .engine import GRID_H, GRID_W

F = np.float32

# per-card lookup tables for vectorised masks
_COST = np.array([cards.CARDS[c].cost for c in range(cards.N_CARDS)], dtype=F)
_IS_SPELL = np.array([cards.CARDS[c].ctype == SPELL
                      for c in range(cards.N_CARDS)])

# static per-cell geometry, observer frame, row-major over (gy, gx)
_GY, _GX = np.divmod(np.arange(CELLS), GRID_W)
_CX = _GX * 2 + 1.0
_CY = _GY * 2 + 1.0


def _static_cells(side):
    wx = _CX if side == 0 else E.ARENA_W - _CX
    wy = _CY if side == 0 else E.ARENA_H - _CY
    own_half = wy < E.RIVER_Y if side == 0 else wy > E.RIVER_Y
    if side == 0:
        in_zone = (wy >= E.RIVER_Y) & (wy < 26.0)
    else:
        in_zone = (wy > 6.0) & (wy <= E.RIVER_Y)
    lane = np.where(wx < E.ARENA_W / 2, 0, 1)
    return own_half, in_zone, lane


_STATIC = {side: _static_cells(side) for side in (0, 1)}


class BatchCREnv:
    N_ACTIONS = 1 + 4 * CELLS

    def __init__(self, B, deck0=None, deck1=None, seed=0, shuffle=True,
                 auto_reset=True):
        deck0 = cards.DECK_HOG_CYCLE if deck0 is None else deck0
        deck1 = cards.DECK_HOG_CYCLE if deck1 is None else deck1
        self.B = B
        self.auto_reset = auto_reset
        self.eng = BatchEngine(B, deck0, deck1, seed=seed, shuffle=shuffle)
        self._bb = np.broadcast_to(np.arange(B)[:, None], (B, batch.MAX_E))

    # --- masks ---------------------------------------------------------------

    def _troop_legal_cells(self, side):
        own_half, in_zone, lane = _STATIC[side]
        opened = self.eng.opened[side][lane]        # (CELLS, B)
        return own_half[None, :] | (opened.T & in_zone[None, :])

    def action_mask(self, side):
        eng = self.eng
        mask = np.zeros((self.B, self.N_ACTIONS), dtype=bool)
        mask[:, 0] = True
        act = ~eng.done
        if not act.any():
            return mask
        troop = self._troop_legal_cells(side)
        for slot in range(4):
            cid = eng.cycles[side, :, slot]
            playable = (act & (eng.elixir[side] >= _COST[cid])
                        & (eng.deal_t[side, :, slot] <= 0.0))  # F2
            cells = np.where(_IS_SPELL[cid][:, None], True, troop)
            base = 1 + slot * CELLS
            mask[:, base:base + CELLS] = cells & playable[:, None]
        return mask

    # --- observations ----------------------------------------------------------

    def obs(self, side):
        eng = self.eng
        B = self.B
        sp = np.zeros((B, N_SPATIAL, GRID_H, GRID_W), dtype=F)
        x, y = eng.e[batch.X], eng.e[batch.Y]
        gx = np.minimum((x // 2).astype(np.int64), GRID_W - 1)
        gy = np.minimum((y // 2).astype(np.int64), GRID_H - 1)
        if side == 1:  # index flip == rotating the grid 180 degrees
            gx = GRID_W - 1 - gx
            gy = GRID_H - 1 - gy
        ally = eng.side == side
        is_tower = np.arange(batch.MAX_E)[None, :] < E.N_TOWERS
        ch = np.where(is_tower, np.where(ally, 6, 7),
                      np.where(eng.bldg, 2, np.where(eng.fly, 1, 0))
                      + np.where(ally, 0, 3))
        flat = sp.reshape(-1)
        cell_idx = ((self._bb * N_SPATIAL + ch) * GRID_H + gy) * GRID_W + gx
        sel = eng.alive
        frac = eng.e[batch.HP, sel] / eng.e[batch.MAXHP, sel]
        np.add.at(flat, cell_idx[sel], frac)
        dep_sel = sel & (eng.e[batch.DEP] > 0.0)
        dch = np.where(ally, 8, 9)
        dep_idx = ((self._bb * N_SPATIAL + dch) * GRID_H + gy) * GRID_W + gx
        np.add.at(flat, dep_idx[dep_sel], eng.e[batch.DEP, dep_sel])
        sp[:, 10] = self._troop_legal_cells(side).reshape(B, GRID_H, GRID_W)
        return sp, self._scalars(side)

    def _scalars(self, side):
        eng = self.eng
        B = self.B
        opp = 1 - side
        out = np.zeros((B, N_SCALAR), dtype=F)
        t = eng.tick_counts * 0.1
        rate = np.where(t >= 240.0, 3, np.where(t >= 120.0, 2, 1))
        out[:, 0] = eng.elixir[side] / 10.0
        out[:, 1] = eng.elixir[opp] / 10.0  # exact in sim; noisy at deployment
        out[:, 2] = rate / 3.0
        out[:, 3] = t / E.MAX_TIME
        out[:, 4] = eng.elixir[side] - np.floor(eng.elixir[side])
        out[:, 5] = eng.overtime
        hp6 = eng.e[batch.HP, :, :6]
        max6 = eng.e[batch.MAXHP, :, :6]
        frac6 = np.where(eng.alive[:, :6], hp6 / max6, F(0.0))
        out[:, 6:9] = frac6[:, 3 * side:3 * side + 3]
        out[:, 9:12] = frac6[:, 3 * opp:3 * opp + 3]
        out[:, 12] = eng.crowns[side] / 3.0
        out[:, 13] = eng.crowns[opp] / 3.0
        rows = np.arange(B)[:, None]
        cols = 14 + np.arange(4)[None, :] * cards.N_CARDS \
            + eng.cycles[side, :, :4]
        # F2: a slot mid-deal reads as all zeros (writing 0.0 at the card's
        # position is a no-op, so one masked scatter covers both cases)
        out[rows, cols] = (eng.deal_t[side] <= 0.0).astype(F)
        out[np.arange(B),
            14 + 4 * cards.N_CARDS + eng.cycles[side, :, 4]] = 1.0
        return out

    # --- stepping ---------------------------------------------------------------

    def _potential(self):
        """Side-0 view per match; side 1 is the negation."""
        eng = self.eng
        hp6 = eng.e[batch.HP, :, :6]
        max6 = eng.e[batch.MAXHP, :, :6]
        frac = np.where(eng.alive[:, :6], hp6 / max6, 0.0)
        towers = frac[:, :3].sum(axis=1) - frac[:, 3:].sum(axis=1)
        # float64 to match env.CREnv._potential exactly — see the note there
        return (W_CROWN * (eng.crowns[0] - eng.crowns[1]).astype(np.float64)
                + W_TOWER * towers.astype(np.float64)
                + W_ECON * self._econ().astype(np.float64))

    def _econ(self):
        """Elixir advantage per match: in hand plus still standing. Mirrors
        env.CREnv._econ exactly — change the two together (test_agreement)."""
        eng = self.eng
        units = eng.alive.copy()
        units[:, :E.N_TOWERS] = False
        val = np.where(units,
                       _COST[np.maximum(eng.card, 0)]
                       * eng.e[batch.HP] / np.maximum(eng.e[batch.MAXHP],
                                                      F(1e-6)), F(0.0))
        board0 = np.where(eng.side == 0, val, F(0.0)).sum(axis=1)
        board1 = np.where(eng.side == 1, val, F(0.0)).sum(axis=1)
        return (eng.elixir[0] + board0) - (eng.elixir[1] + board1)

    def step(self, a0, a1):
        eng = self.eng
        was_done = eng.done.copy()
        phi = self._potential()
        for side, actions in ((0, a0), (1, a1)):
            for b in np.nonzero((np.asarray(actions) != 0) & ~eng.done)[0]:
                slot, cx, cy = decode(side, int(actions[b]))
                eng.play_single(b, side, slot, cx, cy)
        leak = np.zeros((2, self.B))
        for _ in range(ACTION_EVERY_TICKS):
            if eng.done.all():
                break
            active = ~eng.done
            pre = eng.elixir.copy()
            t_next = (eng.tick_counts + 1) * 0.1
            rate = np.where(t_next >= 240.0, F(3.0),
                            np.where(t_next >= 120.0, F(2.0), F(1.0)))
            eng.tick()
            # 1e-6 swallows float32 rounding so "no leak" is exactly zero
            step_leak = np.maximum(0.0, rate * E.ELIXIR_PER_TICK
                                   - (eng.elixir - pre) - 1e-6)
            leak += np.where(active[None, :], step_leak, 0.0)
        dphi = self._potential() - phi
        r0 = dphi - W_LEAK * leak[0]
        r1 = -dphi - W_LEAK * leak[1]
        newly_done = eng.done & ~was_done  # terminal pays exactly once
        bonus = np.where(eng.winner == 0, TERMINAL,
                         np.where(eng.winner == 1, -TERMINAL, 0.0))
        r0 = r0 + np.where(newly_done, bonus, 0.0)
        r1 = r1 - np.where(newly_done, bonus, 0.0)
        done = eng.done.copy()
        # crowns snapshot BEFORE auto-reset — where done, these are the
        # finished match's final crowns (the trainer's offense metric)
        info = {"winner": eng.winner.copy(), "duration": eng.duration.copy(),
                "crowns": eng.crowns.copy()}
        if self.auto_reset and done.any():
            for b in np.nonzero(done)[0]:
                eng.reset_match(b)
        return (self.obs(0), self.obs(1)), (r0, r1), done, info
