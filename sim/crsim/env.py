"""Gym-style wrapper: observation encoding, action decode, action masking,
reward shaping. Perspective-flips the board for side 1 so both players always
see themselves at the bottom (without this, self-play learns the game twice).

Reward is potential-based (crown differential W_CROWN, tower-HP differential
W_TOWER, and elixir-economy differential W_ECON) so shaping does not change
the optimal policy, plus a small elixir-leak penalty and a +-3 terminal. Note
the leak penalty is deliberately NOT zero-sum; the shaped potential part is.

The W_ECON term counts elixir in hand PLUS elixir still standing on the board
(each living unit valued at its card's cost, scaled by remaining HP). A deploy
is therefore potential-neutral by construction (elixir -c, board +c), while a
unit dying costs its full cost — which is what prices losing units one at a
time and rewards trades that come out ahead.
"""

import numpy as np

from . import cards, engine as E
from .cards import SPELL, TROOP
from .engine import GRID_H, GRID_W, Engine

F = np.float32

N_SPATIAL = 11
N_SCALAR = 14 + 5 * cards.N_CARDS  # 104 at pool=18
CELLS = GRID_W * GRID_H
ACTION_EVERY_TICKS = 2  # 0.2 s -> 5 Hz decisions

W_CROWN = 1.0
W_TOWER = 0.5
W_LEAK = 0.002
W_ECON = 0.05   # per point of elixir advantage (hand + board), see docstring
TERMINAL = 3.0

# card cost per card id, for valuing units on the board in elixir terms
_CARD_COST = np.array([cards.CARDS[c].cost for c in range(cards.N_CARDS)],
                      dtype=F)

# spatial channels
CH_ALLY_GROUND, CH_ALLY_AIR, CH_ALLY_BLDG = 0, 1, 2
CH_ENEMY_GROUND, CH_ENEMY_AIR, CH_ENEMY_BLDG = 3, 4, 5
CH_ALLY_TOWER, CH_ENEMY_TOWER = 6, 7
CH_ALLY_DEPLOY, CH_ENEMY_DEPLOY = 8, 9
CH_DEPLOY_LEGAL = 10

# cell centres in the observer's frame, row-major over (gy, gx)
_GY, _GX = np.divmod(np.arange(CELLS), GRID_W)
_CX = _GX * 2 + 1.0
_CY = _GY * 2 + 1.0


def decode(side, action):
    """Flat action -> (slot, world_x, world_y); None for the no-op.
    Shared by CREnv and batch_env.BatchCREnv."""
    if action == 0:
        return None
    slot, cell = divmod(action - 1, CELLS)
    cx, cy = _CX[cell], _CY[cell]
    if side == 1:  # observer frame is the world rotated 180 degrees
        cx, cy = E.ARENA_W - cx, E.ARENA_H - cy
    return slot, cx, cy


class CREnv:
    N_ACTIONS = 1 + 4 * CELLS

    def __init__(self, deck0=None, deck1=None, seed=0, shuffle=True):
        deck0 = cards.DECK_HOG_CYCLE if deck0 is None else deck0
        deck1 = cards.DECK_HOG_CYCLE if deck1 is None else deck1
        self.eng = Engine(deck0, deck1, seed=seed, shuffle=shuffle)

    # --- actions -------------------------------------------------------------

    def decode(self, side, action):
        return decode(side, action)

    def _troop_legal_cells(self, side):
        """Troop/building deploy legality per cell, observer frame. Mirrors
        Engine.placement_ok exactly (the mask is the legality contract)."""
        if side == 0:
            wx, wy = _CX, _CY
        else:
            wx, wy = E.ARENA_W - _CX, E.ARENA_H - _CY
        own_half = wy < E.RIVER_Y if side == 0 else wy > E.RIVER_Y
        if side == 0:
            in_zone = (wy >= E.RIVER_Y) & (wy < 26.0)
        else:
            in_zone = (wy > 6.0) & (wy <= E.RIVER_Y)
        lane = np.where(wx < E.ARENA_W / 2, 0, 1)
        opened = np.array([self.eng.opened[side][0], self.eng.opened[side][1]])
        return own_half | (opened[lane] & in_zone)

    def action_mask(self, side):
        eng = self.eng
        mask = np.zeros(self.N_ACTIONS, dtype=bool)
        mask[0] = True
        if eng.done:
            return mask
        troop_cells = self._troop_legal_cells(side)
        for slot in range(4):
            if eng.deal_t[side][slot] > 0.0:  # F2: slot empty mid-deal
                continue
            card = cards.CARDS[eng.cycle[side][slot]]
            if eng.elixir[side] < card.cost:
                continue
            base = 1 + slot * CELLS
            if card.ctype == SPELL:
                mask[base:base + CELLS] = True
            else:
                mask[base:base + CELLS] = troop_cells
        return mask

    # --- observations ----------------------------------------------------------

    def obs(self, side):
        eng = self.eng
        sp = np.zeros((N_SPATIAL, GRID_H, GRID_W), dtype=F)
        for i in range(E.MAX_E):
            if not eng.alive[i]:
                continue
            gx = min(int(eng.x[i] // 2), GRID_W - 1)
            gy = min(int(eng.y[i] // 2), GRID_H - 1)
            ally = eng.side[i] == side
            frac = eng.hp[i] / eng.max_hp[i]
            if i < E.N_TOWERS:
                ch = CH_ALLY_TOWER if ally else CH_ENEMY_TOWER
            elif eng.bldg[i]:
                ch = CH_ALLY_BLDG if ally else CH_ENEMY_BLDG
            elif eng.fly[i]:
                ch = CH_ALLY_AIR if ally else CH_ENEMY_AIR
            else:
                ch = CH_ALLY_GROUND if ally else CH_ENEMY_GROUND
            sp[ch, gy, gx] += frac
            if eng.dep[i] > 0.0:
                dch = CH_ALLY_DEPLOY if ally else CH_ENEMY_DEPLOY
                sp[dch, gy, gx] += eng.dep[i]
        if side == 1:
            sp = np.ascontiguousarray(sp[:, ::-1, ::-1])
        sp[CH_DEPLOY_LEGAL] = self._troop_legal_cells(side) \
            .reshape(GRID_H, GRID_W)
        return sp, self._scalars(side)

    def _scalars(self, side):
        eng = self.eng
        opp = 1 - side
        out = np.zeros(N_SCALAR, dtype=F)
        rate = 3 if eng.t >= 240.0 else (2 if eng.t >= 120.0 else 1)
        out[0] = eng.elixir[side] / 10.0
        out[1] = eng.elixir[opp] / 10.0  # exact in sim; noisy at deployment
        out[2] = rate / 3.0
        out[3] = eng.t / E.MAX_TIME
        out[4] = eng.elixir[side] - np.floor(eng.elixir[side])
        out[5] = float(eng.overtime)
        for k, i in enumerate(range(3 * side, 3 * side + 3)):
            out[6 + k] = eng.hp[i] / eng.max_hp[i] if eng.alive[i] else 0.0
        for k, i in enumerate(range(3 * opp, 3 * opp + 3)):
            out[9 + k] = eng.hp[i] / eng.max_hp[i] if eng.alive[i] else 0.0
        out[12] = eng.crowns[side] / 3.0
        out[13] = eng.crowns[opp] / 3.0
        for slot in range(4):
            if eng.deal_t[side][slot] <= 0.0:  # F2: empty slot = all zeros
                out[14 + slot * cards.N_CARDS + eng.cycle[side][slot]] = 1.0
        out[14 + 4 * cards.N_CARDS + eng.cycle[side][4]] = 1.0
        return out

    # --- stepping ---------------------------------------------------------------

    def _potential(self):
        """Side-0 view; side 1 is the negation."""
        eng = self.eng
        frac = np.where(eng.alive[:6], eng.hp[:6] / eng.max_hp[:6], 0.0)
        towers = frac[:3].sum() - frac[3:].sum()
        # float64 explicitly: eng.crowns is a python list here but an ndarray
        # in batch_env, and python scalars are weakly typed under NEP 50 — so
        # without the cast this side computes in float32 and the two drift by
        # ~1 float32 ulp (test_batch_env pins them to 1e-9).
        return (W_CROWN * np.float64(eng.crowns[0] - eng.crowns[1])
                + W_TOWER * np.float64(towers)
                + W_ECON * np.float64(self._econ()))

    def _econ(self):
        """Elixir advantage: in hand plus still standing. Towers are excluded
        (they are not bought), and dead slots contribute 0 because `alive`
        gates them — card id is -1/-2 for towers, hence the clamp."""
        eng = self.eng
        units = eng.alive.copy()
        units[:E.N_TOWERS] = False
        # float32 throughout, and both sides summed over the FULL entity axis
        # (zeros included) so numpy's pairwise summation groups identically to
        # batch_env's per-row sum — otherwise the two drift by ~1e-9.
        val = np.where(units,
                       _CARD_COST[np.maximum(eng.card, 0)]
                       * eng.hp / np.maximum(eng.max_hp, F(1e-6)), F(0.0))
        board0 = np.where(eng.side == 0, val, F(0.0)).sum()
        board1 = np.where(eng.side == 1, val, F(0.0)).sum()
        return (eng.elixir[0] + board0) - (eng.elixir[1] + board1)

    def step(self, a0, a1):
        eng = self.eng
        was_done = eng.done
        phi = self._potential()
        for side, action in ((0, a0), (1, a1)):
            decoded = self.decode(side, action)
            if decoded is not None:
                eng.play(side, *decoded)
        leak = np.zeros(2)
        for _ in range(ACTION_EVERY_TICKS):
            if eng.done:
                break
            pre = eng.elixir.copy()
            next_t = (eng.tick_count + 1) * 0.1
            rate = 3 if next_t >= 240.0 else (2 if next_t >= 120.0 else 1)
            eng.tick()
            # 1e-6 swallows float32 rounding so "no leak" is exactly zero
            leak += np.maximum(0.0, F(rate) * E.ELIXIR_PER_TICK
                               - (eng.elixir - pre) - 1e-6)
        dphi = self._potential() - phi
        r0 = dphi - W_LEAK * leak[0]
        r1 = -dphi - W_LEAK * leak[1]
        # terminal pays exactly once, on the transition step
        if eng.done and not was_done and eng.winner in (0, 1):
            bonus = TERMINAL if eng.winner == 0 else -TERMINAL
            r0 += bonus
            r1 -= bonus
        return (self.obs(0), self.obs(1)), (float(r0), float(r1)), \
            eng.done, {"winner": eng.winner, "t": eng.t}
