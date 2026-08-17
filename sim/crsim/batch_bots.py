"""Vectorised ports of bots.py. Must stay behaviourally identical to the
single-env bots — the statistical-equivalence half of tests/test_agreement.py
depends on it. Detection is vectorised; the sparse plays themselves go
through play_single per match."""

import numpy as np

from . import batch, cards, engine as E
from .bots import (ACTION_EVERY_TICKS, ATTACK_MAX, ATTACK_MIN,
                   BRIDGE_ATTACK_Y, CHIP_ELIXIR, CHIP_PROB,
                   DEFENSE_BUILDING_SPOT, JITTER, LANE_SWITCH_PROB,
                   SUPPORT_Y, _mirror_y)
from .cards import BUILDING, SPELL, TROOP


class BatchRandomBot:
    def __init__(self, side, seed=0, play_prob=0.3):
        self.side = side
        self.rng = np.random.default_rng(seed)
        self.play_prob = play_prob

    def maybe_play(self, benv):
        if benv.tick_count % ACTION_EVERY_TICKS:
            return
        s = self.side
        B = benv.B
        gate = self.rng.random(B) < self.play_prob
        slots = self.rng.integers(4, size=B)
        gxs = self.rng.integers(E.GRID_W, size=B)
        gys_troop = self.rng.integers(E.GRID_H // 2, size=B) \
            + (0 if s == 0 else 8)
        gys_spell = self.rng.integers(E.GRID_H, size=B)
        for b in np.nonzero(gate & ~benv.done)[0]:
            slot = int(slots[b])
            card = cards.CARDS[int(benv.cycles[s, b, slot])]
            if benv.elixir[s, b] < card.cost:
                continue
            gy = gys_spell[b] if card.ctype == SPELL else gys_troop[b]
            benv.play_single(b, s, slot, gxs[b] * 2 + 1.0, gy * 2 + 1.0)


class BatchScriptedBot:
    """Port of bots.ScriptedBot v2; same decisions, batch state access."""

    def __init__(self, side, seed=0):
        self.side = side
        self.rng = np.random.default_rng(seed)
        self._last_bx = None  # (B,) lazily sized on first call

    def maybe_play(self, benv, only=None):
        """only: optional index array of matches this bot is responsible for.
        Default None = every match, which is the original behaviour and what
        the agreement tests exercise. The league trainer uses it to give each
        match its OWN opponent for the whole episode."""
        if benv.tick_count % ACTION_EVERY_TICKS:
            return
        if self._last_bx is None:
            self._last_bx = np.full(benv.B, float(E.BRIDGES[0]))
        s = self.side
        y = benv.e[batch.Y]
        units = benv.alive & (benv.side != s) & ~benv.bldg
        on_own = (y < E.RIVER_Y) if s == 0 else (y > E.RIVER_Y)
        depth = np.where(units & on_own,
                         (E.RIVER_Y - y) if s == 0 else (y - E.RIVER_Y),
                         -np.inf)
        threat = np.where(depth.max(axis=1) > -np.inf,
                          depth.argmax(axis=1), -1)
        act = ~benv.done
        if only is not None:
            sel = np.zeros(benv.B, dtype=bool)
            sel[only] = True
            act = act & sel
        for b in np.nonzero(act)[0]:
            self._decide(benv, b, int(threat[b]))

    def _decide(self, benv, b, threat):
        s = self.side
        if threat >= 0 and self._defend(benv, b, threat):
            return
        if benv.elixir[s, b] >= CHIP_ELIXIR and self.rng.random() < CHIP_PROB \
                and self._chip_spell(benv, b):
            return
        if benv.elixir[s, b] >= ATTACK_MIN \
                and benv.elixir[s, b] >= self.rng.uniform(ATTACK_MIN, ATTACK_MAX):
            if self._attack(benv, b) and benv.elixir[s, b] >= 2.0:
                sx, sy = self._jitter(float(self._last_bx[b]),
                                      _mirror_y(s, SUPPORT_Y))
                self._play_cheapest_troop(benv, b, sx, sy)

    # --- helpers ------------------------------------------------------------

    def _jitter(self, x, y):
        jx, jy = self.rng.uniform(-JITTER, JITTER, 2)
        x = min(max(x + jx, 0.5), E.ARENA_W - 0.5)
        y = y + jy
        if self.side == 0:
            y = min(max(y, 0.5), E.RIVER_Y - 0.5)
        else:
            y = min(max(y, E.RIVER_Y + 0.5), E.ARENA_H - 0.5)
        return x, y

    def _has_own_building(self, benv, b):
        s = self.side
        return bool(np.any(
            benv.alive[b, E.N_TOWERS:]
            & (benv.side[b, E.N_TOWERS:] == s)
            & benv.bldg[b, E.N_TOWERS:]))

    def _defend(self, benv, b, threat):
        s = self.side
        threat_flies = bool(benv.fly[b, threat])
        if not threat_flies and not self._has_own_building(benv, b):
            for slot in range(4):
                card = cards.CARDS[int(benv.cycles[s, b, slot])]
                if card.ctype == BUILDING and benv.elixir[s, b] >= card.cost:
                    bx, by = self._jitter(DEFENSE_BUILDING_SPOT[0],
                                          _mirror_y(s, DEFENSE_BUILDING_SPOT[1]))
                    return benv.play_single(b, s, slot, bx, by)
        x = min(max(float(benv.e[batch.X, b, threat]), 1.0), E.ARENA_W - 1.0)
        yv = float(benv.e[batch.Y, b, threat]) + (-2.0 if s == 0 else 2.0)
        x, yv = self._jitter(x, yv)
        if threat_flies and self._play_air_capable(benv, b, x, yv):
            return True
        return self._play_cheapest_troop(benv, b, x, yv)

    def _play_air_capable(self, benv, b, x, y):
        s = self.side
        best_slot, best_cost = -1, 99
        for slot in range(4):
            card = cards.CARDS[int(benv.cycles[s, b, slot])]
            if card.ctype == TROOP and card.targets_air \
                    and card.cost < best_cost and benv.elixir[s, b] >= card.cost:
                best_slot, best_cost = slot, card.cost
        if best_slot < 0:
            return False
        return benv.play_single(b, s, best_slot, x, y)

    def _chip_spell(self, benv, b):
        s = self.side
        for slot in range(4):
            card = cards.CARDS[int(benv.cycles[s, b, slot])]
            if card.ctype == SPELL and benv.elixir[s, b] >= card.cost:
                tx, ty = self._weakest_enemy_tower(benv, b)
                return benv.play_single(b, s, slot, tx, ty)
        return False

    def _weakest_enemy_tower(self, benv, b):
        enemy = 1 - self.side
        best, best_hp = 3 * enemy, np.inf
        for i in (3 * enemy + 1, 3 * enemy + 2):
            if benv.alive[b, i] and benv.e[batch.HP, b, i] < best_hp:
                best, best_hp = i, benv.e[batch.HP, b, i]
        return float(benv.e[batch.X, b, best]), float(benv.e[batch.Y, b, best])

    def _attack(self, benv, b):
        s = self.side
        bx, by = self._bridge_point(benv, b)
        x, y = self._jitter(bx, by)
        for slot in range(4):
            card = cards.CARDS[int(benv.cycles[s, b, slot])]
            if card.building_only and benv.elixir[s, b] >= card.cost:
                return benv.play_single(b, s, slot, x, y)
        return self._play_cheapest_troop(benv, b, x, y)

    def _bridge_point(self, benv, b):
        s = self.side
        if self.rng.random() < LANE_SWITCH_PROB:
            bx = float(self.rng.choice(E.BRIDGES))
        else:
            left, right = (4, 5) if s == 0 else (1, 2)
            hp_l = benv.e[batch.HP, b, left] if benv.alive[b, left] else -1.0
            hp_r = benv.e[batch.HP, b, right] if benv.alive[b, right] else -1.0
            bx = float(E.BRIDGES[0] if hp_l <= hp_r else E.BRIDGES[1])
        self._last_bx[b] = bx
        return bx, _mirror_y(s, BRIDGE_ATTACK_Y)

    def _play_cheapest_troop(self, benv, b, x, y):
        s = self.side
        best_slot, best_cost = -1, 99
        for slot in range(4):
            card = cards.CARDS[int(benv.cycles[s, b, slot])]
            if card.ctype == TROOP and card.cost < best_cost \
                    and benv.elixir[s, b] >= card.cost:
                best_slot, best_cost = slot, card.cost
        if best_slot < 0:
            return False
        return benv.play_single(b, s, best_slot, x, y)
