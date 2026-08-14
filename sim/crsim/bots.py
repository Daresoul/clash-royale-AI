"""Single-env baseline bots. Vectorised ports live in batch_bots.py and must
stay behaviourally identical — the statistical-equivalence half of
tests/test_agreement.py depends on it. Change them together.

Both bots decide every 2 ticks (0.2 s, the env's action cadence).

ScriptedBot v2: still rule-based, but seeded-random where predictability
would let a policy exploit a fixed pattern — placement jitter, occasional
lane switches, variable attack timing, probabilistic spell chip — plus
air-aware defense and a support card behind the win condition. Deterministic
given (seed, opponent), so tests stay reproducible."""

import numpy as np

from . import cards, engine as E
from .cards import BUILDING, SPELL, TROOP

ACTION_EVERY_TICKS = 2

# scripted placements, side-0 frame (side 1 mirrors y)
DEFENSE_BUILDING_SPOT = (9.0, 10.0)
BRIDGE_ATTACK_Y = 15.0
SUPPORT_Y = 12.5

CHIP_ELIXIR = 6.0        # may chip-spell from here...
CHIP_PROB = 0.7          # ...with this probability
ATTACK_MIN = 7.0         # attack threshold drawn per decision
ATTACK_MAX = 9.5         #   from uniform[ATTACK_MIN, ATTACK_MAX]
LANE_SWITCH_PROB = 0.2   # sometimes attack the healthier lane instead
JITTER = 1.0             # placement noise, tiles


def _mirror_y(side, y):
    return y if side == 0 else E.ARENA_H - y


class RandomBot:
    def __init__(self, side, seed=0, play_prob=0.3):
        self.side = side
        self.rng = np.random.default_rng(seed)
        self.play_prob = play_prob

    def maybe_play(self, eng):
        if eng.tick_count % ACTION_EVERY_TICKS:
            return
        if self.rng.random() >= self.play_prob:
            return
        s = self.side
        slot = int(self.rng.integers(4))
        card = cards.CARDS[eng.cycle[s][slot]]
        if eng.elixir[s] < card.cost:
            return
        gx = int(self.rng.integers(E.GRID_W))
        if card.ctype == SPELL:
            gy = int(self.rng.integers(E.GRID_H))
        else:  # own half only, so the attempt is always zone-legal
            gy = int(self.rng.integers(E.GRID_H // 2)) + (0 if s == 0 else 8)
        eng.play(s, slot, gx * 2 + 1.0, gy * 2 + 1.0)


class ScriptedBot:
    """Defend the deepest intruder (air-aware), chip the weakest tower near
    the cap (probabilistically), push a randomly-timed win condition at a
    mostly-weakest lane, and support it with a cheap troop."""

    def __init__(self, side, seed=0):
        self.side = side
        self.rng = np.random.default_rng(seed)
        self._last_bx = float(E.BRIDGES[0])

    def maybe_play(self, eng):
        if eng.tick_count % ACTION_EVERY_TICKS:
            return
        s = self.side
        threat = self._deepest_intruder(eng)
        if threat >= 0 and self._defend(eng, threat):
            return
        if eng.elixir[s] >= CHIP_ELIXIR and self.rng.random() < CHIP_PROB \
                and self._chip_spell(eng):
            return
        if eng.elixir[s] >= ATTACK_MIN \
                and eng.elixir[s] >= self.rng.uniform(ATTACK_MIN, ATTACK_MAX):
            if self._attack(eng) and eng.elixir[s] >= 2.0:
                sx, sy = self._jitter(self._last_bx, _mirror_y(s, SUPPORT_Y))
                self._play_cheapest_troop(eng, sx, sy)

    # --- helpers ------------------------------------------------------------

    def _jitter(self, x, y):
        """Placement noise, clipped to the arena and to our own half."""
        jx, jy = self.rng.uniform(-JITTER, JITTER, 2)
        x = min(max(x + jx, 0.5), E.ARENA_W - 0.5)
        y = y + jy
        if self.side == 0:
            y = min(max(y, 0.5), E.RIVER_Y - 0.5)
        else:
            y = min(max(y, E.RIVER_Y + 0.5), E.ARENA_H - 0.5)
        return x, y

    def _deepest_intruder(self, eng):
        s = self.side
        best, best_depth = -1, -1.0
        for i in range(E.N_TOWERS, E.MAX_E):
            if not eng.alive[i] or eng.side[i] == s or eng.bldg[i]:
                continue
            on_own = eng.y[i] < E.RIVER_Y if s == 0 else eng.y[i] > E.RIVER_Y
            if not on_own:
                continue
            depth = E.RIVER_Y - eng.y[i] if s == 0 else eng.y[i] - E.RIVER_Y
            if depth > best_depth:
                best, best_depth = i, depth
        return best

    def _has_own_building(self, eng):
        s = self.side
        return any(eng.alive[i] and eng.side[i] == s and eng.bldg[i]
                   for i in range(E.N_TOWERS, E.MAX_E))

    def _defend(self, eng, threat):
        s = self.side
        threat_flies = bool(eng.fly[threat])
        # a building pulls ground attackers; useless against air
        if not threat_flies and not self._has_own_building(eng):
            for slot, cid in enumerate(eng.cycle[s][:4]):
                card = cards.CARDS[cid]
                if card.ctype == BUILDING and eng.elixir[s] >= card.cost:
                    bx, by = self._jitter(DEFENSE_BUILDING_SPOT[0],
                                          _mirror_y(s, DEFENSE_BUILDING_SPOT[1]))
                    return eng.play(s, slot, bx, by)
        x = min(max(float(eng.x[threat]), 1.0), E.ARENA_W - 1.0)
        y = float(eng.y[threat]) + (-2.0 if s == 0 else 2.0)
        x, y = self._jitter(x, y)
        if threat_flies and self._play_air_capable(eng, x, y):
            return True
        return self._play_cheapest_troop(eng, x, y)

    def _play_air_capable(self, eng, x, y):
        """Cheapest affordable troop that can actually hit a flyer."""
        s = self.side
        best_slot, best_cost = -1, 99
        for slot, cid in enumerate(eng.cycle[s][:4]):
            card = cards.CARDS[cid]
            if card.ctype == TROOP and card.targets_air \
                    and card.cost < best_cost and eng.elixir[s] >= card.cost:
                best_slot, best_cost = slot, card.cost
        if best_slot < 0:
            return False
        return eng.play(s, best_slot, x, y)

    def _chip_spell(self, eng):
        """Near the cap, spend a spell on the weakest enemy tower — steady
        chip damage instead of leaking, and it wins HP tie-breaks."""
        s = self.side
        for slot, cid in enumerate(eng.cycle[s][:4]):
            card = cards.CARDS[cid]
            if card.ctype == SPELL and eng.elixir[s] >= card.cost:
                tx, ty = self._weakest_enemy_tower(eng)
                return eng.play(s, slot, tx, ty)
        return False

    def _weakest_enemy_tower(self, eng):
        enemy = 1 - self.side
        best, best_hp = 3 * enemy, np.inf  # king if both princesses are down
        for i in (3 * enemy + 1, 3 * enemy + 2):
            if eng.alive[i] and eng.hp[i] < best_hp:
                best, best_hp = i, eng.hp[i]
        return float(eng.x[best]), float(eng.y[best])

    def _attack(self, eng):
        s = self.side
        bx, by = self._bridge_point(eng)
        x, y = self._jitter(bx, by)
        for slot, cid in enumerate(eng.cycle[s][:4]):  # win condition first
            card = cards.CARDS[cid]
            if card.building_only and eng.elixir[s] >= card.cost:
                return eng.play(s, slot, x, y)
        return self._play_cheapest_troop(eng, x, y)

    def _bridge_point(self, eng):
        """Mostly the lane whose enemy princess tower is weakest; sometimes
        the other one, so defenders cannot camp a single lane."""
        s = self.side
        if self.rng.random() < LANE_SWITCH_PROB:
            bx = float(self.rng.choice(E.BRIDGES))
        else:
            left, right = (4, 5) if s == 0 else (1, 2)
            hp_l = eng.hp[left] if eng.alive[left] else -1.0
            hp_r = eng.hp[right] if eng.alive[right] else -1.0
            bx = float(E.BRIDGES[0] if hp_l <= hp_r else E.BRIDGES[1])
        self._last_bx = bx
        return bx, _mirror_y(s, BRIDGE_ATTACK_Y)

    def _play_cheapest_troop(self, eng, x, y):
        s = self.side
        best_slot, best_cost = -1, 99
        for slot, cid in enumerate(eng.cycle[s][:4]):
            card = cards.CARDS[cid]
            if card.ctype == TROOP and card.cost < best_cost \
                    and eng.elixir[s] >= card.cost:
                best_slot, best_cost = slot, card.cost
        if best_slot < 0:
            return False
        return eng.play(s, best_slot, x, y)
