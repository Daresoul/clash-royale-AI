"""Single-env baseline bots. Vectorised ports live in batch_bots.py and must
stay behaviourally identical — the statistical-equivalence half of
tests/test_agreement.py depends on it.

Both bots decide every 2 ticks (0.2 s, the env's action cadence).
ScriptedBot is deliberately simple but must stay a real signal floor above
RandomBot (README §8: it is the bootstrap opponent)."""

import numpy as np

from . import cards, engine as E
from .cards import BUILDING, SPELL, TROOP

ACTION_EVERY_TICKS = 2

# scripted placements, side-0 frame (side 1 mirrors y)
DEFENSE_BUILDING_SPOT = (9.0, 10.0)
BRIDGE_ATTACK_Y = 15.0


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
    """Deterministic: defend the deeper intruder, push the weaker lane at 8
    elixir with a win condition, dump the cheapest troop instead of leaking."""

    def __init__(self, side):
        self.side = side

    def maybe_play(self, eng):
        if eng.tick_count % ACTION_EVERY_TICKS:
            return
        s = self.side
        threat = self._deepest_intruder(eng)
        if threat >= 0:
            if self._defend(eng, threat):
                return
        if eng.elixir[s] >= 6.0 and self._chip_spell(eng):
            return
        if eng.elixir[s] >= 8.0:
            self._attack(eng)

    # --- helpers ------------------------------------------------------------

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

    def _defend(self, eng, threat):
        s = self.side
        hand = eng.cycle[s][:4]
        has_own_building = any(
            eng.alive[i] and eng.side[i] == s and eng.bldg[i]
            for i in range(E.N_TOWERS, E.MAX_E))
        if not has_own_building:
            for slot, cid in enumerate(hand):
                card = cards.CARDS[cid]
                if card.ctype == BUILDING and eng.elixir[s] >= card.cost:
                    bx, by = DEFENSE_BUILDING_SPOT
                    return eng.play(s, slot, bx, _mirror_y(s, by))
        x = min(max(float(eng.x[threat]), 1.0), E.ARENA_W - 1.0)
        y = float(eng.y[threat]) + (-2.0 if s == 0 else 2.0)
        y = min(max(y, 1.0), E.ARENA_H - 1.0)
        return self._play_cheapest_troop(eng, x, y)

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
        x, y = self._bridge_point(eng)
        hand = eng.cycle[s][:4]
        for slot, cid in enumerate(hand):  # win condition first
            card = cards.CARDS[cid]
            if card.building_only and eng.elixir[s] >= card.cost:
                return eng.play(s, slot, x, y)
        return self._play_cheapest_troop(eng, x, y)

    def _bridge_point(self, eng):
        """Attack the lane whose enemy princess tower is weakest."""
        s = self.side
        left, right = (4, 5) if s == 0 else (1, 2)
        hp_l = eng.hp[left] if eng.alive[left] else -1.0
        hp_r = eng.hp[right] if eng.alive[right] else -1.0
        bx = E.BRIDGES[0] if hp_l <= hp_r else E.BRIDGES[1]
        return float(bx), _mirror_y(s, BRIDGE_ATTACK_Y)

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
