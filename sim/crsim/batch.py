"""Batched engine: B matches in lockstep, (NCOL, B, E) column-major layout.

What training should use. Validated against engine.py (the oracle) by
tests/test_agreement.py — run that after ANY mechanics change to either
engine.

The layout makes e[HP] a contiguous (B, E) array, which is what allows
in-place scatter-add (np.add.at on a reshaped view) to work without copying
(README §2.4). Every formula matches engine.py verbatim — float32 throughout,
simultaneous (Jacobi) movement, damage accumulated in ascending entity-index
order, lowest-free-non-tower slot allocation, argmin first-index tie-breaks.

Known fidelity gaps (README §6, deliberate): waypoint pathing only (no
routing around buildings; body-blocking emerges from collision), no
stun/slow/knockback yet, no spawner or charge mechanics. Collision v1:
troop-troop soft separation, mass-weighted; buildings/towers get bodies
when edge-based ranges land.
"""

import numpy as np

from . import cards, engine as E
from .cards import SPELL

F = np.float32

# float column indices into e[NCOL, B, MAX_E]
(X, Y, HP, MAXHP, DMG, HSPD, RNG, SPD, CD, DEP, RT, LIFE, RAD,
 SIG, MASS, SPL, STUN, HSTUN, SLOWT, DDMG, DRAD, DSLOW,
 SPWT, SPWP, DECAY, FHIT) = range(26)
NCOL = 26

MAX_E = E.MAX_E
NT = E.N_TOWERS

# CYCLE_PERM[slot][k] = which old cycle position feeds new position k.
# Real CR refills the *played slot in place* from the queue head, shifts the
# queue, and sends the played card to the back; the other three hand slots do
# not move. Written out explicitly because getting this wrong silently
# desynchronises which cards the policy thinks it holds (README §5).
CYCLE_PERM = np.array([
    [4, 1, 2, 3, 5, 6, 7, 0],
    [0, 4, 2, 3, 5, 6, 7, 1],
    [0, 1, 4, 3, 5, 6, 7, 2],
    [0, 1, 2, 4, 5, 6, 7, 3],
], dtype=np.int64)


class BatchEngine:
    def __init__(self, B, deck0, deck1, seed=0, shuffle=True):
        self.B = B
        self.rng = np.random.default_rng(seed)
        self.tick_count = 0  # global counter: bot/env cadence only
        # per-match clocks — auto-resetting rollouts mix match phases in one
        # batch, so elixir rate, overtime and end checks all key off these
        self.tick_counts = np.zeros(B, dtype=np.int64)
        self._decks = [np.array(deck0, dtype=np.int64),
                       np.array(deck1, dtype=np.int64)]
        self._shuffle = shuffle
        self.done = np.zeros(B, dtype=bool)
        self.winner = np.full(B, -2, dtype=np.int8)
        self.overtime = np.zeros(B, dtype=bool)
        self.duration = np.zeros(B, dtype=np.float64)
        self.crowns = np.zeros((2, B), dtype=np.int64)
        self.elixir = np.full((2, B), E.ELIXIR_START, dtype=F)
        self.deal_t = np.zeros((2, B, 4), dtype=F)  # F2
        # F5: in-flight spells, fixed queue per match; seq preserves cast
        # order so same-tick landings apply in engine.py's list order
        self.PMAX = E.Engine.MAX_PENDING
        self.p_t = np.zeros((B, self.PMAX), dtype=F)
        self.p_cid = np.full((B, self.PMAX), -1, dtype=np.int32)
        self.p_side = np.zeros((B, self.PMAX), dtype=np.int8)
        self.p_x = np.zeros((B, self.PMAX), dtype=F)
        self.p_y = np.zeros((B, self.PMAX), dtype=F)
        self.p_seq = np.zeros((B, self.PMAX), dtype=np.int64)
        self.p_ctr = np.zeros(B, dtype=np.int64)
        self.king_active = np.zeros((2, B), dtype=bool)
        self.opened = np.zeros((2, 2, B), dtype=bool)  # [side][lane][b]

        self._rows = np.arange(B)[:, None]  # for gather-by-target indexing
        self.e = np.zeros((NCOL, B, MAX_E), dtype=F)
        self.alive = np.zeros((B, MAX_E), dtype=bool)
        self.side = np.zeros((B, MAX_E), dtype=np.int32)
        self.card = np.full((B, MAX_E), -1, dtype=np.int32)
        self.tgt = np.full((B, MAX_E), -1, dtype=np.int32)
        self.fly = np.zeros((B, MAX_E), dtype=bool)
        self.tair = np.zeros((B, MAX_E), dtype=bool)
        self.bldg = np.zeros((B, MAX_E), dtype=bool)
        self.bonly = np.zeros((B, MAX_E), dtype=bool)
        self.kami = np.zeros((B, MAX_E), dtype=bool)
        self.dspawn_cid = np.full((B, MAX_E), -1, dtype=np.int32)
        self.dspawn_n = np.zeros((B, MAX_E), dtype=np.int32)
        self.spawn_cid = np.full((B, MAX_E), -1, dtype=np.int32)  # B6
        self.spawn_n = np.zeros((B, MAX_E), dtype=np.int32)
        self.inrng = np.zeros((B, MAX_E), dtype=bool)   # F4
        self.jump = np.zeros((B, MAX_E), dtype=bool)    # F6
        self.hardlock = np.zeros((B, MAX_E), dtype=bool)  # F1

        self.cycles = np.zeros((2, B, 8), dtype=np.int64)
        for b in range(B):
            self.reset_match(b)

    def reset_match(self, b):
        """Reinitialise match b in place (auto-reset for training rollouts).
        Other matches are untouched; the fresh match starts at t=0."""
        self.done[b] = False
        self.winner[b] = -2
        self.overtime[b] = False
        self.duration[b] = 0.0
        self.tick_counts[b] = 0
        self.crowns[:, b] = 0
        self.elixir[:, b] = E.ELIXIR_START
        self.deal_t[:, b] = 0.0
        self.p_cid[b] = -1
        self.p_t[b] = 0.0
        self.p_ctr[b] = 0
        self.king_active[:, b] = False
        self.opened[:, :, b] = False
        self.alive[b] = False
        self.e[:, b] = 0.0
        self.side[b] = 0
        self.card[b] = -1
        self.tgt[b] = -1
        self.fly[b] = False
        self.tair[b] = False
        self.bldg[b] = False
        self.bonly[b] = False
        self.kami[b] = False
        self.dspawn_cid[b] = -1
        self.dspawn_n[b] = 0
        self.spawn_cid[b] = -1
        self.spawn_n[b] = 0
        self.inrng[b] = False
        self.jump[b] = False
        self.hardlock[b] = False
        for i, (tx, ty) in enumerate(E.TOWER_POS):
            tower = cards.TOWER_KING if i % 3 == 0 else cards.TOWER_PRINCESS
            s = 0 if i < 3 else 1
            self._init_entity(b, i, s, -1 if i % 3 == 0 else -2, tx, ty, tower)
        for s in range(2):
            order = self._decks[s]
            if self._shuffle:
                order = order[self.rng.permutation(8)]
            self.cycles[s, b] = order

    # --- deploy ---------------------------------------------------------

    def _init_entity(self, b, i, s, cid, ex, ey, stats):
        self.alive[b, i] = True
        self.side[b, i] = s
        self.card[b, i] = cid
        self.e[X, b, i] = F(ex)
        self.e[Y, b, i] = F(ey)
        self.e[HP, b, i] = F(stats.hp)
        self.e[MAXHP, b, i] = F(stats.hp)
        self.e[DMG, b, i] = F(stats.dmg)
        self.e[HSPD, b, i] = F(stats.hitspeed)
        self.e[RNG, b, i] = F(stats.range)
        self.e[SPD, b, i] = F(stats.speed)
        self.e[CD, b, i] = F(0.0)
        self.e[DEP, b, i] = F(stats.deploy_time)
        self.e[RT, b, i] = F(0.0)
        self.e[LIFE, b, i] = F(stats.lifetime)
        self.e[DECAY, b, i] = (F(stats.hp) * E.DT / F(stats.lifetime)
                               if stats.lifetime > 0 else F(0.0))
        self.e[RAD, b, i] = F(stats.body)
        self.e[SIG, b, i] = F(stats.sight)
        self.e[MASS, b, i] = F(stats.mass)
        self.e[SPL, b, i] = F(stats.splash)
        self.e[STUN, b, i] = F(0.0)
        self.e[HSTUN, b, i] = F(stats.stun)
        self.kami[b, i] = stats.kamikaze
        self.e[SLOWT, b, i] = F(0.0)
        self.e[DDMG, b, i] = F(stats.death_dmg)
        self.e[DRAD, b, i] = F(stats.death_radius)
        self.e[DSLOW, b, i] = F(stats.death_slow)
        self.dspawn_cid[b, i] = stats.death_spawn_cid
        self.dspawn_n[b, i] = stats.death_spawn_count
        self.spawn_cid[b, i] = stats.spawn_cid
        self.spawn_n[b, i] = stats.spawn_count
        self.e[SPWP, b, i] = F(stats.spawn_pause)
        self.e[SPWT, b, i] = F(stats.spawn_pause)  # first wave one pause in
        self.e[FHIT, b, i] = F(stats.first_hit)
        self.inrng[b, i] = False
        self.jump[b, i] = stats.jumps_river
        self.hardlock[b, i] = False
        self.tgt[b, i] = -1
        self.fly[b, i] = stats.flying
        self.tair[b, i] = stats.targets_air
        self.bldg[b, i] = stats.ctype == cards.BUILDING
        self.bonly[b, i] = stats.building_only

    def _free_slot(self, b):
        free = ~self.alive[b, NT:]
        if not free.any():
            return -1
        return NT + int(np.argmax(free))  # lowest free non-tower slot

    def spawn_single(self, b, s, cid, ex, ey):
        i = self._free_slot(b)
        if i < 0:
            return -1
        self._init_entity(b, i, s, cid, ex, ey, cards.CARDS[cid])
        return i

    def placement_ok_single(self, b, s, card, ex, ey):
        if not (0.0 <= ex <= E.ARENA_W and 0.0 <= ey <= E.ARENA_H):
            return False
        if card.ctype == SPELL:
            return True
        own_half = ey < E.RIVER_Y if s == 0 else ey > E.RIVER_Y
        if own_half:
            return True
        lane = 0 if ex < E.ARENA_W / 2 else 1
        if not self.opened[s, lane, b]:
            return False
        if s == 0:
            return E.RIVER_Y <= ey < 26.0
        return 6.0 < ey <= E.RIVER_Y

    def play_single(self, b, s, slot, ex, ey):
        if self.done[b]:
            return False
        if self.deal_t[s, b, slot] > 0.0:  # F2: slot is empty mid-deal
            return False
        cid = int(self.cycles[s, b, slot])
        card = cards.CARDS[cid]
        if self.elixir[s, b] < card.cost:
            return False
        if not self.placement_ok_single(b, s, card, ex, ey):
            return False
        self.elixir[s, b] = self.elixir[s, b] - F(card.cost)
        self.cycles[s, b] = self.cycles[s, b][CYCLE_PERM[slot]]
        self.deal_t[s, b, slot] = (E.DEAL_CD
                                   if self.tick_counts[b] * 0.1 < 120.0
                                   else E.DEAL_CD_FAST)
        if card.ctype == SPELL:
            self._cast_spell(b, s, card, F(ex), F(ey))
        else:
            for k in range(card.count):
                ox, oy = E.FORMATION[k]
                ux = min(max(ex + ox, 0.0), E.ARENA_W)
                uy = min(max(ey + oy, 0.0), E.ARENA_H)
                self.spawn_single(b, s, cid, ux, uy)
        return True

    def _cast_spell(self, b, s, card, ex, ey):
        """F5 twin of engine.Engine._cast_spell: enqueue travel-time
        spells (launch = own king tower), apply instant ones directly."""
        if card.proj_speed > 0.0:
            free = np.nonzero(self.p_cid[b] < 0)[0]
            if free.size:
                slot = int(free[0])
                kx, ky = E.TOWER_POS[0] if s == 0 else E.TOWER_POS[3]
                dx = F(ex) - F(kx)
                dy = F(ey) - F(ky)
                d = np.sqrt(dx * dx + dy * dy)
                self.p_t[b, slot] = d / F(card.proj_speed)
                self.p_cid[b, slot] = card.cid
                self.p_side[b, slot] = s
                self.p_x[b, slot] = F(ex)
                self.p_y[b, slot] = F(ey)
                self.p_seq[b, slot] = self.p_ctr[b]
                self.p_ctr[b] += 1
                return
        self._apply_spell(b, s, card, ex, ey)

    def _spells(self, act):
        """Advance in-flight spells; land expiring ones in cast order."""
        live = (self.p_cid >= 0) & act[:, None]
        if not live.any():
            return
        self.p_t = np.where(live, self.p_t - E.DT, self.p_t)
        exp = live & (self.p_t <= 0.0)
        if exp.any():
            entries = sorted(zip(*np.nonzero(exp)),
                             key=lambda bs: (bs[0],
                                             self.p_seq[bs[0], bs[1]]))
            for b, slot in entries:
                b, slot = int(b), int(slot)
                self._apply_spell(b, int(self.p_side[b, slot]),
                                  cards.CARDS[int(self.p_cid[b, slot])],
                                  self.p_x[b, slot], self.p_y[b, slot])
                self.p_cid[b, slot] = -1

    def _apply_spell(self, b, s, card, ex, ey):
        r2 = F(card.radius) * F(card.radius)
        dx = self.e[X, b] - ex
        dy = self.e[Y, b] - ey
        hit = self.alive[b] & (self.side[b] != s) & (dx * dx + dy * dy <= r2)
        dmg = np.full(MAX_E, F(card.dmg), dtype=F)
        dmg[:NT] = F(card.dmg) * F(card.crown_factor)
        self.e[HP, b] = np.where(hit, self.e[HP, b] - dmg, self.e[HP, b])
        if card.stun > 0.0:  # B2: Zap stun (air included)
            self.e[STUN, b] = np.where(
                hit, np.maximum(self.e[STUN, b], F(card.stun)),
                self.e[STUN, b])

    # --- tick -----------------------------------------------------------

    def tick(self):
        self.tick_count += 1
        if self.done.all():
            return
        act = ~self.done
        self.tick_counts[act] += 1
        t = self.tick_counts * 0.1  # (B,) float64, matches engine.py's t

        # x2 after 2:00 of regulation; x3 only in the LAST minute of
        # overtime (Nov-2019 rule — NOT the whole overtime)
        rate = np.where(t >= 240.0, F(3.0),
                        np.where(t >= 120.0, F(2.0), F(1.0))).astype(F)
        new_el = np.minimum(self.elixir + rate * E.ELIXIR_PER_TICK,
                            E.ELIXIR_CAP)
        self.elixir = np.where(act, new_el, self.elixir)
        self.deal_t = np.where(act[None, :, None],
                               np.maximum(self.deal_t - E.DT, F(0.0)),
                               self.deal_t)

        self._spells(act)
        al = self.alive & act[:, None]
        self._timers(al)
        self._spawners(al)
        # recompute after _spawners: same-tick wave units must be visible
        # to collision (engine.py reads live alive) — with the stale mask
        # they collide in one engine and not the other on their spawn tick
        al = self.alive & act[:, None]
        self._king_activation(act)
        active_e = al & (self.e[DEP] <= 0.0)  # post-decrement, like engine.py
        self._retarget(active_e)
        self._movement(active_e)
        self._collision(al)
        self._attacks(active_e)
        self._deaths(act)
        self._end_check(act)

    def _timers(self, al):
        stunned = al & (self.e[STUN] > 0.0)  # ticks even while deploying;
        # clamped at 0 so the timer never rests at a negative epsilon
        # (engine.py clamps identically — state must match bit-exactly)
        self.e[STUN] = np.where(
            stunned, np.maximum(self.e[STUN] - E.DT, F(0.0)), self.e[STUN])
        slowed = al & (self.e[SLOWT] > 0.0)  # same clamp convention
        self.e[SLOWT] = np.where(
            slowed, np.maximum(self.e[SLOWT] - E.DT, F(0.0)), self.e[SLOWT])
        deploying = al & (self.e[DEP] > 0.0)
        self.e[DEP] = np.where(deploying, self.e[DEP] - E.DT, self.e[DEP])
        ticking = al & ~deploying
        # F7: stun freezes the attack cycle (post-decrement stun state,
        # matching engine.py's gate order)
        cd_ticks = ticking & (self.e[STUN] <= 0.0)
        self.e[CD] = np.where(cd_ticks, self.e[CD] - E.DT, self.e[CD])
        haslife = ticking & (self.e[LIFE] > 0.0)
        self.e[LIFE] = np.where(haslife, self.e[LIFE] - E.DT, self.e[LIFE])
        # continuous building decay (engine.py order: decay then backstop)
        self.e[HP] = np.where(haslife, self.e[HP] - self.e[DECAY],
                              self.e[HP])
        expired = haslife & (self.e[LIFE] <= 0.0)
        self.e[HP] = np.where(expired, F(0.0), self.e[HP])

    def _spawners(self, al):
        """B6 twin of engine.Engine._spawners: vectorised clock, scalar
        wave emission in ascending (b, i) order (waves are rare)."""
        active = (al & (self.e[DEP] <= 0.0) & (self.spawn_n > 0)
                  & (self.e[STUN] <= 0.0))
        if not active.any():
            return
        self.e[SPWT] = np.where(active, self.e[SPWT] - E.DT, self.e[SPWT])
        due = active & (self.e[SPWT] <= 0.0)
        if due.any():
            for b, i in zip(*np.nonzero(due)):
                b, i = int(b), int(i)
                cid = int(self.spawn_cid[b, i])
                for k in range(int(self.spawn_n[b, i])):
                    ox, oy = E.FORMATION[k]
                    ux = min(max(float(self.e[X, b, i]) + ox, 0.0),
                             E.ARENA_W)
                    uy = min(max(float(self.e[Y, b, i]) + oy, 0.0),
                             E.ARENA_H)
                    self.spawn_single(b, int(self.side[b, i]), cid, ux, uy)
                self.e[SPWT, b, i] = self.e[SPWP, b, i]

    KING_DRAW = F(4.0)  # F3, mirrors engine.Engine.KING_DRAW

    def _king_activation(self, act):
        for s, k in ((0, 0), (1, 3)):
            damaged = self.e[HP, :, k] < self.e[MAXHP, :, k]
            newly = damaged & act & ~self.king_active[s]
            self.e[CD, :, k] = np.where(newly, self.KING_DRAW,
                                        self.e[CD, :, k])
            self.king_active[s] |= damaged & act

    def _hi(self):
        """One past the highest live slot in any match. Windowing the pairwise
        target matrices to [:hi] is exact — dead trailing slots can never be
        chosen — and cuts (B, 64, 64) down to (B, ~20, ~20) most of the game."""
        cols = np.nonzero(self.alive.any(axis=0))[0]
        return int(cols[-1]) + 1 if cols.size else NT

    def _select_targets(self, hi):
        """Vectorised twin of engine.Engine._select_target (F1 geometry).
        Returns (targets, hardlock), each (B, hi)."""
        x, y = self.e[X, :, :hi], self.e[Y, :, :hi]
        alive = self.alive[:, :hi]
        side = self.side[:, :hi]
        dx = x[:, None, :] - x[:, :, None]  # [b, i, j] = x_j - x_i
        dy = y[:, None, :] - y[:, :, None]
        d2 = dx * dx + dy * dy
        valid = alive[:, None, :] & (side[:, None, :] != side[:, :, None])
        valid &= self.tair[:, :hi, None] | ~self.fly[:, None, :hi]
        valid &= ~self.bonly[:, :hi, None] | self.bldg[:, None, :hi]

        inf = F(np.inf)
        d2v = np.where(valid, d2, inf)
        best = np.argmin(d2v, axis=2).astype(np.int32)  # first-min tie-break
        best_d2 = np.take_along_axis(d2v, best[..., None], 2)[..., 0]
        best = np.where(best_d2 < inf, best, -1)

        # fallback march: nearest enemy CROWN TOWER (slots 0-5), never a lock
        tower_ok = alive[:, None, :NT] & (side[:, None, :NT]
                                          != side[:, :, None])
        d2t = np.where(tower_ok, d2[:, :, :NT], inf)
        best_t = np.argmin(d2t, axis=2).astype(np.int32)
        best_t_d2 = np.take_along_axis(d2t, best_t[..., None], 2)[..., 0]
        best_t = np.where(best_t_d2 < inf, best_t, -1)

        reach = self.e[RNG, :, :hi] + E.ATK_EPS
        r_building = np.where(best_d2 <= reach * reach, best, -1)
        sight = self.e[SIG, :, :hi]
        in_sight = best_d2 <= sight * sight
        stationary = self.e[SPD, :, :hi] == 0.0
        tgt = np.where(stationary, r_building,
                       np.where(in_sight, best, best_t))
        locked = np.where(stationary, r_building >= 0,
                          in_sight & (best >= 0))
        return tgt, locked

    def _lock_holds(self):
        """Vectorised twin of engine.Engine._lock_holds (B0.5). (B, MAX_E)."""
        t_ok = self.tgt >= 0
        t_alive = self._gather_target(self.alive) & t_ok
        t_side = self._gather_target(self.side)
        t_fly = self._gather_target(self.fly)
        t_bldg = self._gather_target(self.bldg)
        legal = (t_alive & (t_side != self.side)
                 & (self.tair | ~t_fly)
                 & (~self.bonly | t_bldg))
        dx = self._gather_target(self.e[X]) - self.e[X]
        dy = self._gather_target(self.e[Y]) - self.e[Y]
        reach = self.e[RNG] + E.ATK_EPS
        in_range = dx * dx + dy * dy <= reach * reach
        # F1: sight-acquired targets are hard locks; the fallback tower
        # march (hardlock False) keeps scanning
        hold = np.where(self.e[SPD] == 0.0, in_range, self.hardlock)
        return legal & hold

    def _retarget(self, active_e):
        self.e[RT] = np.where(active_e, self.e[RT] - E.DT, self.e[RT])
        need = active_e & (self.e[RT] <= 0.0)
        if need.any():
            scan = need & ~self._lock_holds()
            hi = self._hi()
            tgt_new = np.full_like(self.tgt, -1)
            lock_new = np.zeros_like(self.hardlock)
            tgt_new[:, :hi], lock_new[:, :hi] = self._select_targets(hi)
            self.tgt = np.where(scan, tgt_new, self.tgt)
            self.hardlock = np.where(scan, lock_new, self.hardlock)
            self.e[RT] = np.where(need, E.RETARGET_PERIOD, self.e[RT])

    def _gather_target(self, arr):
        jv = np.clip(self.tgt, 0, MAX_E - 1)
        return arr[self._rows, jv]

    def _movement(self, active_e):
        x, y = self.e[X], self.e[Y]
        t_alive = self._gather_target(self.alive) & (self.tgt >= 0)
        moving = (active_e & (self.e[SPD] > 0.0) & t_alive
                  & (self.e[STUN] <= 0.0))
        if not moving.any():
            return
        tx = self._gather_target(x)
        ty = self._gather_target(y)
        crossing = (~self.fly & ~self.jump  # F6: jumpers go straight
                    & ((y < E.RIVER_Y) != (ty < E.RIVER_Y)))
        dl = np.abs(x - E.BRIDGES[0])
        dr = np.abs(x - E.BRIDGES[1])
        bx = np.where(dl <= dr, E.BRIDGES[0], E.BRIDGES[1])
        # aim half a tile INTO the destination side (see engine.py: landing
        # exactly on y=16.0 froze southbound units mid-bridge forever)
        bridge_wy = np.where(ty < E.RIVER_Y, F(E.RIVER_Y - 0.5),
                             F(E.RIVER_Y + 0.5))
        wx = np.where(crossing, bx, tx)
        wy = np.where(crossing, bridge_wy, ty)
        stop = np.where(crossing, F(0.0), self.e[RNG])
        dxm = wx - x
        dym = wy - y
        d = np.sqrt(dxm * dxm + dym * dym)
        sp = np.where(self.e[SLOWT] > 0.0, self.e[SPD] * E.SLOW_FACTOR,
                      self.e[SPD])
        step = np.minimum(sp * E.DT, d - stop)
        ok = moving & (d > F(1e-6)) & (step > 0.0)
        d_safe = np.where(d > F(1e-6), d, F(1.0))
        self.e[X] = np.where(ok, x + dxm / d_safe * step, x)
        self.e[Y] = np.where(ok, y + dym / d_safe * step, y)


    def _collision(self, al):
        """Vectorised twin of engine.Engine._collision. Windowing to hi is
        exact: excluded slots contribute IEEE zeros to the np.sum, which
        never perturb partial sums, so both engines stay bit-identical."""
        sel_full = al & ~self.fly & ~self.bldg & (self.e[RAD] > 0.0)
        if not sel_full.any():
            return
        hi = self._hi()
        s = sel_full[:, :hi]
        x, y = self.e[X, :, :hi], self.e[Y, :, :hi]
        rad, mass = self.e[RAD, :, :hi], self.e[MASS, :, :hi]
        dx = x[:, None, :] - x[:, :, None]      # [b, i, j] = x_j - x_i
        dy = y[:, None, :] - y[:, :, None]
        d = np.sqrt(dx * dx + dy * dy)
        overlap = (rad[:, :, None] + rad[:, None, :]) - d
        valid = s[:, :, None] & s[:, None, :] & (overlap > 0.0)
        valid &= ~np.eye(hi, dtype=bool)[None]
        denom = np.maximum(mass[:, :, None] + mass[:, None, :], F(1.0))
        share = mass[:, None, :] / denom        # j's mass share -> i's movement
        d_safe = np.where(d > F(1e-6), d, F(1.0))
        idx = np.arange(hi, dtype=F)
        tie = np.sign(idx[:, None] - idx[None, :]).astype(F)
        dir_x = np.where(d > F(1e-6), -dx / d_safe, tie[None])
        dir_y = np.where(d > F(1e-6), -dy / d_safe, F(0.0))
        push = np.where(valid, overlap * share * E.COLLIDE_RELAX, F(0.0))
        disp_x = np.sum(dir_x * push, axis=2)
        disp_y = np.sum(dir_y * push, axis=2)
        moved = valid.any(axis=2)
        nx = np.clip(x + disp_x, F(0.25), F(E.ARENA_W - 0.25))
        ny = y + disp_y
        south = y < F(E.RIVER_Y)
        ny = np.where(south, np.minimum(ny, F(E.RIVER_Y - 0.05)),
                      np.maximum(ny, F(E.RIVER_Y + 0.05)))
        self.e[X, :, :hi] = np.where(moved, nx, x)
        self.e[Y, :, :hi] = np.where(moved, ny, y)

    def _attacks(self, active_e):
        t_alive = self._gather_target(self.alive) & (self.tgt >= 0)
        x, y = self.e[X], self.e[Y]
        dxa = self._gather_target(x) - x
        dya = self._gather_target(y) - y
        reach = self.e[RNG] + E.ATK_EPS
        in_range = active_e & t_alive & (dxa * dxa + dya * dya
                                         <= reach * reach)
        # F4: windup on range entry (engine.py order: bump, then gates)
        bump = in_range & ~self.inrng
        self.e[CD] = np.where(bump, np.maximum(self.e[CD], self.e[FHIT]),
                              self.e[CD])
        self.inrng = np.where(active_e, in_range, self.inrng)
        can = (active_e & (self.e[CD] <= 0.0) & t_alive
               & (self.e[STUN] <= 0.0))
        # inactive kings do not attack
        can[:, 0] &= self.king_active[0]
        can[:, 3] &= self.king_active[1]
        hit = can & in_range
        if not hit.any():
            return
        # victim matrix V[b, i, k]: single-target attackers hit k == tgt_i;
        # splashers (B1) hit every legal enemy within splash radius of the
        # target's position. One scatter-add over np.nonzero(V), whose
        # row-major (b, i, k) order IS engine.py's loop order (attackers
        # ascending, victims ascending) — float bit-exactness depends on it.
        hi = self._hi()
        hitw = hit[:, :hi]
        spl = self.e[SPL, :, :hi]
        kidx = np.arange(hi)
        V = self.tgt[:, :hi, None] == kidx[None, None, :]
        splashers = hitw & (spl > 0.0)
        if splashers.any():
            tx = self._gather_target(x)[:, :hi]
            ty = self._gather_target(y)[:, :hi]
            ddx = x[:, None, :hi] - tx[:, :, None]      # [b, i, k] = k - tgt_i
            ddy = y[:, None, :hi] - ty[:, :, None]
            in_r = ddx * ddx + ddy * ddy <= (spl * spl)[:, :, None]
            legal = (self.alive[:, None, :hi]
                     & (self.side[:, None, :hi] != self.side[:, :hi, None])
                     & (self.tair[:, :hi, None] | ~self.fly[:, None, :hi]))
            V = np.where(splashers[:, :, None], in_r & legal, V)
        V &= hitw[:, :, None]
        b_idx, i_idx, k_idx = np.nonzero(V)
        flat = b_idx * MAX_E + k_idx
        np.add.at(self.e[HP].reshape(-1), flat,
                  -self.e[DMG, b_idx, i_idx])
        # B2: attackers with on-hit stun freeze their victims (max is
        # order-independent, so no accumulation-order concern)
        np.maximum.at(self.e[STUN].reshape(-1), flat,
                      self.e[HSTUN, b_idx, i_idx])
        self.e[CD] = np.where(hit, self.e[HSPD], self.e[CD])
        # B2: kamikaze deaths land AFTER all damage this tick (engine.py
        # zeroes them after its attack loop for the same reason)
        kami_hit = hit & self.kami
        if kami_hit.any():
            self.e[HP] = np.where(kami_hit, F(0.0), self.e[HP])

    def _deaths(self, act):
        # Jacobi death pass, mirroring engine.Engine._deaths: dead set
        # snapshotted, effects run for every dead entity ascending, slots
        # cleared last (nova'd units die next pass; spawns never reuse a
        # slot freed this pass)
        dead = self.alive & act[:, None] & (self.e[HP] <= 0.0)
        for i in range(NT):  # ascending, same bookkeeping order as engine.py
            m = dead[:, i]
            if not m.any():
                continue
            owner = 0 if i < 3 else 1
            if i % 3 == 0:
                self.crowns[1 - owner][m] = 3
            else:
                self.crowns[1 - owner][m] += 1
                lane = 0 if i % 3 == 1 else 1
                self.opened[1 - owner, lane][m] = True
                k = 0 if owner == 0 else 3
                newly = m & ~self.king_active[owner]
                self.e[CD, :, k] = np.where(newly, self.KING_DRAW,
                                            self.e[CD, :, k])
                self.king_active[owner][m] = True
        # B5 death effects: rare events, so this is engine.py's scalar
        # float32 loop verbatim — bit-exactness by construction
        fx = dead & ((self.e[DDMG] > 0.0) | (self.dspawn_n > 0))
        if fx.any():
            for b, i in zip(*np.nonzero(fx)):
                self._death_effects(int(b), int(i))
        self.alive &= ~dead

    def _death_effects(self, b, i):
        """Scalar twin of engine.Engine._death_effects."""
        if self.e[DDMG, b, i] > 0.0:
            r2 = self.e[DRAD, b, i] * self.e[DRAD, b, i]
            for k in range(MAX_E):
                if not self.alive[b, k] or self.side[b, k] == self.side[b, i]:
                    continue
                ddx = self.e[X, b, k] - self.e[X, b, i]
                ddy = self.e[Y, b, k] - self.e[Y, b, i]
                if ddx * ddx + ddy * ddy <= r2:  # novas hit air too
                    self.e[HP, b, k] = self.e[HP, b, k] - self.e[DDMG, b, i]
                    if self.e[DSLOW, b, i] > 0.0:
                        self.e[SLOWT, b, k] = max(self.e[SLOWT, b, k],
                                                  self.e[DSLOW, b, i])
        n = int(self.dspawn_n[b, i])
        if n > 0:
            cid = int(self.dspawn_cid[b, i])
            for k in range(n):
                ox, oy = E.FORMATION[k]
                ux = min(max(float(self.e[X, b, i]) + ox, 0.0), E.ARENA_W)
                uy = min(max(float(self.e[Y, b, i]) + oy, 0.0), E.ARENA_H)
                self.spawn_single(b, int(self.side[b, i]), cid, ux, uy)

    def _end_check(self, act):
        t = self.tick_counts * 0.1
        run = act.copy()
        c0, c1 = self.crowns[0], self.crowns[1]
        diff = c0 != c1
        lead = np.where(c0 > c1, 0, 1).astype(np.int8)
        # simultaneous king kills (3-3) are a draw
        lead3 = np.where(c0 == c1, -1, lead).astype(np.int8)

        three = run & ((c0 >= 3) | (c1 >= 3))
        self._finish(three, lead3)
        run &= ~three

        reg = run & ~self.overtime & (t >= E.REG_TIME)
        self._finish(reg & diff, lead)
        self.overtime |= reg & ~diff
        run &= ~reg

        ot = run & self.overtime & diff
        self._finish(ot, lead)
        run &= ~ot

        mx = run & self.overtime & (t >= E.MAX_TIME)
        if mx.any():
            # tiebreaker kills the least-ABSOLUTE-hp SURVIVING tower
            # (engine.py tower_hp_min) — dead towers are out of the
            # comparison, they are not "zero hp"
            hp_abs = np.where(self.alive[:, :NT], self.e[HP][:, :NT],
                              F(np.inf))
            h0 = hp_abs[:, :3].min(axis=1)
            h1 = hp_abs[:, 3:].min(axis=1)
            tie_w = np.where(h0 == h1, -1,
                             np.where(h0 > h1, 0, 1)).astype(np.int8)
            self._finish(mx, tie_w)

    def _finish(self, mask, winner):
        if not mask.any():
            return
        self.done |= mask
        self.winner[mask] = winner[mask]
        self.duration[mask] = self.tick_counts[mask] * 0.1
