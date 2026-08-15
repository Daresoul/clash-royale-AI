"""Single-match reference engine. Readable. The oracle.

The batched engine (batch.py) is validated against this one; do not delete it
to "reduce duplication" (README §2.5).

All mutable numeric state is float32 and every formula is written to be
reproducible verbatim in batch.py — bit-exact agreement over the opening ticks
is a tested invariant, so any mechanics change here must be mirrored there and
tests/test_agreement.py re-run.
"""

import numpy as np

from . import cards
from .cards import BUILDING, SPELL, TROOP

F = np.float32

# --- time -------------------------------------------------------------------
TPS = 10
DT = F(0.1)
REG_TIME = 180.0
MAX_TIME = 300.0

# --- arena ------------------------------------------------------------------
ARENA_W = 18.0
ARENA_H = 32.0
RIVER_Y = 16.0
BRIDGES = (F(3.5), F(14.5))
GRID_W = 9
GRID_H = 16

# --- mechanics --------------------------------------------------------------
RETARGET_PERIOD = F(0.3)
ATK_EPS = F(0.05)
COLLIDE_RELAX = F(0.8)  # fraction of overlap resolved per tick (soft push)
SLOW_FACTOR = F(0.7)    # movement while slowed (Ice Golem nova, -30%)
# sight ranges and spell crown-tower factors are per-card (cards.py) since A2

ELIXIR_START = 5.0
ELIXIR_CAP = F(10.0)
ELIXIR_PER_TICK = F(0.1 / 2.8)
# F2: Next->hand transfer time — the played slot sits EMPTY meanwhile
DEAL_CD = F(2.0)        # normal elixir
DEAL_CD_FAST = F(1.0)   # double elixir and above (x3 tier undocumented)

MAX_E = 64
N_TOWERS = 6
# tower slots: 0 king s0, 1 princess-left s0, 2 princess-right s0,
#              3 king s1, 4 princess-left s1, 5 princess-right s1
TOWER_POS = [(9.0, 2.5), (3.5, 6.5), (14.5, 6.5),
             (9.0, 29.5), (3.5, 25.5), (14.5, 25.5)]

# formation offsets for multi-unit deploys, deterministic
FORMATION = [(0.0, 0.0), (0.7, 0.0), (-0.7, 0.0), (0.0, 0.7), (0.0, -0.7)]


class Engine:
    def __init__(self, deck0, deck1, seed=0, shuffle=True):
        self.rng = np.random.default_rng(seed)
        self.tick_count = 0
        self.t = 0.0
        self.overtime = False
        self.done = False
        self.winner = None
        self.crowns = [0, 0]
        self.elixir = np.full(2, ELIXIR_START, dtype=F)
        self.deal_t = np.zeros((2, 4), dtype=F)  # F2: per-hand-slot deal timer
        self.pending = []  # F5: in-flight spells [timer, side, cid, x, y]
        self.king_active = [False, False]
        # lane openings from fallen princess towers: [side][0=left,1=right]
        # True means `side` may deploy troops in the enemy quarter on that lane
        self.opened = [[False, False], [False, False]]

        # entity state, struct-of-arrays, float32 like batch.py
        self.alive = np.zeros(MAX_E, dtype=bool)
        self.side = np.zeros(MAX_E, dtype=np.int32)
        self.card = np.full(MAX_E, -1, dtype=np.int32)
        self.x = np.zeros(MAX_E, dtype=F)
        self.y = np.zeros(MAX_E, dtype=F)
        self.hp = np.zeros(MAX_E, dtype=F)
        self.max_hp = np.zeros(MAX_E, dtype=F)
        self.dmg = np.zeros(MAX_E, dtype=F)
        self.hspd = np.zeros(MAX_E, dtype=F)
        self.rng_ = np.zeros(MAX_E, dtype=F)
        self.spd = np.zeros(MAX_E, dtype=F)
        self.cd = np.zeros(MAX_E, dtype=F)
        self.dep = np.zeros(MAX_E, dtype=F)
        self.rt = np.zeros(MAX_E, dtype=F)
        self.life = np.zeros(MAX_E, dtype=F)
        self.decay = np.zeros(MAX_E, dtype=F)  # hp lost per tick (buildings)
        self.rad = np.zeros(MAX_E, dtype=F)
        self.sight = np.zeros(MAX_E, dtype=F)
        self.mass = np.zeros(MAX_E, dtype=F)
        self.splash = np.zeros(MAX_E, dtype=F)
        self.stun_t = np.zeros(MAX_E, dtype=F)    # remaining stun/freeze
        self.hitstun = np.zeros(MAX_E, dtype=F)   # stun this unit applies
        self.kami = np.zeros(MAX_E, dtype=bool)
        self.slow_t = np.zeros(MAX_E, dtype=F)    # remaining slow (B5)
        self.fhit = np.zeros(MAX_E, dtype=F)      # F4 windup on range entry
        self.inrng = np.zeros(MAX_E, dtype=bool)  # was in range last pass
        self.jump = np.zeros(MAX_E, dtype=bool)   # F6 river jumpers
        self.hardlock = np.zeros(MAX_E, dtype=bool)  # F1: sight-acquired lock
        self.ddmg = np.zeros(MAX_E, dtype=F)      # death nova damage
        self.drad = np.zeros(MAX_E, dtype=F)
        self.dslow = np.zeros(MAX_E, dtype=F)
        self.dspawn_cid = np.full(MAX_E, -1, dtype=np.int32)
        self.dspawn_n = np.zeros(MAX_E, dtype=np.int32)
        self.spawn_cid = np.full(MAX_E, -1, dtype=np.int32)   # B6
        self.spawn_n = np.zeros(MAX_E, dtype=np.int32)
        self.spawn_pause = np.zeros(MAX_E, dtype=F)
        self.spawn_t = np.zeros(MAX_E, dtype=F)
        self.tgt = np.full(MAX_E, -1, dtype=np.int32)
        self.fly = np.zeros(MAX_E, dtype=bool)
        self.tair = np.zeros(MAX_E, dtype=bool)
        self.bldg = np.zeros(MAX_E, dtype=bool)
        self.bonly = np.zeros(MAX_E, dtype=bool)

        for i, (tx, ty) in enumerate(TOWER_POS):
            tower = cards.TOWER_KING if i % 3 == 0 else cards.TOWER_PRINCESS
            s = 0 if i < 3 else 1
            self._init_entity(i, s, -1 if i % 3 == 0 else -2, tx, ty, tower)

        self.cycle = []
        for s, deck in enumerate((deck0, deck1)):
            order = list(deck)
            if shuffle:
                order = [order[j] for j in self.rng.permutation(8)]
            self.cycle.append(order)

    # --- card cycle ---------------------------------------------------------

    @property
    def hand(self):
        return [self.cycle[0][:4], self.cycle[1][:4]]

    @property
    def next_card(self):
        return [self.cycle[0][4], self.cycle[1][4]]

    def _cycle_play(self, s, slot):
        """Refill the played slot in place; played card goes to the back.

        The other three hand positions do not move (README §5)."""
        cyc = self.cycle[s]
        played = cyc[slot]
        cyc[slot] = cyc[4]
        cyc[4:7] = cyc[5:8]
        cyc[7] = played
        return played

    # --- deploy -------------------------------------------------------------

    def _init_entity(self, i, s, cid, ex, ey, stats):
        self.alive[i] = True
        self.side[i] = s
        self.card[i] = cid
        self.x[i] = F(ex)
        self.y[i] = F(ey)
        self.hp[i] = F(stats.hp)
        self.max_hp[i] = F(stats.hp)
        self.dmg[i] = F(stats.dmg)
        self.hspd[i] = F(stats.hitspeed)
        self.rng_[i] = F(stats.range)
        self.spd[i] = F(stats.speed)
        self.cd[i] = F(0.0)
        self.dep[i] = F(stats.deploy_time)
        self.rt[i] = F(0.0)
        self.life[i] = F(stats.lifetime)
        self.decay[i] = (F(stats.hp) * DT / F(stats.lifetime)
                         if stats.lifetime > 0 else F(0.0))
        self.rad[i] = F(stats.body)
        self.sight[i] = F(stats.sight)
        self.mass[i] = F(stats.mass)
        self.splash[i] = F(stats.splash)
        self.stun_t[i] = F(0.0)
        self.hitstun[i] = F(stats.stun)
        self.kami[i] = stats.kamikaze
        self.slow_t[i] = F(0.0)
        self.fhit[i] = F(stats.first_hit)
        self.inrng[i] = False
        self.jump[i] = stats.jumps_river
        self.hardlock[i] = False
        self.ddmg[i] = F(stats.death_dmg)
        self.drad[i] = F(stats.death_radius)
        self.dslow[i] = F(stats.death_slow)
        self.dspawn_cid[i] = stats.death_spawn_cid
        self.dspawn_n[i] = stats.death_spawn_count
        self.spawn_cid[i] = stats.spawn_cid
        self.spawn_n[i] = stats.spawn_count
        self.spawn_pause[i] = F(stats.spawn_pause)
        self.spawn_t[i] = F(stats.spawn_pause)  # first wave one pause in
        self.tgt[i] = -1
        self.fly[i] = stats.flying
        self.tair[i] = stats.targets_air
        self.bldg[i] = stats.ctype == BUILDING
        self.bonly[i] = stats.building_only

    def _free_slot(self):
        for i in range(N_TOWERS, MAX_E):
            if not self.alive[i]:
                return i
        return -1

    def spawn(self, s, cid, ex, ey):
        """Place one unit directly (tests / duel harness). Bypasses hand+cost."""
        i = self._free_slot()
        if i < 0:
            return -1
        self._init_entity(i, s, cid, ex, ey, cards.CARDS[cid])
        return i

    def placement_ok(self, s, card, ex, ey):
        if not (0.0 <= ex <= ARENA_W and 0.0 <= ey <= ARENA_H):
            return False
        if card.ctype == SPELL:
            return True
        own_half = ey < RIVER_Y if s == 0 else ey > RIVER_Y
        if own_half:
            return True
        # extended zone behind a fallen enemy princess tower: the enemy
        # quarter between river and tower line, on the opened lane's half
        lane = 0 if ex < ARENA_W / 2 else 1
        if not self.opened[s][lane]:
            return False
        if s == 0:
            return RIVER_Y <= ey < 26.0
        return 6.0 < ey <= RIVER_Y

    def play(self, s, slot, ex, ey):
        if self.done:
            return False
        if self.deal_t[s][slot] > 0.0:  # F2: slot is empty mid-deal
            return False
        cid = self.cycle[s][slot]
        card = cards.CARDS[cid]
        if self.elixir[s] < card.cost:
            return False
        if not self.placement_ok(s, card, ex, ey):
            return False
        self.elixir[s] = self.elixir[s] - F(card.cost)
        self._cycle_play(s, slot)
        self.deal_t[s][slot] = DEAL_CD if self.t < 120.0 else DEAL_CD_FAST
        if card.ctype == SPELL:
            self._cast_spell(s, card, F(ex), F(ey))
        else:
            for k in range(card.count):
                ox, oy = FORMATION[k]
                ux = min(max(ex + ox, 0.0), ARENA_W)
                uy = min(max(ey + oy, 0.0), ARENA_H)
                self.spawn(s, cid, ux, uy)
        return True

    MAX_PENDING = 16  # matches batch.py's fixed queue; unreachable in play

    def _cast_spell(self, s, card, ex, ey):
        """F5: travel-time spells launch from the OWN KING TOWER and land
        dist/proj_speed seconds later at the aim point (pre-moving out of
        the circle dodges them). Zap (proj_speed 0) stays instant."""
        if card.proj_speed > 0.0 and len(self.pending) < self.MAX_PENDING:
            kx, ky = TOWER_POS[0] if s == 0 else TOWER_POS[3]
            dx = F(ex) - F(kx)
            dy = F(ey) - F(ky)
            d = np.sqrt(dx * dx + dy * dy)
            self.pending.append([d / F(card.proj_speed), s, card.cid,
                                 F(ex), F(ey)])
            return
        self._apply_spell(s, card, ex, ey)

    def _spells(self):
        """Advance in-flight spells; apply the ones that land, preserving
        cast order (batch.py's queue slots reproduce this order)."""
        if not self.pending:
            return
        still = []
        for entry in self.pending:
            entry[0] = entry[0] - DT
            if entry[0] <= 0.0:
                self._apply_spell(entry[1], cards.CARDS[entry[2]],
                                  entry[3], entry[4])
            else:
                still.append(entry)
        self.pending = still

    def _apply_spell(self, s, card, ex, ey):
        r2 = F(card.radius) * F(card.radius)
        for i in range(MAX_E):
            if not self.alive[i] or self.side[i] == s:
                continue
            dx = self.x[i] - ex
            dy = self.y[i] - ey
            if dx * dx + dy * dy <= r2:
                dmg = F(card.dmg)
                if i < N_TOWERS:
                    dmg = dmg * F(card.crown_factor)
                self.hp[i] = self.hp[i] - dmg
                if card.stun > 0.0:  # B2: Zap stun (air included)
                    self.stun_t[i] = max(self.stun_t[i], F(card.stun))

    # --- tick ---------------------------------------------------------------

    def tick(self):
        if self.done:
            return
        self.tick_count += 1
        self.t = self.tick_count * 0.1

        # x2 after 2:00 of regulation; x3 only in the LAST minute of
        # overtime (Nov-2019 rule — NOT the whole overtime)
        rate = 3 if self.t >= 240.0 else (2 if self.t >= 120.0 else 1)
        self.elixir = np.minimum(self.elixir + F(rate) * ELIXIR_PER_TICK, ELIXIR_CAP)
        self.deal_t = np.maximum(self.deal_t - DT, F(0.0))  # F2

        self._spells()
        self._timers()
        self._spawners()
        self._king_activation()
        self._retarget()
        self._movement()
        self._collision()
        self._attacks()
        self._deaths()
        self._end_check()

    def _timers(self):
        for i in range(MAX_E):
            if not self.alive[i]:
                continue
            if self.stun_t[i] > 0.0:  # stun ticks even while deploying;
                # clamp at 0: a negative epsilon here would diverge from
                # batch.py, whose maximum.at clamps dormant timers to 0
                self.stun_t[i] = max(self.stun_t[i] - DT, F(0.0))
            if self.slow_t[i] > 0.0:  # same clamp convention as stun
                self.slow_t[i] = max(self.slow_t[i] - DT, F(0.0))
            if self.dep[i] > 0.0:
                self.dep[i] = self.dep[i] - DT
                continue
            if self.stun_t[i] <= 0.0:  # F7: stun FREEZES the attack cycle
                self.cd[i] = self.cd[i] - DT
            if self.life[i] > 0.0:
                self.life[i] = self.life[i] - DT
                # buildings decay continuously (hp/lifetime per second),
                # so a damaged building near end-of-life tanks less — the
                # hard cutoff below is only the exact-expiry backstop
                self.hp[i] = self.hp[i] - self.decay[i]
                if self.life[i] <= 0.0:
                    self.hp[i] = F(0.0)

    def _spawners(self):
        """B6: periodic spawner buildings. Whole wave lands at once (the
        game's 0.5s intra-wave stagger is a documented v1 skip); the
        clock starts after deploy and pauses while stunned. Ascending
        order — slot allocation must match batch.py's loop."""
        for i in range(MAX_E):
            if (not self.alive[i] or self.dep[i] > 0.0
                    or self.spawn_n[i] == 0 or self.stun_t[i] > 0.0):
                continue
            self.spawn_t[i] = self.spawn_t[i] - DT
            if self.spawn_t[i] <= 0.0:
                cid = int(self.spawn_cid[i])
                for k in range(int(self.spawn_n[i])):
                    ox, oy = FORMATION[k]
                    ux = min(max(float(self.x[i]) + ox, 0.0), ARENA_W)
                    uy = min(max(float(self.y[i]) + oy, 0.0), ARENA_H)
                    self.spawn(self.side[i], cid, ux, uy)
                self.spawn_t[i] = self.spawn_pause[i]

    KING_DRAW = F(4.0)  # F3: trigger -> first shot (3.3 aim + 0.7 shot)

    def _activate_king(self, s):
        """One-way flip; the 4s cannon-draw delay is loaded into the
        king's cooldown exactly once (F3)."""
        if not self.king_active[s]:
            self.king_active[s] = True
            self.cd[0 if s == 0 else 3] = self.KING_DRAW

    def _king_activation(self):
        for s, king in ((0, 0), (1, 3)):
            if self.hp[king] < self.max_hp[king]:
                self._activate_king(s)

    def _select_target(self, i):
        """Returns (target, hardlock). Nearest valid enemy; entity index is
        the tie-break (README §5).

        F1 geometry: troops (building-only included) acquire the nearest
        legal candidate WITHIN THEIR SIGHT — that acquisition is a hard
        lock. With nothing in sight they march toward the nearest enemy
        CROWN TOWER, which is NOT a lock (the march keeps re-scanning, so
        buildings capture the troop only by entering its sight — real
        pull geometry). Defensive buildings (speed 0) acquire only inside
        their own attack range."""
        best, best_d2 = -1, F(np.inf)
        for j in range(MAX_E):
            if not self.alive[j] or self.side[j] == self.side[i]:
                continue
            if self.fly[j] and not self.tair[i]:
                continue
            if self.bonly[i] and not self.bldg[j]:
                continue
            dx = self.x[j] - self.x[i]
            dy = self.y[j] - self.y[i]
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best, best_d2 = j, d2
        if self.spd[i] == 0.0:  # towers and cannon: only inside own range
            reach = self.rng_[i] + ATK_EPS
            if best >= 0 and best_d2 <= reach * reach:
                return best, True
            return -1, False
        if best >= 0 and best_d2 <= self.sight[i] * self.sight[i]:
            return best, True
        # fallback march: nearest enemy crown tower (ascending tie-break)
        lo, hi_ = (3, 6) if self.side[i] == 0 else (0, 3)
        bt, bt_d2 = -1, F(np.inf)
        for j in range(lo, hi_):
            if not self.alive[j]:
                continue
            dx = self.x[j] - self.x[i]
            dy = self.y[j] - self.y[i]
            d2 = dx * dx + dy * dy
            if d2 < bt_d2:
                bt, bt_d2 = j, d2
        return bt, False

    def _lock_holds(self, i):
        """B0.5 sticky targeting: does i's current lock survive this scan?

        Locks break only when the target dies or stops being a legal
        target (side/air/building legality re-checked so a reused entity
        slot cannot be attacked illegally). Two deliberate exceptions:
        defensive buildings (spd 0) drop targets that left their range,
        and a moving troop whose target is the FALLBACK building (nothing
        was in sight) keeps scanning — that march is not a lock, so troops
        entering sight are still acquired. Never break a lock for mere
        distance: that is what makes kiting and tank-screening real."""
        j = self.tgt[i]
        if j < 0 or not self.alive[j]:
            return False
        if self.side[j] == self.side[i]:
            return False
        if self.fly[j] and not self.tair[i]:
            return False
        if self.bonly[i] and not self.bldg[j]:
            return False
        if self.spd[i] == 0.0:
            dx = self.x[j] - self.x[i]
            dy = self.y[j] - self.y[i]
            reach = self.rng_[i] + ATK_EPS
            return dx * dx + dy * dy <= reach * reach
        # F1: sight-acquired targets (troops AND buildings/towers) are hard
        # locks; only the fallback tower-march keeps scanning
        return bool(self.hardlock[i])

    def _retarget(self):
        for i in range(MAX_E):
            if not self.alive[i] or self.dep[i] > 0.0:
                continue
            self.rt[i] = self.rt[i] - DT
            if self.rt[i] <= 0.0:
                if not self._lock_holds(i):
                    self.tgt[i], self.hardlock[i] = self._select_target(i)
                self.rt[i] = RETARGET_PERIOD

    def _movement(self):
        # Jacobi update: every step is computed from the pre-tick snapshot,
        # then applied. A sequential (Gauss-Seidel) pass would read targets
        # that already moved this tick, which batch.py cannot reproduce.
        x0 = self.x.copy()
        y0 = self.y.copy()
        for i in range(MAX_E):
            if not self.alive[i] or self.dep[i] > 0.0 or self.spd[i] == 0.0:
                continue
            if self.stun_t[i] > 0.0:  # B2: stunned units hold still
                continue
            j = self.tgt[i]
            if j < 0 or not self.alive[j]:
                continue  # hold position until the next retarget (README §5)
            tx, ty = x0[j], y0[j]
            crossing = ((not self.fly[i]) and (not self.jump[i])  # F6
                        and ((self.y[i] < RIVER_Y) != (ty < RIVER_Y)))
            if crossing:
                dl = abs(self.x[i] - BRIDGES[0])
                dr = abs(self.x[i] - BRIDGES[1])
                wx = BRIDGES[0] if dl <= dr else BRIDGES[1]
                # aim half a tile INTO the destination side: landing exactly
                # on y=16.0 classifies southbound units as "still north" and
                # freezes them mid-bridge forever (the side-1 offense bug)
                wy = F(RIVER_Y - 0.5) if ty < RIVER_Y else F(RIVER_Y + 0.5)
                stop = F(0.0)
            else:
                wx, wy = tx, ty
                stop = self.rng_[i]
            dx = wx - self.x[i]
            dy = wy - self.y[i]
            d = np.sqrt(dx * dx + dy * dy)
            sp = self.spd[i] * SLOW_FACTOR if self.slow_t[i] > 0.0 \
                else self.spd[i]
            step = np.minimum(sp * DT, d - stop)
            if d > F(1e-6) and step > 0.0:
                self.x[i] = self.x[i] + dx / d * step
                self.y[i] = self.y[i] + dy / d * step


    def _collision(self):
        """Soft radial separation among living ground troops (v1: buildings,
        towers and flyers have no bodies yet). Heavier units displace less
        (real per-card mass since A2). Jacobi: all displacements computed from the
        post-movement snapshot, then applied together. All accumulation uses
        np.sum over full-length masked vectors so that batch.py — which sums
        windowed vectors whose extra entries are exactly 0.0 — is bit-exact
        (adding IEEE zeros never perturbs a partial sum). Separation never
        pushes a unit across the river line."""
        sel = self.alive & ~self.fly & ~self.bldg & (self.rad > 0.0)
        if sel.sum() < 2:
            return
        x, y, rad = self.x, self.y, self.rad
        mass = self.mass
        dx = x[None, :] - x[:, None]          # [i, j] = x_j - x_i
        dy = y[None, :] - y[:, None]
        d2 = dx * dx + dy * dy
        d = np.sqrt(d2)
        overlap = (rad[:, None] + rad[None, :]) - d
        valid = sel[:, None] & sel[None, :] & (overlap > 0.0)
        np.fill_diagonal(valid, False)
        denom = np.maximum(mass[:, None] + mass[None, :], F(1.0))
        share = mass[None, :] / denom         # j's mass share -> i's movement
        d_safe = np.where(d > F(1e-6), d, F(1.0))
        # perfectly stacked pairs (d ~ 0) get a deterministic index-based
        # direction so they still separate (identical rule in batch.py)
        idx = np.arange(MAX_E, dtype=F)
        tie = np.sign(idx[:, None] - idx[None, :]).astype(F)
        dir_x = np.where(d > F(1e-6), -dx / d_safe, tie)
        dir_y = np.where(d > F(1e-6), -dy / d_safe, F(0.0))
        push = np.where(valid, overlap * share * COLLIDE_RELAX, F(0.0))
        disp_x = np.sum(dir_x * push, axis=1)
        disp_y = np.sum(dir_y * push, axis=1)
        moved = valid.any(axis=1)  # only actual collisions move anyone
        nx = np.clip(x + disp_x, F(0.25), F(ARENA_W - 0.25))
        ny = y + disp_y
        south = y < F(RIVER_Y)
        ny = np.where(south, np.minimum(ny, F(RIVER_Y - 0.05)),
                      np.maximum(ny, F(RIVER_Y + 0.05)))
        self.x = np.where(moved, nx, x)
        self.y = np.where(moved, ny, y)

    def _attacks(self):
        kami_hit = []
        # Jacobi: gate on the PASS-START stun state. A stun applied by an
        # earlier attacker this pass must not block a later attacker in the
        # same tick — batch.py computes its can-mask from this snapshot,
        # and sequential visibility here would diverge (same convention as
        # movement; found the hard way by the batch_env oracle test).
        stun0 = self.stun_t.copy()
        for i in range(MAX_E):
            if not self.alive[i] or self.dep[i] > 0.0:
                continue
            j = self.tgt[i]
            in_range = False
            if j >= 0 and self.alive[j]:
                dx = self.x[j] - self.x[i]
                dy = self.y[j] - self.y[i]
                reach = self.rng_[i] + ATK_EPS
                in_range = dx * dx + dy * dy <= reach * reach
            # F4: entering attack range imposes the per-card windup
            # (first_hit = hit_speed - load_time; preload persists while
            # already engaged, so no re-windup on in-range retargets)
            if in_range and not self.inrng[i]:
                self.cd[i] = max(self.cd[i], self.fhit[i])
            self.inrng[i] = in_range
            if self.cd[i] > 0.0:
                continue
            if stun0[i] > 0.0:  # B2: stunned units cannot swing
                continue
            if i in (0, 3) and not self.king_active[self.side[i]]:
                continue
            if in_range:
                if self.splash[i] > 0.0:
                    # B1: area damage centered on the TARGET's position.
                    # Victims: every legal enemy in the circle (air only if
                    # the attacker targets air); towers take full damage
                    # (crown factors are spell-only). Ascending k — the
                    # accumulation order batch.py reproduces via np.nonzero.
                    sx, sy = self.x[j], self.y[j]
                    r2 = self.splash[i] * self.splash[i]
                    for k in range(MAX_E):
                        if not self.alive[k] or self.side[k] == self.side[i]:
                            continue
                        if self.fly[k] and not self.tair[i]:
                            continue
                        ddx = self.x[k] - sx
                        ddy = self.y[k] - sy
                        if ddx * ddx + ddy * ddy <= r2:
                            self.hp[k] = self.hp[k] - self.dmg[i]
                            if self.hitstun[i] > 0.0:
                                self.stun_t[k] = max(self.stun_t[k],
                                                     self.hitstun[i])
                else:
                    self.hp[j] = self.hp[j] - self.dmg[i]
                    if self.hitstun[i] > 0.0:
                        self.stun_t[j] = max(self.stun_t[j], self.hitstun[i])
                self.cd[i] = self.hspd[i]
                if self.kami[i]:
                    kami_hit.append(i)
        # kamikaze deaths land AFTER the full attack pass, so same-tick
        # damage TO the spirit still subtracts first (batch.py order)
        for i in kami_hit:
            self.hp[i] = F(0.0)

    # --- bookkeeping --------------------------------------------------------

    def _deaths(self):
        """Jacobi death pass (B5): the dead set is snapshotted first, death
        effects (tower bookkeeping, novas, spawns) run for every dead
        entity in ascending order, and only then are the slots cleared.
        Consequences both engines rely on: units nova'd below 0 hp die on
        the NEXT pass (no same-tick chains), and death spawns never
        allocate a slot freed this same pass. batch.py runs this exact
        loop per dead entity — deaths are rare, so scalar float32 ops
        keep the two engines bit-identical for free."""
        dead = [i for i in range(MAX_E)
                if self.alive[i] and self.hp[i] <= 0.0]
        for i in dead:
            if i < N_TOWERS:
                self._tower_fell(i)
            self._death_effects(i)
        for i in dead:
            self.alive[i] = False

    def _death_effects(self, i):
        if self.ddmg[i] > 0.0:
            r2 = self.drad[i] * self.drad[i]
            for k in range(MAX_E):
                if not self.alive[k] or self.side[k] == self.side[i]:
                    continue
                ddx = self.x[k] - self.x[i]
                ddy = self.y[k] - self.y[i]
                if ddx * ddx + ddy * ddy <= r2:  # novas hit air too
                    self.hp[k] = self.hp[k] - self.ddmg[i]
                    if self.dslow[i] > 0.0:
                        self.slow_t[k] = max(self.slow_t[k], self.dslow[i])
        n = int(self.dspawn_n[i])
        if n > 0:
            cid = int(self.dspawn_cid[i])
            stats = cards.CARDS[cid]
            for k in range(n):
                ox, oy = FORMATION[k]
                ux = min(max(float(self.x[i]) + ox, 0.0), ARENA_W)
                uy = min(max(float(self.y[i]) + oy, 0.0), ARENA_H)
                self.spawn(self.side[i], cid, ux, uy)

    def _tower_fell(self, i):
        owner = 0 if i < 3 else 1
        if i % 3 == 0:  # king tower: 3 crowns, immediate win
            self.crowns[1 - owner] = 3
        else:
            self.crowns[1 - owner] += 1
            lane = 0 if i % 3 == 1 else 1
            self.opened[1 - owner][lane] = True
            self._activate_king(owner)

    def _end_check(self):
        if self.crowns[0] >= 3 or self.crowns[1] >= 3:
            if self.crowns[0] == self.crowns[1]:
                self._finish(-1)  # simultaneous king kills: 3-3 draw
            else:
                self._finish(0 if self.crowns[0] > self.crowns[1] else 1)
            return
        if not self.overtime and self.t >= REG_TIME:
            if self.crowns[0] != self.crowns[1]:
                self._finish(0 if self.crowns[0] > self.crowns[1] else 1)
            else:
                self.overtime = True
            return
        if self.overtime and self.crowns[0] != self.crowns[1]:
            self._finish(0 if self.crowns[0] > self.crowns[1] else 1)
            return
        if self.t >= MAX_TIME:
            # the real tiebreaker kills the tower with the least ABSOLUTE
            # health (towers drain at equal rates) — not the lowest
            # fraction; the two disagree when a king faces a princess
            h0, h1 = self.tower_hp_min(0), self.tower_hp_min(1)
            if h0 == h1:
                self._finish(-1)
            else:
                self._finish(0 if h0 > h1 else 1)

    def _finish(self, winner):
        self.done = True
        self.winner = winner

    def tower_hp_min(self, s):
        """Lowest ABSOLUTE tower HP among side s's SURVIVING towers
        (tiebreaker rule). Destroyed towers are out of the comparison —
        counting them as 0 made every 1-1/2-2 timeout a draw. A side
        always has a living king here (a dead king ended the match)."""
        lo = float("inf")
        for i in range(3 * s, 3 * s + 3):
            if self.alive[i]:
                lo = min(lo, float(self.hp[i]))
        return lo

    def tower_hp_fraction(self, s):
        """Lowest tower HP fraction for side s; dead towers count as 0."""
        lo = 1.0
        for i in range(3 * s, 3 * s + 3):
            frac = float(self.hp[i] / self.max_hp[i]) if self.alive[i] else 0.0
            lo = min(lo, frac)
        return lo
