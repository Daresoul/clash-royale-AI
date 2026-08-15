import numpy as np

from crsim import cards
from crsim.engine import GRID_H, GRID_W
from crsim.env import N_SCALAR, N_SPATIAL, CREnv

CELLS = GRID_W * GRID_H  # 144


def make_env(**kw):
    kw.setdefault("shuffle", False)
    return CREnv(cards.DECK_HOG_CYCLE, cards.DECK_HOG_CYCLE, seed=0, **kw)


def slot_cells(mask, slot):
    return mask[1 + slot * CELLS: 1 + (slot + 1) * CELLS]


def cycle_fireball_into_slot0(env):
    for _ in range(3):
        env.eng.deal_t[:] = 0.0  # F2: skip the deal wait
        env.eng.elixir[0] = 10.0
        assert env.eng.play(0, 0, 4.5, 8.0)
    env.eng.deal_t[:] = 0.0
    env.eng.elixir[0] = 10.0
    assert env.eng.hand[0][0] == cards.CARD_BY_NAME["Fireball"].cid


# --- shapes and action space ------------------------------------------------

def test_observation_shapes():
    env = make_env()
    spatial, scalars = env.obs(0)
    assert spatial.shape == (N_SPATIAL, GRID_H, GRID_W) == (11, 16, 9)
    assert spatial.dtype == np.float32
    assert scalars.shape == (N_SCALAR,) == (14 + 5 * cards.N_CARDS,)
    assert scalars.dtype == np.float32


def test_action_space_is_577():
    assert CREnv.N_ACTIONS == 1 + 4 * CELLS == 577


# --- masks (README §4.3 coverage table) --------------------------------------

def test_noop_is_always_legal():
    env = make_env()
    assert env.action_mask(0)[0]
    assert env.action_mask(1)[0]


def test_troop_mask_is_own_half_at_start():
    env = make_env()
    mask = env.action_mask(0)
    assert slot_cells(mask, 3).sum() == 72  # Cannon: 72/144 at start


def test_spell_mask_is_whole_arena_from_t0():
    env = make_env()
    cycle_fireball_into_slot0(env)
    mask = env.action_mask(0)
    assert slot_cells(mask, 0).sum() == 144  # Fireball: 144/144


def test_troop_mask_extends_after_enemy_princess_falls():
    env = make_env()
    env.eng.hp[4] = 0.0  # s1 left princess
    env.eng.tick()
    mask = env.action_mask(0)
    assert slot_cells(mask, 3).sum() == 92  # Cannon: 92/144


def test_unaffordable_slot_is_fully_masked():
    env = make_env()
    env.eng.elixir[0] = 0.5  # cheapest card costs 1
    mask = env.action_mask(0)
    assert mask[0]  # no-op stays legal
    assert mask[1:].sum() == 0


def test_side1_mask_is_mirrored_own_half():
    env = make_env()
    mask = env.action_mask(1)
    cells = slot_cells(mask, 3).reshape(GRID_H, GRID_W)
    assert cells.sum() == 72
    assert cells[:8].all()       # own half at the bottom of side 1's frame
    assert not cells[8:].any()


def test_mask_matches_engine_acceptance():
    # every masked-legal action must be accepted by the engine, every
    # masked-illegal action rejected — the mask IS the legality contract
    env = make_env()
    mask = env.action_mask(0)
    for a in range(1, CREnv.N_ACTIONS):
        fresh = make_env()
        slot, x, y = fresh.decode(0, a)
        assert fresh.eng.play(0, slot, x, y) == bool(mask[a]), f"action {a}"


# --- perspective flip ---------------------------------------------------------

def test_side1_sees_itself_at_bottom():
    env = make_env()
    env.eng.spawn(1, cards.CARD_BY_NAME["Knight"].cid, 4.0, 21.0)
    sp1, _ = env.obs(1)
    sp0, _ = env.obs(0)
    # world (4.0, 21.0) = cell (gy 10, gx 2); side-1 frame rotates 180deg
    assert sp0[3, 10, 2] > 0  # side 0: an enemy ground unit there
    assert sp1[0, 5, 6] > 0   # side 1: own ground unit, flipped indices


def test_side1_action_decodes_into_own_half_world_coords():
    env = make_env()
    slot, x, y = env.decode(1, 1 + 3 * CELLS + 0)  # slot 3, cell (0, 0)
    assert y > 16.0  # side 1's bottom row is the top of the world frame


# --- rewards ------------------------------------------------------------------

def test_noop_step_has_zero_reward_before_cap():
    env = make_env()
    _, (r0, r1), done, _ = env.step(0, 0)
    assert not done
    assert r0 == 0.0 and r1 == 0.0


def test_leaked_elixir_is_penalised():
    env = make_env()
    env.eng.elixir[:] = 10.0
    _, (r0, r1), _, _ = env.step(0, 0)
    assert r0 < 0.0 and r1 < 0.0


def test_tower_destruction_is_rewarded_via_potential():
    env = make_env()
    env.eng.hp[4] = 0.0  # s1 left princess dies on the next tick
    _, (r0, r1), done, _ = env.step(0, 0)
    assert not done
    # crown potential +1.0; the tower-HP fraction dropped when hp was set to
    # zero BEFORE the step, so it is part of the pre-step potential already
    assert abs(r0 - 1.0) < 0.01
    assert abs(r1 + 1.0) < 0.01


def test_terminal_win_pays_plus_minus_3_on_top_of_shaping():
    env = make_env()
    env.eng.hp[3] = 0.0  # s1 king dies -> 3 crowns, match over
    _, (r0, r1), done, _ = env.step(0, 0)
    assert done
    assert r0 > 3.0 and r1 < -3.0
    assert abs(r0 + r1) < 1e-5  # zero-sum


def test_stepping_a_finished_match_pays_nothing_further():
    env = make_env()
    env.eng.hp[3] = 0.0
    env.step(0, 0)  # terminal step, pays the +-3 here
    _, (r0, r1), done, _ = env.step(0, 0)
    assert done
    assert r0 == 0.0 and r1 == 0.0  # frozen match: no reward ever again


def test_full_selfplay_match_runs_to_completion():
    env = make_env(shuffle=True)
    rng = np.random.default_rng(0)
    total = np.zeros(2)
    for _ in range(1600):  # 320 s of decisions
        legal0 = np.nonzero(env.action_mask(0))[0]
        legal1 = np.nonzero(env.action_mask(1))[0]
        a0 = int(rng.choice(legal0))
        a1 = int(rng.choice(legal1))
        _, (r0, r1), done, _ = env.step(a0, a1)
        total += (r0, r1)
        if done:
            break
    assert done
    # the potential part is zero-sum; the leak penalty only ever subtracts
    # (bounded by W_LEAK * total elixir production ~ 0.24 per side)
    assert total.sum() <= 1e-6
    assert total.sum() > -0.5
