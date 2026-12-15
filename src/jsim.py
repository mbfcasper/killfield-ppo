"""The Killfield duel simulation in JAX: N rounds at once, for training on TPU (and GPU).

A functional port of `tsim.py` (itself a port of `engine/src/game.rs` at commit 0ccc4ab of
github.com/Cichlider/killfield) for the 18 button actions. `tsim.py` stays the reference: the parity tests in
`tasks/005-search-plan-2026-11-24/tests/` compare the two frame by frame in float64.

Layout. A state is a dict of arrays with a leading environment axis (tanks [n, 2], bullets [n, SLOTS]). The
maze bank is a dict of arrays computed once on the host (float64, then cast) by `bank_from_jsonl`, so nothing here
needs float64 on the device. Every rule is written for one tank or one bullet and mapped with `jax.vmap`.

Speed on a TPU. TPUs are slow at gathers, so wall tests are elementwise (`wall_hit`: grid lines by arithmetic,
the wall bands as bit-mask rows picked by a chain of selects). Most tanks move freely; the expensive branches (the
five-substep careful replay of a blocked move, and inside it the separation search: 40 offsets x 21 probes) run
only for the tanks that need them, gathered into buffers of static capacity (`compact`). If more tanks need a
branch than the largest buffer holds, that frame falls back to the dense form, so results never depend on the
capacity.

Float semantics follow `tsim.py`: the same operation order, round-half-even, fmod for normalisation. With
`jax_enable_x64` and float64 state the results match `tsim.py` in float64; in float32 they are the training
simulation (not bit-equal to the CUDA kernels, whose sin/cos differ).
"""
import json
import math
import os

# torch (imported by tsim and tobs) would otherwise autoload the torch_tpu backend, which takes the TPU from JAX.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import jax
import jax.numpy as jnp
import numpy as np

FPS = 25
MAX_W, MAX_H = 12, 10
CELLS = MAX_W * MAX_H
MAX_BULLETS = 5
SLOTS = 2 * MAX_BULLETS
DEG = math.pi / 180.0
MOVIE_WIDTH, MOVIE_HEIGHT, HEIGHT_TO_BOTTOM = 692.0, 480.0, 80.0
BULLET_SPEED, BULLET_LIFETIME, BULLET_SUBSTEPS = 4.5, 250, 7
FRAMES_BEFORE_END, FRAMES_FROZEN = 125, 50
FORWARD_SPEED, BACKUP_SPEED, TURN_SPEED, MOVE_STEPS = 4.0, 2.5, 10.0, 5
SLIDE_MIN, SLIDE_MAX, SLIDE_DRAG, ALIGN_SPEED = 0.70, 0.96, 0.30, 2.0
SEPARATION_BASE, SEPARATION_STEPS = 1.0, 5
BW, BH, TW, TH = 61.0, 81.0, 45.0, 77.5
DISPLAY_SCALE = 0.55 / 100.0
SHAPE_BARREL_HALF_WIDTH, SHAPE_BARREL_TIP_Y = 8.5, -55.0
BIG_ID = 1 << 30

PROBES_FRONT = [[-BW / 2, -BH / 2], [-BW / 4, -BH / 2], [BW / 4, -BH / 2], [BW / 2, -BH / 2],
                [-TW / 6, (-TH / 16) * 11], [TW / 6, (-TH / 16) * 11]]
PROBES_REAR = [[-BW / 2, BH / 2], [-BW / 4, BH / 2], [0.0, BH / 2], [BW / 4, BH / 2], [BW / 2, BH / 2]]
PROBES_RIGHT = [[BW / 2, (-BH / 6) * 2], [BW / 2, -BH / 6], [BW / 2, 0.0], [BW / 2, BH / 6], [BW / 2, (BH / 6) * 2]]
PROBES_LEFT = [[-BW / 2, (-BH / 6) * 2], [-BW / 2, -BH / 6], [-BW / 2, 0.0], [-BW / 2, BH / 6], [-BW / 2, (BH / 6) * 2]]
PROBES_ALL = PROBES_FRONT + PROBES_REAR + PROBES_LEFT + PROBES_RIGHT
_D = math.sqrt(0.5)
SEPARATION_DIRS = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [_D, _D], [_D, -_D], [-_D, _D], [-_D, -_D]]


def _sep_offsets():
    rings = np.arange(1, SEPARATION_STEPS + 1, dtype=np.float64) / SEPARATION_STEPS
    dirs = np.array(SEPARATION_DIRS, dtype=np.float64)
    return (rings[:, None, None] * dirs[None, :, :]).reshape(-1, 2)  # ring-major, as the engine searches


# ---------------------------------------------------------------- maze bank (host, once)

def maze_scale(w, h):
    return min((MOVIE_HEIGHT - HEIGHT_TO_BOTTOM) / (h + 0.125), MOVIE_WIDTH / (w + 0.125))


def bank_from_records(records, dtype=np.float32):
    """Maze tables as numpy arrays. Reuses tsim.MazeBank (torch, CPU) for paths, reach and dead ends so both
    simulations read identical tables; adds the float64 geometry tsim computes in set_maze/set_round."""
    import tsim
    tb = tsim.MazeBank.from_records(records, device="cpu")
    w, h = tb.w.numpy().astype(np.int32), tb.h.numpy().astype(np.int32)
    n = len(w)
    scale64 = np.minimum((MOVIE_HEIGHT - HEIGHT_TO_BOTTOM) / (h.astype(np.float64) + 0.125),
                         MOVIE_WIDTH / (w.astype(np.float64) + 0.125))
    half64 = np.floor(scale64 / 16.0)
    gx64 = np.floor(np.arange(MAX_W + 1, dtype=np.float64)[None, :] * scale64[:, None])
    gy64 = np.floor(np.arange(MAX_H + 1, dtype=np.float64)[None, :] * scale64[:, None])
    cx64 = (np.arange(MAX_W, dtype=np.float64)[None, :] + 0.5) * scale64[:, None]
    cy64 = (np.arange(MAX_H, dtype=np.float64)[None, :] + 0.5) * scale64[:, None]
    hw, vw = tb.hw.numpy(), tb.vw.numpy()
    bands = np.zeros((n, 2 * MAX_W + 3, 2 * MAX_H + 3), dtype=bool)
    hwall, vwall = hw.transpose(0, 2, 1), vw
    for offset in range(3):
        bands[:, 1 + offset:1 + offset + 2 * MAX_W:2, 1::2] |= hwall
        bands[:, 1::2, 1 + offset:1 + offset + 2 * MAX_H:2] |= vwall
    return dict(w=w, h=h, hw=hw, vw=vw, wall_rows=pack_rows(bands),
                scale=scale64.astype(dtype), half_t=half64.astype(dtype), gx=gx64.astype(dtype),
                gy=gy64.astype(dtype), cx=cx64.astype(dtype), cy=cy64.astype(dtype),
                reach=tb.reach.numpy(), path=tb.path.numpy(), dead_end=tb.dead_end.numpy(),
                open_sides=tb.open_sides.numpy().astype(np.int32), planes=tb.planes.numpy().astype(dtype))


def pack_rows(bands):
    """Wall bands [..., 2 * MAX_W + 3, 2 * MAX_H + 3] (bool) as one int32 bit mask per x band (bit j: y band j)."""
    weights = 1 << np.arange(bands.shape[-1], dtype=np.int64)
    return (np.asarray(bands).astype(np.int64) * weights).sum(-1).astype(np.int32)


def bank_from_jsonl(path, limit=None, dtype=np.float32):
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
            if limit and len(records) >= limit:
                break
    return bank_from_records(records, dtype)


def device_bank(bank):
    return {k: jnp.asarray(v) for k, v in bank.items()}


# ---------------------------------------------------------------- state

STATE_FIELDS = {
    # maze, per environment (gathered from the bank by maze id)
    "maze_id": ((), jnp.int32), "mw": ((), jnp.int32), "mh": ((), jnp.int32),
    "scale": ((), None), "half_t": ((), None), "gx": ((MAX_W + 1,), None), "gy": ((MAX_H + 1,), None),
    "wall_rows": ((2 * MAX_W + 3,), jnp.int32),     # wall bands, one bit mask per x band (pack_rows)
    "hw": ((MAX_H + 1, MAX_W), jnp.bool_), "vw": ((MAX_W + 1, MAX_H), jnp.bool_),
    # tanks
    "tx": ((2,), None), "ty": ((2,), None), "trot": ((2,), None),
    "alive": ((2,), jnp.bool_), "trigger_released": ((2,), jnp.bool_), "fired": ((2,), jnp.int32),
    "hit_something": ((2,), jnp.bool_), "wall_sliding": ((2,), jnp.bool_),
    # bullets
    "bx": ((SLOTS,), None), "by": ((SLOTS,), None), "bvx": ((SLOTS,), None), "bvy": ((SLOTS,), None),
    "b_active": ((SLOTS,), jnp.bool_), "b_just": ((SLOTS,), jnp.bool_), "b_bounced": ((SLOTS,), jnp.bool_),
    "b_owner": ((SLOTS,), jnp.int32), "b_life": ((SLOTS,), jnp.int32), "b_id": ((SLOTS,), jnp.int32),
    "bullet_depth": ((), jnp.int32),
    # round
    "end_count": ((), jnp.int32), "frozen": ((), jnp.bool_), "winner": ((), jnp.int32), "frame": ((), jnp.int32),
}


def empty_state(n, dtype=jnp.float32):
    state = {k: jnp.zeros((n, *shape), dt or dtype) for k, (shape, dt) in STATE_FIELDS.items()}
    state["end_count"] = jnp.full((n,), -1, jnp.int32)
    state["winner"] = jnp.full((n,), -1, jnp.int32)
    return state


def _where(mask, new, old):
    """Row select with a mask over the leading axis."""
    return jnp.where(mask.reshape(mask.shape + (1,) * (old.ndim - mask.ndim)), new, old)


def set_maze(bank, state, mask, maze):
    """Load bank mazes `maze` [n] into the environments selected by `mask` [n]."""
    s = dict(state)
    s["maze_id"] = jnp.where(mask, maze, s["maze_id"])
    s["mw"] = jnp.where(mask, bank["w"][maze], s["mw"])
    s["mh"] = jnp.where(mask, bank["h"][maze], s["mh"])
    for k in ("scale", "half_t", "gx", "gy", "wall_rows", "hw", "vw"):
        s[k] = _where(mask, bank[k][maze].astype(s[k].dtype), s[k])
    return s


def set_round(bank, state, mask, cells, rotations):
    """Start a round in the masked environments: cells [n, 2, 2] (cell x, y per seat), rotations [n, 2]."""
    s = dict(state)
    m = s["maze_id"]
    seat_x = jnp.take_along_axis(bank["cx"][m], cells[..., 0], axis=1)
    seat_y = jnp.take_along_axis(bank["cy"][m], cells[..., 1], axis=1)
    s["tx"] = _where(mask, seat_x.astype(s["tx"].dtype), s["tx"])
    s["ty"] = _where(mask, seat_y.astype(s["ty"].dtype), s["ty"])
    s["trot"] = _where(mask, rotations.astype(s["trot"].dtype), s["trot"])
    for k, v in (("alive", True), ("trigger_released", True), ("fired", 0), ("hit_something", False),
                 ("wall_sliding", False), ("b_active", False), ("b_just", False), ("bullet_depth", 0),
                 ("end_count", -1), ("frozen", False), ("winner", -1), ("frame", 0)):
        s[k] = _where(mask, jnp.full_like(s[k], v), s[k])
    return s


def norm_rot(deg):
    """Normalise to (-180, 180], as game.rs norm_rot (Rust % is fmod)."""
    d = jnp.fmod(deg, 360.0)
    d = jnp.where(d > 180.0, d - 360.0, d)
    return jnp.where(d <= -180.0, d + 360.0, d)


def reset(bank, state, mask, key):
    """New maze and spawns for the masked environments, drawn as the engine draws them (another RNG stream)."""
    n = state["tx"].shape[0]
    k1, k2, k3 = jax.random.split(key, 3)
    maze = jax.random.randint(k1, (n,), 0, bank["w"].shape[0])
    s = set_maze(bank, state, mask, maze)
    noise = jax.random.uniform(k2, (n, CELLS))
    score = jnp.where(bank["reach"][maze], noise, -1.0)
    picks = jax.lax.top_k(score, 2)[1]
    cells = jnp.stack((picks // MAX_H, picks % MAX_H), axis=-1)
    headings = jax.random.randint(k3, (n, 2), 0, 32).astype(s["trot"].dtype) * 11.25
    return set_round(bank, s, mask, cells, norm_rot(headings))


# ---------------------------------------------------------------- walls (batch axis last)
#
# Layout for TPUs: every per-entity array is [N] or [..., N] with the entities on the last (lane) axis, and the
# per-entity geometry is g = {"scale": [N], "half_t": [N], "rows": [27, N]}. Probe loops are Python loops over [N]
# vectors; nothing has a small last axis (which a TPU pads to 128 lanes) and nothing gathers per element.

def _band(p, scale, half, limit):
    """Band index of coordinate p: grid line k at floor(k * scale) (as the bank's gx/gy: the product is never
    within float32 rounding of an integer unless it is one, so this is exact), its stroke and the gaps."""
    nearest = jnp.clip(jnp.round(p / scale).astype(jnp.int32), 0, limit)
    delta = p - jnp.floor(nearest.astype(p.dtype) * scale)
    return 2 * nearest + (delta > half).astype(jnp.int32) - (delta < -half).astype(jnp.int32) + 1


def wall_hit(g, px, py):
    """Exact square-cap strokes, queried in the grid of wall bands and gaps. px, py: [..., N] for g over N.

    Gather-free: the x band selects its row mask through a chain of selects and the y band is a bit.
    """
    i = _band(px, g["scale"], g["half_t"], MAX_W)
    j = _band(py, g["scale"], g["half_t"], MAX_H)
    rows = g["rows"]
    r = jnp.zeros_like(i)
    for k in range(rows.shape[0]):
        r = jnp.where(i == k, rows[k], r)
    return ((r >> j) & 1) != 0


def _hull(g, rot):
    s = DISPLAY_SCALE * g["scale"]
    th = rot * DEG
    return s, jnp.cos(th), jnp.sin(th)


def _probe_axes(probes, dtype):
    a = np.asarray(probes, np.float64)
    return jnp.asarray(a[:, 0], dtype)[:, None], jnp.asarray(a[:, 1], dtype)[:, None]       # [P, 1]


def probe_hit(g, x, y, rot, probes):
    """Any of the hull probes (a list of (lx, ly) in display units) inside a wall, for tanks [N]: probes [P, N]."""
    s, c, sn = _hull(g, rot)
    lx, ly = _probe_axes(probes, x.dtype)
    return jnp.any(wall_hit(g, x + s * (lx * c - ly * sn), y + s * (lx * sn + ly * c)), axis=0)


def separate(g, x, y, rot, hit):
    """First of the 40 offsets clearing all probes (engine ring/direction order), for tanks [N]:
    candidates x probes [40, 21, N]."""
    offsets = _sep_offsets()
    base = SEPARATION_BASE * g["scale"] / 50.0
    cand_x = x + jnp.asarray(offsets[:, 0], x.dtype)[:, None] * base                 # [40, N]
    cand_y = y + jnp.asarray(offsets[:, 1], x.dtype)[:, None] * base
    s, c, sn = _hull(g, rot)
    lx, ly = _probe_axes(PROBES_ALL, x.dtype)
    dx, dy = s * (lx * c - ly * sn), s * (lx * sn + ly * c)                           # [21, N]
    blocked = jnp.any(wall_hit(g, cand_x[:, None] + dx[None], cand_y[:, None] + dy[None]), axis=1)
    free = ~blocked
    found = jnp.any(free, axis=0)
    pick = jnp.arange(free.shape[0])[:, None] == jnp.argmax(free, axis=0)[None, :]    # one-hot, not a gather
    take = hit & found
    sx = jnp.sum(jnp.where(pick, cand_x, 0), axis=0)
    sy = jnp.sum(jnp.where(pick, cand_y, 0), axis=0)
    return jnp.where(take, sx, x), jnp.where(take, sy, y), ~hit | found


def careful(g, x, y, rot, move, turn_size):
    """The blocked branch of tank_update for tanks [k], from their poses before the frame.

    The separation search (40 offsets x 21 probes) runs only for the tanks whose turned hull overlaps a wall,
    through a nested compaction, since it costs ten times the rest.
    """
    k = x.shape[0]
    sep_capacity = max(8, k // 16)
    hit_something = jnp.zeros((k,), jnp.bool_)
    wall_sliding = jnp.zeros((k,), jnp.bool_)
    tangent_axis = jnp.zeros((k,), jnp.int32)
    eps = jnp.maximum(g["scale"] * 1e-9, 1e-9)
    for _ in range(MOVE_STEPS):
        step_x, step_y, step_rot = x, y, rot
        rot = norm_rot(rot + turn_size)
        hit = probe_hit(g, x, y, rot, PROBES_ALL)
        sx, sy, ok = compact(hit, separate, (g, x, y, rot, hit), (x, y, jnp.ones_like(hit)), sep_capacity)
        wall_sliding = wall_sliding | (hit & ok)
        stuck = hit & ~ok
        x, y = jnp.where(stuck, step_x, sx), jnp.where(stuck, step_y, sy)
        rot = jnp.where(stuck, step_rot, rot)
        hit_something = hit_something | stuck
        rad = (rot - 90.0) * DEG
        dx, dy = jnp.cos(rad) * move, jnp.sin(rad) * move
        lead = jnp.where(move > 0, probe_hit(g, x + dx, y + dy, rot, PROBES_FRONT),
                         probe_hit(g, x + dx, y + dy, rot, PROBES_REAR)) & (move != 0)
        x_blocked = (jnp.abs(dx) > eps) & probe_hit(g, x + dx, y, rot, PROBES_ALL)
        y_blocked = (jnp.abs(dy) > eps) & probe_hit(g, x, y + dy, rot, PROBES_ALL)
        one = x_blocked != y_blocked
        tx = jnp.where(x_blocked, jnp.zeros_like(dx), dx)
        ty = jnp.where(y_blocked, jnp.zeros_like(dy), dy)
        normal = jnp.where(x_blocked, jnp.abs(dx), jnp.abs(dy))
        remaining = jnp.hypot(dx, dy)
        usable = one & (jnp.hypot(tx, ty) > eps) & (remaining > eps)
        retention = jnp.clip(1.0 - SLIDE_DRAG * normal / jnp.maximum(remaining, 1e-30), SLIDE_MIN, SLIDE_MAX)
        tx, ty = tx * retention, ty * retention
        slid = usable & (jnp.hypot(tx, ty) > eps)
        axis = jnp.where(slid, jnp.where(x_blocked, 2, 1), 0)
        nx = jnp.where(lead, jnp.where(usable, x + tx, x), x + dx)
        ny = jnp.where(lead, jnp.where(usable, y + ty, y), y + dy)
        wall_sliding = wall_sliding | (lead & (axis != 0))
        hit_something = hit_something | (lead & (axis == 0))
        tangent_axis = jnp.where(lead & (axis != 0), axis, tangent_axis)
        x, y = nx, ny
    # Contact torque, once a frame: turn up to two degrees toward the wall's direction.
    turning = tangent_axis != 0
    heading = jnp.where(tangent_axis == 1, 90.0, 0.0).astype(rot.dtype)
    first = norm_rot(heading - rot)
    second = norm_rot(norm_rot(heading + 180.0) - rot)
    delta = jnp.where(jnp.abs(first) <= jnp.abs(second), first, second)
    twist = jnp.clip(delta, -ALIGN_SPEED, ALIGN_SPEED)
    new_rot = norm_rot(rot + twist)
    accept = turning & (jnp.abs(twist) >= 1e-9) & ~probe_hit(g, x, y, new_rot, PROBES_ALL)
    rot = jnp.where(accept, new_rot, rot)
    return x, y, rot, hit_something, wall_sliding


# ---------------------------------------------------------------- compaction

def compact(mask, fn, args, base, capacity):
    """Apply `fn` (on a batch) only to the entities where `mask` [M] is true; the others keep `base`.

    args and base are pytrees of arrays with the entity axis last (length M). capacity is one buffer size or
    several (tiers): the entities are gathered into the smallest buffer that holds them all, and if none does, the
    dense form runs instead (lax.switch), so the result never depends on the capacities.
    """
    m = mask.shape[0]
    sizes = capacity if isinstance(capacity, (tuple, list)) else (capacity,)
    caps = sorted({int(c) for c in sizes if 0 < c < m})

    def dense(_):
        out = fn(*args)
        return tuple(jnp.where(mask, o, b) for o, b in zip(out, base))

    def sparse(size):
        def run(_):
            idx = jnp.nonzero(mask, size=size, fill_value=m)[0]
            safe = jnp.minimum(idx, m - 1)
            out = fn(*jax.tree_util.tree_map(lambda a: a[..., safe], args))
            return tuple(b.at[..., idx].set(o, mode="drop") for o, b in zip(out, base))
        return run

    if not caps:
        return dense(None)
    branches = [sparse(c) for c in caps] + [dense]
    which = jnp.searchsorted(jnp.asarray(caps, jnp.int32), jnp.sum(mask).astype(jnp.int32))
    return jax.lax.switch(which, branches, None)


# ---------------------------------------------------------------- tanks (flat over [n * 2])

def geometry(state, env):
    """Per-entity geometry for entities in environments env [N]."""
    return dict(scale=state["scale"][env], half_t=state["half_t"][env], rows=state["wall_rows"][env].T)


def env_geometry(state, per_env):
    """Per-entity geometry for entities laid out [n, per_env] and flattened (row-major) to [n * per_env]."""
    return dict(scale=jnp.repeat(state["scale"], per_env), half_t=jnp.repeat(state["half_t"], per_env),
                rows=jnp.repeat(state["wall_rows"].T, per_env, axis=1))


def tank_step(state, env, x, y, rot, buttons, active, capacity=None, g=None):
    """Frame update of flat tanks (env [m] indexes the environment). buttons is the nine-way held move.
    g: geometry(state, env), when the caller already has it (ghost rollouts reuse it for 48 frames)."""
    m = x.shape[0]
    capacity = capacity or (max(64, m // 32), max(64, m // 8))
    g = geometry(state, env) if g is None else g
    initial = x, y, rot
    throttle, turn = buttons // 3, buttons % 3
    scale = g["scale"]
    move = jnp.where(throttle == 2, FORWARD_SPEED, jnp.where(throttle == 0, -BACKUP_SPEED, 0.0)).astype(x.dtype) \
        * (scale / 50.0) / MOVE_STEPS
    turn_size = ((turn - 1).astype(x.dtype) * TURN_SPEED) / MOVE_STEPS
    wants = active & (buttons != 4)
    hit0 = wants & probe_hit(g, x, y, rot, PROBES_ALL)
    sep = lambda gg, a, b, c, h: separate(gg, a, b, c, h)[:2]
    x, y = compact(hit0, sep, (g, x, y, rot, hit0), (x, y), max(8, m // 32))   # rare: overlapping at the start
    old_x, old_y, old_rot = x, y, rot

    # Optimistic pass: all five substeps, ignoring walls.
    for _ in range(MOVE_STEPS):
        rot = norm_rot(rot + turn_size)
        rad = (rot - 90.0) * DEG
        x = x + jnp.cos(rad) * move
        y = y + jnp.sin(rad) * move
    blocked = active & probe_hit(g, x, y, rot, PROBES_ALL)
    false = jnp.zeros_like(active)
    x, y, rot, hit_something, wall_sliding = compact(
        blocked, careful, (g, old_x, old_y, old_rot, move, turn_size),
        (x, y, rot, false, false), capacity)

    # Button controllers keep the ten-degree lattice.
    offset = jnp.fmod(360.0 + rot, TURN_SPEED)
    snap = ~hit_something & (turn_size != 0) & (offset != 0)
    snapped = jnp.where(offset < TURN_SPEED / 2, norm_rot(rot - offset), norm_rot(rot + (TURN_SPEED - offset)))
    rot = jnp.where(snap, snapped, rot)
    x, y, rot = (jnp.where(active, a, b) for a, b in zip((x, y, rot), initial))
    return x, y, rot, hit_something & active, wall_sliding & active


# ---------------------------------------------------------------- bullets

def muzzle(scale, x, y, rot):
    rad = (rot - 90.0) * DEG
    c, s = jnp.cos(rad), jnp.sin(rad)
    return (x + c * scale * 4.5 / 16.0, y + s * scale * 4.5 / 16.0,
            c * BULLET_SPEED / BULLET_SUBSTEPS * (scale / 50.0),
            s * BULLET_SPEED / BULLET_SUBSTEPS * (scale / 50.0))


def _spawn(state, pressed, seat):
    s = dict(state)
    shoot = pressed & s["trigger_released"][:, seat] & (s["fired"][:, seat] < MAX_BULLETS)
    slot = jnp.argmax(~s["b_active"], axis=1)
    onehot = (jnp.arange(SLOTS)[None, :] == slot[:, None]) & shoot[:, None]
    bx, by, bvx, bvy = muzzle(s["scale"], s["tx"][:, seat], s["ty"][:, seat], s["trot"][:, seat])
    s["bullet_depth"] = s["bullet_depth"] + shoot.astype(jnp.int32)
    for k, v in (("bx", bx), ("by", by), ("bvx", bvx), ("bvy", bvy)):
        s[k] = jnp.where(onehot, v[:, None], s[k])
    for k, v in (("b_active", True), ("b_just", True), ("b_bounced", False), ("b_owner", seat),
                 ("b_life", BULLET_LIFETIME)):
        s[k] = jnp.where(onehot, jnp.asarray(v, s[k].dtype), s[k])
    s["b_id"] = jnp.where(onehot, s["bullet_depth"][:, None], s["b_id"])
    s["fired"] = s["fired"].at[:, seat].add(shoot.astype(jnp.int32))
    s["trigger_released"] = s["trigger_released"].at[:, seat].set(s["trigger_released"][:, seat] & ~shoot)
    return s, shoot


def bullet_step(g, x, y, vx, vy, bounced):
    """Wall-only frame of flat bullets [N] (g over N, as env_geometry): seven substeps with the engine's ricochet
    rule. Returns the new state and the number of wall contacts."""
    events = jnp.zeros(x.shape, jnp.int32)
    for _ in range(BULLET_SUBSTEPS):
        px, py = x, y
        x, y = x + vx, y + vy
        hits = wall_hit(g, jnp.stack((x, px - vx, px + vx)), jnp.stack((y, py + vy, py - vy)))   # [3, N]
        hit, on_x, on_y = hits[0], hits[1], hits[2]
        flip_y = hit & ~(on_y & ~on_x)
        flip_x = hit & ~(on_x & ~on_y)
        vx, vy = jnp.where(flip_x, -vx, vx), jnp.where(flip_y, -vy, vy)
        x, y = jnp.where(hit, px + vx, x), jnp.where(hit, py + vy, y)
        events = events + hit.astype(jnp.int32)
    frame_bounce = events != 0
    return x, y, vx, vy, bounced | frame_bounce, events


def point_in_shape(x, y, rot, bx, by, disp):
    c, sn = jnp.cos(rot * DEG), jnp.sin(rot * DEG)
    dx, dy = bx - x, by - y
    lx, ly = (dx * c + dy * sn) / disp, (-dx * sn + dy * c) / disp
    return ((lx >= -BW / 2) & (lx <= BW / 2) & (ly >= -BH / 2) & (ly <= BH / 2)) | \
           ((jnp.abs(lx) <= SHAPE_BARREL_HALF_WIDTH) & (ly >= SHAPE_BARREL_TIP_Y) & (ly <= 0.0))


def _bullets(state):
    s = dict(state)
    n = s["bx"].shape[0]
    moving = s["b_active"] & ~s["b_just"] & ~s["frozen"][:, None]
    s["b_just"] = jnp.zeros_like(s["b_just"])
    g = env_geometry(s, SLOTS)
    flat = bullet_step(g, *(s[k].reshape(-1) for k in ("bx", "by", "bvx", "bvy", "b_bounced")))
    nx, ny, nvx, nvy, nb, ev = (v.reshape(n, SLOTS) for v in flat)
    for k, v in (("bx", nx), ("by", ny), ("bvx", nvx), ("bvy", nvy), ("b_bounced", nb)):
        s[k] = jnp.where(moving, v, s[k])
    seat = jnp.arange(2)[None, :, None]
    inside = point_in_shape(s["tx"][..., None], s["ty"][..., None], s["trot"][..., None],
                            s["bx"][:, None], s["by"][:, None], DISPLAY_SCALE * s["scale"][:, None, None])
    dangerous = (s["b_owner"][:, None] != seat) | s["b_bounced"][:, None]
    hits = moving[:, None] & s["alive"][..., None] & dangerous & inside
    first = jnp.min(jnp.where(hits, s["b_id"][:, None], BIG_ID), axis=-1, keepdims=True)
    kills = hits & (s["b_id"][:, None] == first)
    s["alive"] = s["alive"] & ~jnp.any(kills, -1)
    removed = jnp.any(kills, 1)
    s["end_count"] = jnp.where(jnp.any(removed, 1), FRAMES_BEFORE_END, s["end_count"])
    s["b_life"] = s["b_life"] - moving.astype(jnp.int32)
    expired = moving & (s["b_life"] <= 0) & ~removed
    returned = jnp.sum(kills, 1).astype(jnp.int32) + expired.astype(jnp.int32)
    owner = jax.nn.one_hot(s["b_owner"], 2, dtype=jnp.int32)          # [n, SLOTS, 2]
    s["fired"] = s["fired"] - jnp.einsum("nb,nbs->ns", returned, owner)
    s["b_active"] = s["b_active"] & ~(removed | expired)
    return s, moving & (ev != 0), removed, expired


def step(state, actions, capacity=None):
    """Advance one frame with actions [n, 2] in 0..17. Returns (state, scored [n], info)."""
    s = dict(state)
    n = s["tx"].shape[0]
    s["frame"] = s["frame"] + 1
    ending = jnp.sum(s["alive"], 1) <= 1
    s["end_count"] = jnp.where(ending & (s["end_count"] >= 0), s["end_count"] - 1, s["end_count"])
    scored = ending & (s["end_count"] == FRAMES_FROZEN) & ~s["frozen"]
    s["frozen"] = s["frozen"] | scored
    survivor = jnp.where(s["alive"][:, 0], 0, jnp.where(s["alive"][:, 1], 1, 2))
    s["winner"] = jnp.where(scored, survivor, s["winner"])
    active = s["alive"] & ~s["frozen"][:, None]
    env = jnp.repeat(jnp.arange(n), 2)
    x, y, rot, hit, slide = tank_step(s, env, s["tx"].reshape(-1), s["ty"].reshape(-1), s["trot"].reshape(-1),
                                      (actions // 2).reshape(-1), active.reshape(-1), capacity)
    s["tx"], s["ty"], s["trot"] = x.reshape(n, 2), y.reshape(n, 2), rot.reshape(n, 2)
    s["hit_something"] = jnp.where(active, hit.reshape(n, 2), s["hit_something"])
    s["wall_sliding"] = jnp.where(active, slide.reshape(n, 2), s["wall_sliding"])
    fire = (actions % 2 == 1) & active
    shots = []
    for seat in (0, 1):
        s, shoot = _spawn(s, fire[:, seat], seat)
        shots.append(shoot)
    s["trigger_released"] = s["trigger_released"] | (active & ~fire)
    s, bounced, removed, expired = _bullets(s)
    info = dict(shots=jnp.stack(shots, 1), bounced=bounced, removed=removed, expired=expired)
    return s, scored, info


def bullets_in_order(state):
    """Active bullets in creation order: positions [n, SLOTS, 2] and a mask (as the engine lists them)."""
    order = jnp.argsort(jnp.where(state["b_active"], state["b_id"], BIG_ID), axis=1)
    pos = jnp.stack((jnp.take_along_axis(state["bx"], order, 1), jnp.take_along_axis(state["by"], order, 1)), -1)
    return pos, jnp.take_along_axis(state["b_active"], order, 1)
