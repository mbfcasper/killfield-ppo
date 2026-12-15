"""tobs contract v1 observations in JAX: a functional port of `tfeat2.py` (its tensor reference path).

`FeatureState` there is a mutable history; here it is a dict carried next to the simulation state:

    hist = init_history(state)                       # after jsim.reset
    hist = reset_history(state, hist, mask)          # after resetting the masked environments
    hist = after_step(state, hist, actions)          # after jsim.step
    obs  = observe(bank, state, hist)                # dict with the tobs.Obs fields

One change of method, not of result: the wall-only bullet forecasts are recomputed from the current bullet state
every frame instead of being cached from birth and shifted. The physics is deterministic, so the trajectories are
the same numbers; it trades memory and bookkeeping for compute, which suits a TPU.

Time zero is the observed state. Frame t first moves the tanks, then tests moving bullets at their new positions.
A release frame has a muzzle position but no hit test.
"""
import jax
import jax.numpy as jnp

import jsim as S

ACTIONS, MOVES, SHOTS, HORIZON, RAYS, HISTORY = 18, 9, 5, 48, 16, 4
SHOT_TURNS = (0, -1, 1, -2, 2)
SHOT_DELAY = (0, 0, 0, 1, 1)
SINGLE_MOVES = (7, 1, 3, 5)                  # forward, reverse, left, right
STEP_X, STEP_Y = (0, 1, 0, -1), (-1, 0, 1, 0)  # N, E, S, W
T = HORIZON + 1


def axes(rot):
    angle = (rot - 90) * S.DEG
    return jnp.cos(angle), jnp.sin(angle)


def ego(dx, dy, fx, fy):
    return dx * fx + dy * fy, -dx * fy + dy * fx


def first_frame(mask):
    """First true along the last axis (index 0 is frame 1); HORIZON + 1 when none."""
    return jnp.where(jnp.any(mask, -1), jnp.argmax(mask, -1) + 1, HORIZON + 1)


def time_feature(t, dtype):
    return jnp.minimum(t, HORIZON).astype(dtype) / HORIZON


def moving_frames(state):
    """Frames before scheduled teardown assuming no further deaths in the rollout."""
    settling = jnp.clip(state["end_count"] - S.FRAMES_FROZEN - 1, 0, HORIZON)
    return jnp.where(state["frozen"], 0, jnp.where(jnp.all(state["alive"], 1), HORIZON, settling))


# ---------------------------------------------------------------- ghosts: each seat's 9 held moves for 48 frames

def ghost_rollouts(state, capacity=None):
    n = state["tx"].shape[0]
    m = n * 2 * MOVES
    env = jnp.repeat(jnp.arange(n), 2 * MOVES)
    moves = jnp.tile(jnp.arange(MOVES), n * 2)
    active = jnp.repeat((state["alive"] & ~state["frozen"][:, None]).reshape(-1), MOVES)
    limit = jnp.repeat(moving_frames(state), 2 * MOVES)
    pose0 = tuple(jnp.repeat(state[k].reshape(-1), MOVES) for k in ("tx", "ty", "trot"))
    capacity = capacity or (max(256, m // 16), max(256, m // 4))     # few ghosts touch a wall
    g = S.geometry(state, env)

    def frame(carry, t):
        x, y, rot, stopped = carry
        x, y, rot, hit, slide = S.tank_step(state, env, x, y, rot, moves, active & (t <= limit), capacity, g)
        stopped = jnp.where(hit & (stopped > t), t, stopped)
        return (x, y, rot, stopped), (x, y, rot, hit | slide)

    stopped0 = jnp.full((m,), HORIZON + 1, jnp.int32)
    (_, _, _, stopped), (xs, ys, rots, contacts) = jax.lax.scan(
        frame, (*pose0, stopped0), jnp.arange(1, HORIZON + 1, dtype=jnp.int32))
    shape = (n, 2, MOVES)

    def history(first, rest):
        return jnp.concatenate((first[None], rest), 0).T.reshape(*shape, T)

    return dict(x=history(pose0[0], xs), y=history(pose0[1], ys), rot=history(pose0[2], rots),
                stopped=stopped.reshape(shape), contact=contacts[0].reshape(shape))


# ---------------------------------------------------------------- wall-only bullet forecasts

def forecast(state):
    """Per slot: positions [n, SLOTS, T] and masks, as tfeat2.Forecast after its _life update."""
    n = state["bx"].shape[0]
    g = S.env_geometry(state, S.SLOTS)        # bullets flattened to [n * SLOTS]: the lane axis on a TPU

    def frame(carry, _):
        x, y, vx, vy, b = carry
        x, y, vx, vy, b, events = S.bullet_step(g, x, y, vx, vy, b)
        return (x, y, vx, vy, b), (x, y, b, events != 0)

    start = tuple(state[k].reshape(-1) for k in ("bx", "by", "bvx", "bvy", "b_bounced"))
    _, outs = jax.lax.scan(frame, start, None, length=HORIZON)
    xs, ys, bs, es = (v.reshape(HORIZON, n, S.SLOTS) for v in outs)

    def raw(first, rest):
        return jnp.moveaxis(jnp.concatenate((first[None], rest), 0), 0, -1)       # [n, SLOTS, T]

    raw_x, raw_y = raw(state["bx"], xs), raw(state["by"], ys)
    raw_b = raw(state["b_bounced"], bs)
    raw_e = raw(jnp.zeros_like(state["b_bounced"]), es)
    t = jnp.arange(T)
    elapsed = jnp.minimum(t[None, :], moving_frames(state)[:, None])                # [n, T]
    idx = jnp.broadcast_to(elapsed[:, None, :], raw_x.shape)
    fx, fy, fb = (jnp.take_along_axis(v, idx, -1) for v in (raw_x, raw_y, raw_b))
    moving = (t[None, :] > 0) & (elapsed == t[None, :])
    life = state["b_life"][..., None]
    active = state["b_active"][..., None]
    return dict(x=fx, y=fy, bounced=fb, event=moving[:, None, :] & raw_e,
                alive=active & (elapsed[:, None, :] < life),
                hittable=active & moving[:, None, :] & (elapsed[:, None, :] <= life))


# ---------------------------------------------------------------- tables

def dodge_table(state, ghost, f):
    x, y, rot = (ghost[k][..., None, 1:] for k in ("x", "y", "rot"))                 # [n,2,9,1,48]
    bx, by = (f[k][:, None, None, :, 1:] for k in ("x", "y"))                        # [n,1,1,10,48]
    scale = state["scale"][:, None, None, None, None]
    seat = jnp.arange(2)[None, :, None]
    own = state["b_owner"][:, None] == seat                                          # [n,2,10]
    danger = f["hittable"][:, None, :, 1:] & (~own[..., None] | f["bounced"][:, None, :, 1:])   # [n,2,10,48]
    hits = danger[:, :, None] & S.point_in_shape(x, y, rot, bx, by, S.DISPLAY_SCALE * scale)
    times = first_frame(hits)                                                        # [n,2,9,10]
    first = jnp.min(times, -1)
    tied = (times == first[..., None]) & (times <= HORIZON)
    slot = jnp.argmin(jnp.where(tied, state["b_id"][:, None, None], S.BIG_ID), -1)    # [n,2,9]
    own_hit = jnp.take_along_axis(own, slot, 2) & (first <= HORIZON)
    gap = jnp.where(danger[:, :, None], jnp.hypot(x - bx, y - by), jnp.inf)
    gap = jnp.min(gap, (-1, -2))
    gap = jnp.minimum(gap / (4 * state["scale"][:, None, None]), 1)
    dt = state["tx"].dtype
    table = jnp.stack((time_feature(first, dt), gap, own_hit.astype(dt), time_feature(ghost["stopped"], dt)), -1)
    return table, jnp.sum(times <= HORIZON, 2)


def shot_table(state, ghost):
    turns = jnp.asarray(SHOT_TURNS)
    release = jnp.asarray(SHOT_DELAY) + 1
    move = 4 + jnp.sign(turns)
    sx, sy, sr = (ghost[k][:, :, move, release] for k in ("x", "y", "rot"))          # [n,2,5]
    scale = state["scale"][:, None, None]
    x, y, vx, vy = S.muzzle(scale, sx, sy, sr)
    bounced = jnp.zeros_like(x, dtype=jnp.bool_)
    count = jnp.zeros_like(x, dtype=jnp.int32)
    limit = moving_frames(state)[:, None, None]
    shape = x.shape                                                                  # [n,2,5]
    g = S.env_geometry(state, 2 * len(SHOT_TURNS))                                   # flattened to [n * 10]
    gate = jnp.broadcast_to(release[None, None, :], shape).reshape(-1)
    stop_at = jnp.broadcast_to(limit, shape).reshape(-1)

    def frame(carry, t):
        x, y, vx, vy, bounced, count = carry
        nx, ny, nvx, nvy, nb, events = S.bullet_step(g, x, y, vx, vy, bounced)
        moving = (t > 1) & (t > gate) & (t <= stop_at)
        x, y, vx, vy, bounced = (jnp.where(moving, a, b) for a, b in
                                 zip((nx, ny, nvx, nvy, nb), (x, y, vx, vy, bounced)))
        count = count + (events * moving).astype(count.dtype)
        return (x, y, vx, vy, bounced, count), (x, y, count)

    start = tuple(v.reshape(-1) for v in (x, y, vx, vy, bounced, count))
    _, outs = jax.lax.scan(frame, start, jnp.arange(1, HORIZON + 1, dtype=jnp.int32))
    xs, ys, cs = (v.reshape(HORIZON, *shape) for v in outs)
    bx, by, counts = (jnp.moveaxis(v, 0, -1) for v in (xs, ys, cs))                  # [n,2,5,48]
    disp = S.DISPLAY_SCALE * state["scale"][:, None, None, None]
    frame_no = jnp.arange(1, HORIZON + 1)
    eligible = (frame_no > release[:, None]) & (frame_no <= limit[..., None])        # [n,1,5,48]
    target = (jnp.flip(ghost[k], 1)[:, :, None, :, 1:] for k in ("x", "y", "rot"))   # [n,2,1,9,48]
    hit = S.point_in_shape(*target, bx[..., None, :], by[..., None, :], disp[..., None])
    times = first_frame(hit & eligible[..., None, :])                                 # [n,2,5,9]
    first = jnp.min(times, -1)
    self_time = first_frame((counts > 0) & S.point_in_shape(sx[..., None], sy[..., None], sr[..., None],
                                                            bx, by, disp))
    stop = jnp.minimum(jnp.minimum(first, self_time), HORIZON) - 1
    before_hit = jnp.take_along_axis(counts, stop[..., None], -1)[..., 0]
    seat = jnp.arange(2)[None, :, None]
    own = state["b_active"][:, None] & (state["b_owner"][:, None] == seat)            # [n,2,10]
    ammo = jnp.sum(own[..., None] & (state["b_life"][:, None, :, None] > release - 1), 2) < S.MAX_BULLETS
    dt = state["tx"].dtype
    return jnp.concatenate(((times <= HORIZON).astype(dt), time_feature(first, dt)[..., None],
                            time_feature(self_time, dt)[..., None],
                            jnp.minimum(before_hit.astype(dt) / 4, 1)[..., None], ammo.astype(dt)[..., None]), -1)


def ray_distance(state, dx, dy):
    """Exact ray/AABB slab intersections in pixels against every wall stroke. dx, dy: [n, 2, R] unit."""
    def slab(origin, direction, low, high):
        parallel = direction == 0
        denom = jnp.where(parallel, 1, direction)
        a, b = (low - origin) / denom, (high - origin) / denom
        inside = (low <= origin) & (origin <= high)
        entry = jnp.where(parallel, jnp.where(inside, -jnp.inf, jnp.inf), jnp.minimum(a, b))
        exit_ = jnp.where(parallel, jnp.where(inside, jnp.inf, -jnp.inf), jnp.maximum(a, b))
        return entry, exit_

    n = state["tx"].shape[0]
    x, y = state["tx"][..., None, None], state["ty"][..., None, None]
    dx, dy = dx[..., None], dy[..., None]
    half = state["half_t"][:, None, None, None]
    gx, gy = state["gx"], state["gy"]

    def strokes(lower_x, upper_x, lower_y, upper_y, exists):
        bounds = [jnp.broadcast_to(v, exists.shape).reshape(n, 1, 1, -1) for v in (lower_x, upper_x, lower_y, upper_y)]
        x0, x1 = slab(x, dx, bounds[0] - half, bounds[1] + half)
        y0, y1 = slab(y, dy, bounds[2] - half, bounds[3] + half)
        enter = jnp.maximum(jnp.maximum(x0, y0), 0)
        valid = (enter <= jnp.minimum(x1, y1)) & exists.reshape(n, 1, 1, -1)
        return jnp.min(jnp.where(valid, enter, jnp.inf), -1)

    hw, vw = state["hw"], state["vw"]
    horizontal = strokes(gx[:, None, :-1], gx[:, None, 1:], gy[:, :, None], gy[:, :, None], hw)
    vertical = strokes(gx[:, :, None], gx[:, :, None], gy[:, None, :-1], gy[:, None, 1:], vw)
    return jnp.minimum(horizontal, vertical)


# ---------------------------------------------------------------- bullets in each seat's frame

def bullet_features(state, f, move_hits, fx, fy):
    s = state
    dt = s["tx"].dtype
    scale = s["scale"][:, None, None]

    def position(x, y):
        return ego((x[:, None] - s["tx"][..., None]) / (8 * scale),
                   (y[:, None] - s["ty"][..., None]) / (8 * scale), fx[..., None], fy[..., None])

    p = position(s["bx"], s["by"])
    speed = jnp.maximum(jnp.hypot(s["bvx"], s["bvy"]), jnp.finfo(dt).tiny)
    direction = ego((s["bvx"] / speed)[:, None], (s["bvy"] / speed)[:, None], fx[..., None], fy[..., None])
    seat = jnp.arange(2)[None, :, None]
    own = s["b_owner"][:, None] == seat

    def seats(v):
        return jnp.broadcast_to(v[:, None], own.shape)

    gap = jnp.hypot(f["x"][:, None] - s["tx"][..., None, None], f["y"][:, None] - s["ty"][..., None, None])
    gap = jnp.where((f["alive"] | f["hittable"])[:, None], gap, jnp.inf)
    t = jnp.argmin(gap, -1)
    gap = jnp.min(gap, -1)
    t = time_feature(t, dt)
    gap = jnp.minimum(gap / (4 * scale), 1)
    fraction = move_hits.astype(dt) / MOVES
    bounce = first_frame(f["event"][..., 1:] & f["hittable"][..., 1:])
    future = []
    for offset in (8, 24):
        at = jnp.clip(s["b_life"], 0, offset)[..., None]
        future.extend(position(*(jnp.take_along_axis(f[k], at, -1)[..., 0] for k in ("x", "y"))))
    features = jnp.stack((*p, *direction, own.astype(dt), seats(s["b_bounced"]).astype(dt),
                          seats(s["b_life"].astype(dt) / S.BULLET_LIFETIME),
                          t, gap, jnp.flip(t, 1), jnp.flip(gap, 1), fraction, jnp.flip(fraction, 1),
                          seats(time_feature(bounce, dt)), *future), -1)
    mask = seats(s["b_active"])
    return jnp.where(mask[..., None], features, 0), mask


# ---------------------------------------------------------------- history

def init_history(state):
    n = state["tx"].shape[0]
    hist = dict(previous=jnp.zeros((n, 2, 3), state["tx"].dtype),
                motion=jnp.zeros((n, 2, HISTORY, 3), state["tx"].dtype),
                age=jnp.full((n, 2), HORIZON, jnp.int32), fired=jnp.zeros((n, 2), jnp.bool_),
                action=jnp.full((n, 2), 8, jnp.int32), ids=jnp.full((n, S.SLOTS), -1, jnp.int32))
    return reset_history(state, hist, jnp.ones((n,), jnp.bool_))


def reset_history(state, hist, mask):
    h = dict(hist)
    pose = jnp.stack((state["tx"], state["ty"], state["trot"]), -1)
    h["previous"] = S._where(mask, pose, h["previous"])
    h["motion"] = S._where(mask, jnp.zeros_like(h["motion"]), h["motion"])
    h["age"] = S._where(mask, jnp.full_like(h["age"], HORIZON), h["age"])
    h["fired"] = S._where(mask, jnp.zeros_like(h["fired"]), h["fired"])
    h["action"] = S._where(mask, jnp.full_like(h["action"], 8), h["action"])
    ids = jnp.where(state["b_active"], state["b_id"], -1)
    h["ids"] = S._where(mask, ids, h["ids"])
    return h


def after_step(state, hist, actions):
    h = dict(hist)
    x, y, rot = h["previous"][..., 0], h["previous"][..., 1], h["previous"][..., 2]
    fx, fy = axes(rot)
    unit = 4 * state["scale"][:, None] / 50
    forward, right = ego((state["tx"] - x) / unit, (state["ty"] - y) / unit, fx, fy)
    delta = jnp.stack((forward, right, S.norm_rot(state["trot"] - rot) / S.TURN_SPEED), -1)
    h["motion"] = jnp.concatenate((delta[:, :, None], h["motion"][:, :, :-1]), 2)
    h["previous"] = jnp.stack((state["tx"], state["ty"], state["trot"]), -1)
    new = state["b_active"] & (h["ids"] != state["b_id"])
    h["fired"] = jnp.stack([jnp.any(new & (state["b_owner"] == seat), 1) for seat in (0, 1)], 1)
    h["age"] = jnp.where(h["fired"], 0, jnp.minimum(h["age"] + 1, HORIZON))
    h["action"] = actions.astype(jnp.int32)
    h["ids"] = jnp.where(state["b_active"], state["b_id"], -1)
    return h


# ---------------------------------------------------------------- the observation

def cell_neighbors(x, y, width, height):
    sx, sy = jnp.asarray(STEP_X), jnp.asarray(STEP_Y)
    nx, ny = x[..., None] + sx, y[..., None] + sy
    inside = (nx >= 0) & (nx < width[..., None]) & (ny >= 0) & (ny < height[..., None])
    source = (x * S.MAX_H + y)[..., None]
    return jnp.where(inside, nx * S.MAX_H + ny, source), inside


def observe(bank, state, hist, capacity=None):
    """The tobs v1 observation as a dict of arrays (pub, priv, rel, glob, bullets, bullet_mask, cell, maze, maze_id)."""
    s = state
    dt = s["tx"].dtype
    n = s["tx"].shape[0]
    ghost = ghost_rollouts(s, capacity)
    f = forecast(s)
    dodge, move_hits = dodge_table(s, ghost, f)
    shots = shot_table(s, ghost)
    fx, fy = axes(s["trot"])
    bullets, mask = bullet_features(s, f, move_hits, fx, fy)
    scale = s["scale"][:, None]
    x, y = s["tx"] / scale, s["ty"] / scale
    cx = jnp.minimum(jnp.maximum(jnp.floor(x).astype(jnp.int32), 0), s["mw"][:, None] - 1)
    cy = jnp.minimum(jnp.maximum(jnp.floor(y).astype(jnp.int32), 0), s["mh"][:, None] - 1)
    cell = cx * S.MAX_H + cy
    maze_id = s["maze_id"][:, None]
    planes = bank["planes"][s["maze_id"]].astype(dt)
    depth = jnp.nan_to_num(bank["dead_end"][maze_id, cell]).astype(dt) / 5
    sides = bank["open_sides"][maze_id, cell].astype(dt) / 4
    seat = jnp.arange(2)[None, :, None]
    own = s["b_active"][:, None] & (s["b_owner"][:, None] == seat)
    st = jnp.stack((x - jnp.floor(x), y - jnp.floor(y), jnp.sin(s["trot"] * S.DEG), jnp.cos(s["trot"] * S.DEG),
                    jnp.remainder(s["trot"], S.TURN_SPEED) / S.TURN_SPEED,
                    1 - jnp.sum(own, -1).astype(dt) / S.MAX_BULLETS,
                    jnp.sum(own & s["b_bounced"][:, None], -1).astype(dt) / S.MAX_BULLETS,
                    hist["age"].astype(dt) / HORIZON, s["alive"].astype(dt)), -1)
    offsets = jnp.arange(RAYS, dtype=dt) * (360 / RAYS)
    rdx, rdy = axes(s["trot"][..., None] + offsets)
    dx, dy = jnp.flip(s["tx"], 1) - s["tx"], jnp.flip(s["ty"], 1) - s["ty"]
    distance = jnp.hypot(dx, dy)
    divisor = jnp.where(distance > 0, distance, 1)
    ux, uy = dx / divisor, dy / divisor
    rays = ray_distance(s, jnp.concatenate((rdx, ux[..., None]), -1), jnp.concatenate((rdy, uy[..., None]), -1))
    sight = rays[..., -1] > distance
    rays = jnp.minimum(rays[..., :-1] / (8 * scale[..., None]), 1)
    place = jnp.stack((cx.astype(dt) / S.MAX_W, cy.astype(dt) / S.MAX_H, depth, sides), -1)
    contact = ghost["contact"][:, :, jnp.asarray(SINGLE_MOVES)].astype(dt)
    pub = jnp.concatenate((st, hist["motion"].reshape(n, 2, -1), rays, contact, place,
                           dodge.reshape(n, 2, -1), shots.reshape(n, 2, -1)), -1)
    a = hist["action"]
    priv = jnp.stack((s["trigger_released"], s["hit_something"], s["wall_sliding"],
                      a // 6 - 1, a % 6 // 2 - 1, a % 2), -1).astype(dt)
    forward, right = ego(dx / (8 * scale), dy / (8 * scale), fx, fy)
    heading_cos, heading_sin = ego(jnp.flip(fx, 1), jnp.flip(fy, 1), fx, fy)
    bearing_cos, bearing_sin = ego(-ux, -uy, jnp.flip(fx, 1), jnp.flip(fy, 1))
    target = jnp.flip(cell, 1)
    length = bank["path"][maze_id, cell, target].astype(jnp.int32)
    nb, in_maze = cell_neighbors(cx, cy, s["mw"][:, None], s["mh"][:, None])
    left = bank["path"][maze_id[..., None], nb, target[..., None]].astype(jnp.int32)
    walls = planes[jnp.arange(n)[:, None, None], jnp.arange(1, 5)[None, None, :], cy[..., None], cx[..., None]]
    shortest = in_maze & (walls == 0) & (length[..., None] < 255) & (left + 1 == length[..., None])
    first = jnp.argmax(shortest, -1)
    anyp = jnp.any(shortest, -1)
    pf, pr = ego((jnp.asarray(STEP_X)[first] * anyp).astype(dt), (jnp.asarray(STEP_Y)[first] * anyp).astype(dt), fx, fy)
    path = jnp.where(length == 255, 1, length.astype(dt) / 40)
    rel = jnp.stack((forward, right, distance / (12 * scale), heading_sin, heading_cos, bearing_sin, bearing_cos,
                     path.astype(dt), pf, pr, jnp.flip(hist["fired"], 1).astype(dt), sight.astype(dt)), -1)
    settlement = jnp.maximum(s["end_count"] - S.FRAMES_FROZEN, 0).astype(dt) / (S.FRAMES_BEFORE_END - S.FRAMES_FROZEN)
    glob = jnp.stack((settlement, s["frame"].astype(dt) / 1000, jnp.sum(s["b_active"], -1).astype(dt) / S.SLOTS,
                      s["mw"].astype(dt) / S.MAX_W, s["mh"].astype(dt) / S.MAX_H, s["scale"] / 100), -1)
    return dict(pub=pub, priv=priv, rel=rel, glob=glob, bullets=bullets, bullet_mask=mask, cell=cell,
                maze=planes, maze_id=s["maze_id"])
