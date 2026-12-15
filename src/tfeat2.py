"""Public observations and exact held-button counterfactuals for the tensor duel.

Time zero is the observed state. Frame t first moves the tanks, then tests moving
bullets at their new positions. A release frame has a muzzle position but no hit test.
"""
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from weakref import WeakKeyDictionary

import torch

import tobs as O
import tkern as K
from tsim import (BULLET_LIFETIME, DEG, DISPLAY_SCALE, FRAMES_BEFORE_END, FRAMES_FROZEN,
                  MAX_BULLETS, TURN_SPEED, cell_neighbors, norm_rot, point_in_shape)


def _names():
    moves = [f"{throttle}_{turn}" for throttle in ("reverse", "neutral", "forward")
             for turn in ("left", "straight", "right")]
    state = ["cell_fraction_x", "cell_fraction_y", "heading_sin", "heading_cos", "heading_remainder",
             "ammo", "bounced_own", "since_shot", "alive"]
    motion = [f"motion_{t}_{axis}" for t in range(O.HISTORY) for axis in ("forward", "right", "turn")]
    rays = [f"ray_{r}" for r in range(O.RAYS)]
    contact = [f"next_{move}" for move in ("forward", "reverse", "left", "right")]
    place = ["cell_x", "cell_y", "dead_end", "open_sides"]
    dodge = [f"dodge_{move}_{v}" for move in moves for v in ("first_hit", "clearance", "own_hit", "stopped")]
    shots = [f"shot_{turn}_{v}" for turn in O.SHOT_TURNS
             for v in [*moves, "first_hit", "self_hit", "bounces", "release"]]
    impact = [f"impact_{turn}_{move}" for turn in O.SHOT_TURNS for move in moves]
    incoming = [f"incoming_{turn}" for turn in O.SHOT_TURNS]
    return dict(pub=state + motion + rays + contact + place + dodge + shots + impact + incoming
                + ["settlement_still", "settlement_moving", "heading_snap"],
                priv=["trigger_released", "hit_something", "wall_sliding", "throttle", "turn", "fire"],
                rel=["forward", "right", "distance", "heading_sin", "heading_cos", "bearing_sin", "bearing_cos",
                     "path_distance", "path_forward", "path_right", "fired", "line_of_sight",
                     "second_path_forward", "second_path_right", "other_forward_ema", "other_turn_ema", "other_fire_ema"],
                glob=["settlement", "frame", "bullets", "width", "height", "scale"],
                bullets=["forward", "right", "dir_forward", "dir_right", "own", "bounced", "life",
                         "own_pass_frame", "own_pass_gap", "other_pass_frame", "other_pass_gap",
                         "own_moves_hit", "other_moves_hit", "next_bounce",
                         "forward_8", "right_8", "forward_24", "right_24", "danger_pass_urgency",
                         "danger_pass_gap", "danger_pass_forward", "danger_pass_right",
                         "danger_pass_dir_forward", "danger_pass_dir_right"],
                bullet_mask=["in_flight"], cell=["cell"], maze_id=["maze_id"],
                maze=["valid", "north", "east", "south", "west", "dead_end"])


NAMES = _names()


def feature_names(version=O.VERSION):
    O.widths(version)
    names = {key: list(values) for key, values in NAMES.items()}
    if version == O.TOPO_VERSION:
        names["pub"].extend(O.TOPO_PUB)
        names["rel"].extend(O.TOPO_REL)
    return names


@lru_cache(maxsize=None)
def _indices(device):
    # Upload small constant vectors once, outside the rollout/observation loop.
    return tuple(torch.tensor(values, dtype=torch.long, device=device) for values in
                 (O.SHOT_TURNS, tuple(d + 1 for d in O.SHOT_DELAY), (7, 1, 3, 5),
                  (0, 1, 0, -1), (-1, 0, 1, 0)))


def axes(rot):
    angle = (rot - 90) * DEG
    return angle.cos(), angle.sin()


def ego(dx, dy, fx, fy):
    return dx * fx + dy * fy, -dx * fy + dy * fx


def first_frame(mask):
    """First true along the final dimension (index 0 represents frame 1)."""
    return torch.where(mask.any(-1), mask.byte().argmax(-1) + 1, mask.size(-1) + 1)


def urgency(t, horizon, dtype):
    return torch.where(t <= horizon, 12 / (12 + t.to(dtype)), 0)


def time_feature(t, dtype):
    return t.clamp_max(O.HORIZON).to(dtype) / O.HORIZON


@dataclass
class Ghosts:
    x: torch.Tensor                # [env, seat, move, t=0..H]
    y: torch.Tensor
    rot: torch.Tensor
    stopped: torch.Tensor          # first hit_something, H+1 for never
    contact: torch.Tensor          # frame 1, hit_something OR wall_sliding


def _moving_frames(sim, horizon=O.HORIZON):
    """Frames before scheduled teardown assuming no further deaths in the rollout."""
    settling = (sim.end_count - FRAMES_FROZEN - 1).clamp(0, horizon)
    return torch.where(sim.frozen, 0, torch.where(sim.alive.all(1), horizon, settling))


def ghost_rollouts(sim, scratch=None):
    """KF_GHOSTS can override the whole-frame backend for independent comparisons."""
    backend = os.environ.get("KF_GHOSTS")
    if backend is None:
        backend = os.environ.get("KF_FRAME")
        if backend == "kernel" and sim.device.type == "cpu":
            backend = "host"
    if backend == "tensor" or (backend is None and sim.device.type != "cuda"):
        return ghost_rollouts_tensor(sim)
    from tkern import cupy_available, ghost_rollouts_host, ghost_rollouts_kernel
    if backend == "host":
        return ghost_rollouts_host(sim)
    if backend == "kernel" or (backend is None and cupy_available()):
        return ghost_rollouts_kernel(sim, scratch)
    if backend is None:
        return ghost_rollouts_tensor(sim)
    raise ValueError(f"unknown KF_GHOSTS={backend!r}, expected tensor, kernel or host")


def ghost_rollouts_tensor(sim):
    """Reference rollout. Compact the blocked and separating rows on both devices."""
    shape = (sim.n, 2, O.MOVES)
    env = sim.env_ids[:, None, None].expand(shape).reshape(-1)
    moves = torch.arange(O.MOVES, device=sim.device).expand(shape).reshape(-1)
    active = (sim.alive & ~sim.frozen[:, None])[..., None].expand(shape).reshape(-1)
    limit = _moving_frames(sim)[:, None, None].expand(shape).reshape(-1)
    pose = [v[..., None].expand(shape).reshape(-1) for v in (sim.tx, sim.ty, sim.trot)]
    history = [[v] for v in pose]
    stopped = torch.full_like(moves, O.HORIZON + 1)
    for t in range(1, O.HORIZON + 1):
        *pose, hit, slide = sim.tank_step(env, *pose, moves, active & (t <= limit))
        stopped = torch.where(hit & (stopped > t), t, stopped)
        if t == 1:
            contact = (hit | slide).view(shape)
        for frames, v in zip(history, pose):
            frames.append(v)
    return Ghosts(*(torch.stack(v, -1).view(*shape, -1) for v in history), stopped.view(shape), contact)


def velocity_signs(vx, vy):
    return (vx < 0).byte() | ((vy < 0).byte() << 1)


class Forecast:
    """Slot-indexed wall trajectories. A live slot is identified by its public creation id.

    alive[t] means present after frame t. hittable[t] includes the final moving
    frame: the engine tests a hit before expiring a bullet. Inactive slots have
    both masks clear. Positions outside the lifetime are unused extrapolations.
    """
    def __init__(self, sim):
        self.t = torch.arange(O.FORECAST + 1, device=sim.device)
        shape = (*sim.bx.shape, O.FORECAST + 1)
        self.x, self.y = (sim.bx.new_zeros(shape) for _ in range(2))
        self.bounced, self.event = (sim.b_active.new_zeros(shape) for _ in range(2))
        # Cache physics ticks independently of teardown. A later death can
        # restart the public settlement clock and expose more of this trajectory.
        self.raw_x, self.raw_y = torch.zeros_like(self.x), torch.zeros_like(self.y)
        self.raw_bounced, self.raw_event = torch.zeros_like(self.bounced), torch.zeros_like(self.event)
        # Reflections only change velocity signs. One byte per tick recovers the
        # exact direction at a pass, including a bounce on its final substep.
        self.signs = torch.zeros(shape, dtype=torch.uint8, device=sim.device)
        self.vx, self.vy = torch.zeros_like(sim.bvx), torch.zeros_like(sim.bvy)
        self.ids = torch.full_like(sim.b_id, -1)
        self.alive, self.hittable = (torch.zeros_like(self.event) for _ in range(2))

    def _births(self, sim, e, s):
        if not e.numel():
            return
        x, y, vx, vy, bounced = (v[e, s] for v in (sim.bx, sim.by, sim.bvx, sim.bvy, sim.b_bounced))
        self.raw_x[e, s, 0], self.raw_y[e, s, 0], self.raw_bounced[e, s, 0] = x, y, bounced
        self.raw_event[e, s, 0] = False
        self.signs[e, s, 0] = velocity_signs(vx, vy)
        for t in range(1, O.FORECAST + 1):
            x, y, vx, vy, bounced, event = sim.bullet_step(e, x, y, vx, vy, bounced)
            self.signs[e, s, t] = velocity_signs(vx, vy)
            self.raw_x[e, s, t], self.raw_y[e, s, t] = x, y
            self.raw_bounced[e, s, t], self.raw_event[e, s, t] = bounced, event
        self.vx[e, s], self.vy[e, s] = vx, vy

    def _life(self, sim, env):
        life = sim.b_life[env, :, None]
        active = sim.b_active[env, :, None]
        elapsed = torch.minimum(self.t, _moving_frames(sim, O.FORECAST)[env, None, None]).expand(-1, O.SLOTS, -1)
        for field, raw in ((self.x, self.raw_x), (self.y, self.raw_y), (self.bounced, self.raw_bounced)):
            field[env] = raw[env].gather(-1, elapsed)
        moving = (self.t > 0) & (elapsed == self.t)
        self.event[env] = moving & self.raw_event[env]
        self.alive[env] = active & (elapsed < life)
        self.hittable[env] = active & moving & (elapsed <= life)
        self.ids[env] = torch.where(sim.b_active[env], sim.b_id[env], -1)

    def reset(self, sim, env):
        if K.frame_enabled(sim):
            K.frame_forecast(sim, self, env)
            return
        # Once per reset, compact slots that actually need a full 75-frame build.
        row, slot = sim.b_active[env].nonzero(as_tuple=True)
        self._births(sim, env[row], slot)
        self._life(sim, env)

    def advance(self, sim):
        if K.frame_enabled(sim):
            return K.frame_forecast(sim, self)
        new = sim.b_active & (self.ids != sim.b_id)
        tail = sim.bullet_step(sim.env_ids.repeat_interleave(O.SLOTS),
                               *(v.reshape(-1) for v in (self.raw_x[..., -1], self.raw_y[..., -1], self.vx,
                                                         self.vy, self.raw_bounced[..., -1])))
        x, y, vx, vy, bounced, event = (v.view_as(sim.bx) for v in tail)
        live = ~sim.frozen[:, None]
        for field, head in ((self.raw_x, x), (self.raw_y, y), (self.raw_bounced, bounced), (self.raw_event, event),
                            (self.signs, velocity_signs(vx, vy))):
            shifted = torch.cat((field[..., 1:], head[..., None]), -1)
            field.copy_(torch.where(live[..., None], shifted, field))
        self.vx = torch.where(live, vx, self.vx)
        self.vy = torch.where(live, vy, self.vy)
        # One device count per frame trades a full horizon for only newborn slots.
        self._births(sim, *new.nonzero(as_tuple=True))
        self._life(sim, sim.env_ids)
        return new


def dodge_table(sim, ghost, forecast):
    """Reduce [environment, seat, move, slot, frame] against wall-only forecasts."""
    if K.frame_enabled(sim):
        return K.frame_dodge(sim, ghost, forecast)
    x, y, rot = (v[..., None, 1:] for v in (ghost.x, ghost.y, ghost.rot))
    ticks = slice(1, O.HORIZON + 1)
    bx, by = (v[:, None, None, :, ticks] for v in (forecast.x, forecast.y))
    scale = sim.scale[:, None, None, None, None]
    seat = torch.arange(2, device=sim.device)[None, :, None]
    own = sim.b_owner[:, None] == seat
    danger = forecast.hittable[:, None, :, ticks] & (~own[..., None] | forecast.bounced[:, None, :, ticks])
    hits = danger[:, :, None] & point_in_shape(x, y, rot, bx, by, DISPLAY_SCALE * scale)
    times = first_frame(hits)
    first = times.amin(-1)
    # Engine resolves ties in creation order, which may differ from slot order after reuse.
    tied = (times == first[..., None]) & (times <= O.HORIZON)
    slot = torch.where(tied, sim.b_id[:, None, None], torch.iinfo(torch.long).max).argmin(-1)
    own_hit = own.gather(2, slot) & (first <= O.HORIZON)
    gap = torch.hypot(x - bx, y - by).masked_fill(~danger[:, :, None], torch.inf).amin((-1, -2))
    gap = (gap / (4 * sim.scale[:, None, None])).clamp_max(1)
    table = torch.stack((time_feature(first, sim.dtype), gap, own_hit,
                         time_feature(ghost.stopped, sim.dtype)), -1)
    return table, (times <= O.HORIZON).sum(2), first


def shot_table(sim, ghost):
    """Independent hypothetical shots, including target move-specific first hits for diagnostics."""
    turns, release, _, _, _ = _indices(sim.tx.device)
    if K.frame_enabled(sim):
        return K.frame_shot(sim, ghost, turns, release)
    move = 4 + turns.sign()
    sx, sy, sr = (v[:, :, move, release] for v in (ghost.x, ghost.y, ghost.rot))
    shape = sx.shape
    env = sim.env_ids[:, None, None].expand(shape).reshape(-1)
    x, y, vx, vy = sim.muzzle(env, sx.reshape(-1), sy.reshape(-1), sr.reshape(-1))
    bounced = torch.zeros_like(x, dtype=torch.bool)
    count = torch.zeros_like(x, dtype=torch.long)
    xs, ys, counts = [], [], []
    limit = _moving_frames(sim)[:, None, None]
    # Ignore updates through and including the release frame, then roll wall-only.
    for t in range(1, O.HORIZON + 1):
        if t > 1:
            nx, ny, nvx, nvy, nb, events = sim.bullet_step(env, x, y, vx, vy, bounced, count=True)
            moving = ((t > release) & (t <= limit)).expand(shape).reshape(-1)
            x, y, vx, vy, bounced = (torch.where(moving, a, b) for a, b in
                                     zip((nx, ny, nvx, nvy, nb), (x, y, vx, vy, bounced)))
            count = count + events * moving
        xs.append(x.view(shape))
        ys.append(y.view(shape))
        counts.append(count.view(shape))
    bx, by, counts = (torch.stack(frames, -1) for frames in (xs, ys, counts))
    disp = DISPLAY_SCALE * sim.scale[:, None, None, None]
    frame = torch.arange(1, O.HORIZON + 1, device=sim.device)
    eligible = (frame > release[:, None]) & (frame <= limit[..., None])
    target = (v.flip(1)[:, :, None, :, 1:] for v in (ghost.x, ghost.y, ghost.rot))
    hit = point_in_shape(*target, bx[..., None, :], by[..., None, :], disp[..., None])
    times = first_frame(hit & eligible[..., None, :])
    first = times.amin(-1)
    self_time = first_frame((counts > 0) & point_in_shape(sx[..., None], sy[..., None], sr[..., None], bx, by, disp))
    # Bounces in the hit frame precede the tank hit test. With no hit, count
    # through the horizon; either the target or the stationary shooter can be first.
    stop = torch.minimum(first, self_time).clamp_max(O.HORIZON) - 1
    before_hit = counts.gather(-1, stop[..., None]).squeeze(-1)
    seat = torch.arange(2, device=sim.device)[None, :, None]
    own = sim.b_active[:, None] & (sim.b_owner[:, None] == seat)
    # Firing precedes expiry on release. Only earlier frames can free an ammo slot.
    ammo = (own[..., None] & (sim.b_life[:, None, :, None] > release - 1)).sum(2) < MAX_BULLETS
    return torch.cat(((times <= O.HORIZON).to(sim.dtype), time_feature(first, sim.dtype)[..., None],
                      time_feature(self_time, sim.dtype)[..., None], (before_hit.to(sim.dtype) / 4).clamp_max(1)[..., None],
                      ammo[..., None]), -1), times


def incoming_hit(sim, f, pose):
    """First existing dangerous bullet hitting each [env, seat, plan, frame] pose."""
    x, y, rot = (v.unsqueeze(-2) for v in pose)
    stop = x.size(-1) + 1
    seat = torch.arange(2, device=sim.device)[None, :, None, None]
    dangerous = f.hittable[:, None, :, 1:stop] & (
        (sim.b_owner[:, None, :, None] != seat) | f.bounced[:, None, :, 1:stop])
    hit = point_in_shape(x, y, rot, f.x[:, None, None, :, 1:stop], f.y[:, None, None, :, 1:stop],
                         DISPLAY_SCALE * sim.scale[:, None, None, None, None])
    return urgency(first_frame((hit & dangerous[:, :, None]).any(-2)), stop - 1, sim.dtype) * sim.alive[..., None]


def survival_features(sim, ghost, f, motion):
    turns, release, *_ = _indices(sim.tx.device)
    frames = torch.arange(1, O.HORIZON + 1, device=sim.device)
    at = torch.minimum(frames, release[:, None])
    paths = (ghost.x, ghost.y, ghost.rot)
    incoming = incoming_hit(sim, f, [v[:, :, 4 + turns.sign()[:, None], at] for v in paths])

    # Nearest nominal button speed/turn to the latest public motion. Midpoint
    # ties select neutral. A blocked button cannot be inferred from poses.
    forward, _, turn = motion[:, :, 0].unbind(-1)
    move = 4 + 3 * ((forward > .5).long() - (forward < -.3125).long())
    move += (turn > .5).long() - (turn < -.5).long()
    env = sim.env_ids[:, None]
    seat = torch.arange(2, device=sim.device)
    held = [v[env, seat, move, 1:] for v in paths]
    pose = [v[..., -1].reshape(-1) for v in held]
    flat_env, flat_move = env.expand_as(move).reshape(-1), move.reshape(-1)
    tail = [[], [], []]
    limit = _moving_frames(sim, O.FORECAST)[:, None]
    for t in range(O.HORIZON + 1, O.FORECAST + 1):
        *pose, _, _ = sim.tank_step(flat_env, *pose, flat_move, (sim.alive & (limit >= t)).reshape(-1))
        for values, v in zip(tail, pose):
            values.append(v.view_as(move))
    plans = []
    for start, prefix, values in zip((sim.tx, sim.ty, sim.trot), held, tail):
        moving = torch.cat((prefix, torch.stack(values, -1)), -1)
        plans.append(torch.stack((start[..., None].expand_as(moving), moving), 2))
    return incoming, incoming_hit(sim, f, plans)


def ray_distance(sim, dx, dy):
    """Exact ray/AABB slab intersections in pixels. No geometric approximation
    (zero geometric error in real arithmetic). Includes floored lines, square
    caps, axis-parallel rays, and zero distance for origins inside a stroke.
    Directions have shape [env, seat, ray] and are unit length.
    """
    if K.frame_enabled(sim):
        return K.frame_rays(sim, dx, dy)
    def slab(origin, direction, low, high):
        parallel = direction == 0
        denom = torch.where(parallel, 1, direction)
        a, b = (low - origin) / denom, (high - origin) / denom
        inside = (low <= origin) & (origin <= high)
        entry = torch.where(parallel, torch.where(inside, -torch.inf, torch.inf), torch.minimum(a, b))
        exit_ = torch.where(parallel, torch.where(inside, torch.inf, -torch.inf), torch.maximum(a, b))
        return entry, exit_

    x, y = sim.tx[..., None, None], sim.ty[..., None, None]
    dx, dy = dx[..., None], dy[..., None]
    half = sim.half_t[:, None, None, None]
    def strokes(lower_x, upper_x, lower_y, upper_y, exists):
        bounds = [v.expand_as(exists).reshape(sim.n, 1, 1, -1)
                  for v in (lower_x, upper_x, lower_y, upper_y)]
        x0, x1 = slab(x, dx, bounds[0] - half, bounds[1] + half)
        y0, y1 = slab(y, dy, bounds[2] - half, bounds[3] + half)
        enter = torch.maximum(x0, y0).clamp_min(0)
        valid = (enter <= torch.minimum(x1, y1)) & exists.reshape(sim.n, 1, 1, -1)
        return enter.masked_fill(~valid, torch.inf).amin(-1)

    horizontal = strokes(sim.gx[:, None, :-1], sim.gx[:, None, 1:], sim.gy[:, :, None],
                         sim.gy[:, :, None], sim.hw)
    vertical = strokes(sim.gx[:, :, None], sim.gx[:, :, None], sim.gy[:, None, :-1],
                       sim.gy[:, None, 1:], sim.vw)
    return torch.minimum(horizontal, vertical)


def bullet_features(sim, f, move_hits, fx, fy):
    scale = sim.scale[:, None, None]
    def position(x, y):
        return ego((x[:, None] - sim.tx[..., None]) / (8 * scale),
                   (y[:, None] - sim.ty[..., None]) / (8 * scale), fx[..., None], fy[..., None])
    p = position(sim.bx, sim.by)
    speed = torch.hypot(sim.bvx, sim.bvy).clamp_min(torch.finfo(sim.dtype).tiny)
    direction = ego((sim.bvx / speed)[:, None], (sim.bvy / speed)[:, None], fx[..., None], fy[..., None])
    seat = torch.arange(2, device=sim.device)[None, :, None]
    own = sim.b_owner[:, None] == seat
    def seats(v):
        return v[:, None].expand_as(own)
    # Closest pass is geometry against the current (stationary) centres.
    # Include the observed point and the last point tested before expiry.
    dx = f.x[:, None] - sim.tx[..., None, None]
    dy = f.y[:, None] - sim.ty[..., None, None]
    distances = torch.hypot(dx, dy)
    gaps = distances.masked_fill(~(f.alive | f.hittable)[:, None], torch.inf)
    gap, t = gaps[..., :O.HORIZON+1].min(-1)
    t = time_feature(t, sim.dtype)
    gap = (gap / (4 * scale)).clamp_max(1)

    danger = f.hittable[:, None] & (~own[..., None] | f.bounced[:, None])
    closest, index = distances[..., 1:].masked_fill(~danger[..., 1:], torch.inf).min(-1)
    valid = closest.isfinite()
    at = (index + 1).unsqueeze(-1)
    offset = ego(dx.gather(-1, at).squeeze(-1) / (8 * scale), dy.gather(-1, at).squeeze(-1) / (8 * scale),
                 fx[..., None], fy[..., None])
    signs = f.signs[:, None].expand_as(danger).gather(-1, at).squeeze(-1)
    vx, vy = (v.abs()[:, None] / speed[:, None] for v in (sim.bvx, sim.bvy))
    approach = ego(torch.where((signs & 1) != 0, -vx, vx), torch.where((signs & 2) != 0, -vy, vy),
                   fx[..., None], fy[..., None])
    corrected = [torch.where(valid, urgency(index + 1, O.FORECAST, sim.dtype), 0),
                 (closest / (4 * scale)).clamp_max(1), *(torch.where(valid, v, 0) for v in (*offset, *approach))]
    fraction = move_hits.to(sim.dtype) / O.MOVES
    bounce = first_frame(f.event[..., 1:O.HORIZON+1] & f.hittable[..., 1:O.HORIZON+1])
    future = []
    for offset in (8, 24):
        # A bullet expiring sooner has no later position. Use its final tested point.
        at = sim.b_life.clamp(0, offset)[..., None]
        future.extend(position(*(v.gather(-1, at).squeeze(-1) for v in (f.x, f.y))))
    features = torch.stack((*p, *direction, own, seats(sim.b_bounced),
                            seats(sim.b_life.to(sim.dtype) / BULLET_LIFETIME),
                            t, gap, t.flip(1), gap.flip(1), fraction, fraction.flip(1),
                            seats(time_feature(bounce, sim.dtype)), *future, *corrected), -1)
    mask = seats(sim.b_active)
    return features.masked_fill(~mask[..., None], 0), mask


_observe_scratch = WeakKeyDictionary()


class FeatureState:
    """Observation history for one TensorSim. Reset selected rows after sim.reset."""
    def __init__(self, sim, *, contract_version=None):
        self.sim = sim
        if contract_version is None:
            contract_version = int(os.environ.get("KF_OBS_VERSION", O.VERSION))
        O.widths(contract_version)
        self.contract_version = contract_version
        if contract_version == O.TOPO_VERSION:
            from ttopo import tables
            tables(sim)
        _, _, self.single_moves, self.step_x, self.step_y = _indices(sim.tx.device)
        self.forecast = Forecast(sim)
        self.previous = sim.tx.new_zeros(sim.n, 2, 3)
        self.motion = sim.tx.new_zeros(sim.n, 2, O.HISTORY, 3)
        self.ema = torch.zeros_like(self.previous)
        self.age = torch.full_like(sim.fired, O.HORIZON)
        self.fired = torch.zeros_like(sim.alive)
        self.action = torch.full_like(sim.fired, 8)
        self.reset(sim.env_ids)

    def copy_envs(self, src_ids, dst_ids, *, source=None):
        """Fork observation history and cached bullet trajectories at the same frame as the sim."""
        source = self if source is None else source
        for name in ("previous", "motion", "ema", "age", "fired", "action"):
            getattr(self, name)[dst_ids] = getattr(source, name)[src_ids]
        for name, field in vars(source.forecast).items():
            if name != "t":  # shared time axis
                getattr(self.forecast, name)[dst_ids] = field[src_ids]

    def reset(self, env_ids):
        sim = self.sim
        self.previous[env_ids] = torch.stack((sim.tx[env_ids], sim.ty[env_ids], sim.trot[env_ids]), -1)
        self.motion[env_ids] = 0
        self.ema[env_ids] = 0
        self.age[env_ids] = O.HORIZON
        self.fired[env_ids] = False
        self.action[env_ids] = 8
        self.forecast.reset(sim, env_ids)

    def after_step(self, sim, actions):
        if K.frame_enabled(sim):
            if actions.shape != (sim.n, 2):
                raise ValueError("actions must have shape [n,2]")
            K.frame_history(sim, self, actions, self.forecast.advance(sim))
            return
        x, y, rot = self.previous.unbind(-1)
        fx, fy = axes(rot)
        unit = 4 * sim.scale[:, None] / 50
        forward, right = ego((sim.tx - x) / unit, (sim.ty - y) / unit, fx, fy)
        delta = torch.stack((forward, right, norm_rot(sim.trot - rot) / TURN_SPEED), -1)
        self.motion = torch.cat((delta.unsqueeze(2), self.motion[:, :, :-1]), 2)
        self.previous = torch.stack((sim.tx, sim.ty, sim.trot), -1)
        new = self.forecast.advance(sim)
        self.fired = torch.stack([(new & (sim.b_owner == seat)).any(1) for seat in (0, 1)], 1)
        self.age = torch.where(self.fired, 0, (self.age + 1).clamp_max(O.HORIZON))
        sample = torch.stack((forward, delta[..., 2].abs(), 25 * self.fired), -1)
        self.ema += -math.expm1(-1 / 16) * (sample - self.ema)
        self.action.copy_(actions)

    def scratch(self, sim):
        # Workspaces never escape observe or enter a checkpoint. Independent
        # streams (including the capture stream) must not overwrite one another.
        streams = _observe_scratch.setdefault(self, {})
        stream = torch.cuda.current_stream(sim.device).cuda_stream if sim.tx.is_cuda else None
        if stream not in streams:
            base = (sim.n, 2)
            streams[stream] = dict(dodge=sim.tx.new_empty((*base, O.MOVES, O.DODGE_COLS)),
                                   bits=sim.fired.new_empty((*base, O.MOVES)),
                                   shots=sim.tx.new_empty((*base, O.SHOTS, O.SHOT_COLS)),
                                   impact=sim.fired.new_empty((*base, O.SHOTS, O.MOVES)),
                                   rays=sim.tx.new_empty((*base, O.RAYS+1)),
                                   survival=sim.tx.new_empty((*base, O.SHOTS+2)))
        return streams[stream]

    def observe(self, sim, *, ghosts=None):
        native = K.frame_enabled(sim)
        scratch = self.scratch(sim) if native and os.environ.get("KF_TRIM_LAUNCHES") == "1" else None
        ghost = ghost_rollouts(sim, scratch) if ghosts is None else ghosts
        if native:
            dodge, hit_bits, _ = K.frame_dodge_rows(sim, ghost, self.forecast, scratch)
            turns, releases, *_ = _indices(sim.tx.device)
            shots, impact = K.frame_shot(sim, ghost, turns, releases, scratch)
            bullets, mask = K.frame_bullets(sim, self.forecast, hit_bits)
            rays = K.frame_rays(sim, scratch=scratch)
            return K.frame_assemble(sim, self, ghost, dodge, shots, impact, bullets, mask, rays, scratch)
        dodge, move_hits, _ = dodge_table(sim, ghost, self.forecast)
        shots, impact = shot_table(sim, ghost)
        fx, fy = axes(sim.trot)
        bullets, mask = bullet_features(sim, self.forecast, move_hits, fx, fy)
        scale = sim.scale[:, None]
        x, y = sim.tx / scale, sim.ty / scale
        cx = torch.minimum(x.floor().long().clamp_min(0), sim.mw[:, None] - 1)
        cy = torch.minimum(y.floor().long().clamp_min(0), sim.mh[:, None] - 1)
        cell = cx * O.MAX_H + cy
        maze_id = sim.maze_id[:, None]
        indexed = os.environ.get("KF_MAZE_BANK_INDEX") == "1"
        planes = sim.bank.observation_planes(sim.dtype) if indexed else sim.maze_planes
        depth = sim.bank.dead_end[maze_id, cell].nan_to_num().to(sim.dtype) / 5
        sides = sim.bank.open_sides[maze_id, cell].to(sim.dtype) / 4
        seat = torch.arange(2, device=sim.device)[None, :, None]
        own = sim.b_active[:, None] & (sim.b_owner[:, None] == seat)
        state = torch.stack((x - x.floor(), y - y.floor(), (sim.trot * DEG).sin(), (sim.trot * DEG).cos(),
                             sim.trot.remainder(TURN_SPEED) / TURN_SPEED,
                             1 - own.sum(-1).to(sim.dtype) / MAX_BULLETS,
                             (own & sim.b_bounced[:, None]).sum(-1).to(sim.dtype) / MAX_BULLETS,
                             self.age.to(sim.dtype) / O.HORIZON, sim.alive), -1)
        offsets = torch.arange(O.RAYS, device=sim.device, dtype=sim.dtype) * (360 / O.RAYS)
        rdx, rdy = axes(sim.trot[..., None] + offsets)
        dx, dy = sim.tx.flip(1) - sim.tx, sim.ty.flip(1) - sim.ty
        distance = torch.hypot(dx, dy)
        divisor = torch.where(distance > 0, distance, 1)
        ux, uy = dx / divisor, dy / divisor
        rays = ray_distance(sim, torch.cat((rdx, ux[..., None]), -1), torch.cat((rdy, uy[..., None]), -1))
        rays, sight = (rays[..., :-1] / (8 * scale[..., None])).clamp_max(1), rays[..., -1] > distance
        place = torch.stack((cx.to(sim.dtype) / O.MAX_W, cy.to(sim.dtype) / O.MAX_H, depth, sides), -1)
        incoming, settlement_hits = survival_features(sim, ghost, self.forecast, self.motion)
        snap = self.motion[:, :, 0, 2:3].abs() > 1.5
        pub = torch.cat((state, self.motion.clamp(-2, 2).flatten(2), rays, ghost.contact.index_select(2, self.single_moves),
                         place, dodge.flatten(2), shots.flatten(2), urgency(impact, O.HORIZON, sim.dtype).flatten(2),
                         incoming, settlement_hits, snap), -1)
        priv = torch.stack((sim.trigger_released, sim.hit_something, sim.wall_sliding,
                            self.action // 6 - 1, self.action % 6 // 2 - 1, self.action % 2), -1).to(sim.dtype)
        forward, right = ego(dx / (8 * scale), dy / (8 * scale), fx, fy)
        heading_cos, heading_sin = ego(fx.flip(1), fy.flip(1), fx, fy)
        bearing_cos, bearing_sin = ego(-ux, -uy, fx.flip(1), fy.flip(1))
        target = cell.flip(1)
        length = sim.bank.path[maze_id, cell, target]
        # First shortest open edge in N,E,S,W order; a shared cell has no step.
        step_x, step_y = self.step_x, self.step_y

        def path_step(cx, cy, length):
            nb, in_maze = cell_neighbors(cx, cy, sim.mw[:, None], sim.mh[:, None], step_x, step_y)
            left = sim.bank.path[maze_id[..., None], nb, target[..., None]].long()
            plane_rows = sim.maze_id if indexed else sim.env_ids
            walls = planes[plane_rows[:, None, None], torch.arange(1, 5, device=sim.device),
                           cy[..., None], cx[..., None]]
            shortest = in_maze & (walls == 0) & (length[..., None] < 255) & (left + 1 == length[..., None])
            first = shortest.byte().argmax(-1)
            return step_x[first] * shortest.any(-1), step_y[first] * shortest.any(-1)

        sx, sy = path_step(cx, cy, length)
        pf, pr = ego(sx, sy, fx, fy)
        second = path_step(cx + sx, cy + sy, sim.bank.path[maze_id, (cx + sx) * O.MAX_H + cy + sy, target])
        sf, sr = ego(*second, fx, fy)
        path = torch.where(length == 255, 1, length.to(sim.dtype) / 40)
        rel = torch.stack((forward, right, distance / (12 * scale), heading_sin, heading_cos,
                           bearing_sin, bearing_cos, path, pf, pr, self.fired.flip(1), sight, sf, sr,
                           *self.ema.flip(1).unbind(-1)), -1)
        if getattr(self, "contract_version", O.VERSION) == O.TOPO_VERSION:
            from ttopo import append
            pub, rel = append(sim, cell, pub, rel)
        settlement = (sim.end_count - FRAMES_FROZEN).clamp_min(0).to(sim.dtype) / (FRAMES_BEFORE_END - FRAMES_FROZEN)
        glob = torch.stack((settlement, sim.frame.to(sim.dtype) / 1000,
                            sim.b_active.sum(-1).to(sim.dtype) / O.SLOTS,
                            sim.mw.to(sim.dtype) / O.MAX_W, sim.mh.to(sim.dtype) / O.MAX_H, sim.scale / 100), -1)
        if indexed:
            from tnet import BankObservation
            return BankObservation(pub, priv, rel, glob, bullets, mask, cell, planes, sim.maze_id.clone())
        return O.Obs(pub, priv, rel, glob, bullets, mask, cell, planes, sim.maze_id.clone())


def leaf_input(obs, maze_cells, *, version=O.VERSION):
    """Public leaf contract from an assembled v2 observation, in native seat order.

    pub[0:45] = state, four motion triples, 16 rays, four one-step wall contacts,
    cell placement. rel[0:12] = relative pose, path, fired and visibility.
    bullets[0:11] = relative pose/direction, ownership, bounce, life and two
    stationary closest passes from the cached trajectory. No held-move tables.
    Also retain the slot mask, six globals, and each tank's cached root cell.
    """
    return dict(pub=O.network_columns(obs.pub, "pub", version, True),
                rel=O.network_columns(obs.rel, "rel", version, True),
                bullets=obs.bullets[..., :O.LEAF_BUL], bullet_mask=obs.bullet_mask,
                glob=obs.glob, maze_cells=maze_cells)


LEAF_MOVES = (4, 7, 1, 6, 8, 0, 2)
def _leaf_columns():
    pub, rel, bul = (NAMES[k] for k in ("pub", "rel", "bullets"))
    compact = pub[:45] + [pub[196], pub[198], "still_own_hit", "ammo_ready_urg", "since_shot_urg",
                          "max_danger_urg", "min_danger_gap_prox", "n_threats_32f"]
    dodge = [f"move_{m}_hit_urg_20f" for m in LEAF_MOVES] + ["safe_moves_frac", "best_escape_urg", "cur_move_urg_20f"]
    shots = [f"shot_{turn}_{field}" for turn in ("0","left10","right10")
             for field in ("target_hit_urg","min_miss_gap_prox","self_hit_urg","bounces_before_hit")]
    tokens = bul[:7] + ["next_bounce_urg"] + bul[14:24] + ["other_danger_urg","other_danger_gap"]
    counts = ["own_moves_hit_20f","other_moves_hit_20f"]
    return {"v1": (pub[:45],rel[:12],bul[:11]), "full": (pub,rel,bul), "r123": (compact,rel,tokens),
            "r1234": (compact+dodge,rel,tokens+counts), "r12345": (compact+dodge+shots,rel,tokens+counts),
            "r1234s0": (compact+dodge+shots[:4],rel,tokens+counts)}


LEAF_GROUPS = {
    "moving": ("pub", ("shot_0_cur_move_urg_28f",)),
    "dodge": ("pub", ("best_safe_clearance_20f", "still_clearance_20f", "unblocked_moves_frac_20f",
                      "fwd_stop_urg_20f", "rev_stop_urg_20f")),
    "rotation": ("pub", ("move_3_hit_urg_20f", "move_5_hit_urg_20f")),
    "crossfire": ("pub", ("second_danger_urg", "top2_threat_cos", "own_bounced_danger_urg")),
    "intercept": ("bullets", ("likely_other_intercept",)),
    "kinematics": ("rel", ("my_aim_cos", "my_aim_sin", "closing_speed", "lateral_speed", "signed_turn_run")),
    "cover": ("pub", ("muzzle_cover_clearance",)),
    "topop": ("pub", O.TOPO_PUB),
    "topor": ("rel", O.TOPO_REL),
    "mouth": ("pub", ("mouth_covered_by_opp_los",)),
    "fire": ("pub", ("can_fire_next",)),
    "time": ("glob", ("stall_urg", "late_ramp")),
}


def leaf_flags(inputs):
    if inputs == "v3":
        return "r1234s0", tuple(LEAF_GROUPS)
    base, *flags = inputs.split("+")
    if flags and (base not in ("r1234", "r1234s0") or len(flags) != len(set(flags))
                  or set(flags) - LEAF_GROUPS.keys()):
        raise ValueError(f"Invalid leaf flags in {inputs}")
    return base, tuple(k for k in LEAF_GROUPS if k in flags)


class LeafColumns(dict):
    def globals(self, inputs):
        _, flags = leaf_flags(inputs)
        return tuple(NAMES["glob"]) + (LEAF_GROUPS["time"][1] if "time" in flags else ())

    def __missing__(self, inputs):
        base, flags = leaf_flags(inputs)
        if not flags:
            raise KeyError(inputs)
        return tuple(list(names) + [col for k in flags if LEAF_GROUPS[k][0] == field
                                    for col in LEAF_GROUPS[k][1]]
                     for names, field in zip(self[base], ("pub", "rel", "bullets")))


class LeafSizes(dict):
    def __missing__(self, inputs):
        return tuple(map(len, LEAF_COLUMNS[inputs]))


LEAF_COLUMNS = LeafColumns(_leaf_columns())
LEAF_COLUMNS["v3"] = LEAF_COLUMNS["r1234s0+" + "+".join(LEAF_GROUPS)]
LEAF_SIZES = LeafSizes({k: tuple(map(len, groups)) for k, groups in LEAF_COLUMNS.items()})
LEAF_PUBLIC = ("pub", "rel", "bullets", "bullet_mask", "glob", "maze_cells")

# This order is also the checkpoint/export ABI. Append new entries only.
_V2_SKIP = ("ammo", "bounced_own", "since_shot", "dead_end", "open_sides",
            "settlement_still", "heading_snap", "still_own_hit", "ammo_ready_urg", "since_shot_urg",
            "max_danger_urg", "min_danger_gap_prox", "n_threats_32f",
            *(f"move_{m}_hit_urg_20f" for m in LEAF_MOVES),
            "safe_moves_frac", "best_escape_urg", "cur_move_urg_20f",
            *(f"shot_{turn}_{field}" for turn in ("0", "left10", "right10")
              for field in ("target_hit_urg", "min_miss_gap_prox", "self_hit_urg", "bounces_before_hit")))
_V3_SKIP = (*LEAF_GROUPS["moving"][1], *LEAF_GROUPS["dodge"][1], *LEAF_GROUPS["rotation"][1],
            *LEAF_GROUPS["crossfire"][1], "muzzle_cover_clearance", *O.TOPO_PUB,
            "mouth_covered_by_opp_los", "can_fire_next", "pocket_r1", "best_margin", "winning_exits")


def tactical_indices(inputs):
    public, relative, _ = LEAF_COLUMNS[inputs]
    names = list(public) + list(relative)
    _, flags = leaf_flags(inputs)
    return tuple(names.index(k) if k in names else -1 for k in (_V2_SKIP + (_V3_SKIP if flags else ())))


def leaf_storage(inputs):
    inputs, flags = leaf_flags(inputs)
    if inputs not in LEAF_SIZES:
        raise ValueError(f"Unknown input set {inputs}")
    fields = list(LEAF_PUBLIC)
    if inputs.startswith("r123"):
        fields += ["bounce_tail", "still_own_hit"]
        if inputs != "r123":
            fields += ["moves_hit"]
        if inputs in ("r12345", "r1234s0"):
            fields += ["shot_extra"]
    return fields + ["leaf_" + flag for flag in flags]


def truncated_urgency(value, limit, *, normalized_time=False):
    # Decode integer ticks first; a boundary urgency rounded to fp16 may be
    # just below the unrounded threshold.
    value = value.float()
    tick = ((value * O.HORIZON) if normalized_time else
            (12 / value.clamp_min(.01) - 12)).round()
    return torch.where((value > 0) & (tick <= limit), 12 / (12 + tick), 0)


def select_leaf(cols, inputs):
    """Project on the destination device. Keep features compact between batches."""
    base, flags = leaf_flags(inputs)
    if flags:
        result = select_leaf(cols, base)
        for field in ("pub", "rel", "bullets", "glob"):
            parts = [cols["leaf_" + k] for k in flags if LEAF_GROUPS[k][0] == field]
            if parts:
                result[field] = torch.cat((result[field], *parts), -1)
        return result
    p, r, b = (cols[k] for k in ("pub", "rel", "bullets"))
    mask = cols["bullet_mask"]
    npub, nrel, nbul = LEAF_SIZES[inputs]
    result = {k: cols[k] for k in LEAF_PUBLIC}
    result["rel"] = r[..., :nrel].contiguous()
    if inputs in ("v1", "full"):
        result.update(pub=p[..., :npub].contiguous(), bullets=b[..., :nbul].contiguous())
        return result
    old_tick = (48 * b[..., 13].float()).round()
    tick = torch.where(old_tick < 48, old_tick, cols["bounce_tail"][:, None])
    bounce = torch.where((tick > 0) & mask, 12 / (12 + tick), 0)
    bul = [b[..., :7], bounce[..., None], b[..., 14:24], b.flip((1,))[..., 18:20]]
    valid = mask & (b[..., 18] > 0)
    life = (b[..., 6].float() * BULLET_LIFETIME).round()
    own_life = life.masked_fill(~(mask & (b[..., 4] > 0)), torch.inf).amin(-1)
    age = (p[..., 7].float() * O.HORIZON).round()
    # At distances beyond the clipped gap, use the unclipped pass displacement.
    gap = torch.where(b[..., 19] < 1, 4 * b[..., 19].float(),
                      8 * torch.linalg.vector_norm(b[..., 20:22].float(), dim=-1))
    near = gap.masked_fill(~valid, torch.inf).amin(-1)
    pass_tick = (12 / b[..., 18].float().clamp_min(.01) - 12).round()
    summary = torch.stack((cols["still_own_hit"], torch.where(p[..., 5] > 0, 1., 12 / (12 + own_life)),
                           12 / (12 + age), b[..., 18].masked_fill(~valid, 0).amax(-1),
                           1 / (1 + 2 * near), (valid & (pass_tick <= 32)).sum(-1) / 5), -1)
    pub = [p[..., :45], p[..., 196:197], p[..., 198:199], summary]
    if inputs != "r123":
        times = p[..., 45:81].unflatten(-1, (9, 4))[..., list(LEAF_MOVES), 0]
        dodge = truncated_urgency(times, 20, normalized_time=True)
        pub.extend((dodge, (dodge == 0).float().mean(-1, keepdim=True), dodge.amin(-1, keepdim=True),
                    truncated_urgency(p[..., 197:198], 20)))
        count = cols["moves_hit"]
        bul.append(torch.stack((count, count.flip((1,))), -1))
    if inputs in ("r12345", "r1234s0"):
        n = 3 if inputs == "r12345" else 1
        target = p[..., 146:191].unflatten(-1, (5, 9))[..., :n, 4]
        self_time = p[..., 81:146].unflatten(-1, (5, 13))[..., :n, 10]
        gap, bounces = cols["shot_extra"][..., :n, :].unbind(-1)
        pub.append(torch.stack((truncated_urgency(target, 28), gap,
                                truncated_urgency(self_time, 28, normalized_time=True), bounces), -1).flatten(-2))
    result.update(pub=torch.cat(pub, -1).to(p.dtype),
                  bullets=torch.cat(bul, -1).to(b.dtype).masked_fill(~mask[..., None], 0))
    return result


def leaf_v3_measurements(sim, feat, ghost, obs, rows, cap):
    """Optional collector-only columns. Every seat axis is in physical slot order."""
    from ttopo import best_passage_mouth
    from tsim import BH, BW, SHAPE_BARREL_HALF_WIDTH, SHAPE_BARREL_TIP_Y

    p, r, b = obs.pub[rows], obs.rel[rows], obs.bullets[rows]
    out = {}
    def put(key, *values):
        out["leaf_" + key] = torch.stack(values, -1).half()

    forward, _, turn = feat.motion[rows, :, 0].unbind(-1)
    move = 4 + 3 * ((forward > .5).long() - (forward < -.3125).long())
    move += (turn > .5).long() - (turn < -.5).long()
    impact = p[..., 146:155].gather(-1, move.flip((1,)).unsqueeze(-1)).squeeze(-1)
    put("moving", truncated_urgency(impact, 28))

    ticks = slice(1, 21)
    x, y = (v[rows][:, :, LEAF_MOVES, None, ticks] for v in (ghost.x, ghost.y))
    f = feat.forecast
    enemy = sim.b_owner[rows, None] != torch.arange(2, device=sim.device)[None, :, None]
    danger = f.hittable[rows, None, :, ticks] & (enemy[..., None] | f.bounced[rows, None, :, ticks])
    dist = torch.hypot(x - f.x[rows, None, None, :, ticks], y - f.y[rows, None, None, :, ticks])
    clearance = dist.masked_fill(~danger[:, :, None], torch.inf).amin((-2, -1))
    clearance = (clearance / (4 * sim.scale[rows, None, None])).clamp_max(1)
    table = p[..., 45:81].unflatten(-1, (9, 4))
    hit = truncated_urgency(table[..., list(LEAF_MOVES), 0], 20, normalized_time=True)
    stop = ghost.stopped[rows][:, :, LEAF_MOVES]
    put("dodge", clearance.masked_fill(hit > 0, 0).amax(-1), clearance[..., 0],
        (stop > 20).float().mean(-1), urgency(stop[..., 1], 20, p.dtype), urgency(stop[..., 2], 20, p.dtype))
    put("rotation", *truncated_urgency(table[..., [3, 5], 0], 20, normalized_time=True).unbind(-1))

    u = b[..., 18].masked_fill(~obs.bullet_mask[rows], 0)
    order = u.argsort(dim=-1, descending=True, stable=True)[..., :2]
    second = u.gather(-1, order)[..., 1]
    dirs = b[..., 22:24].gather(-2, order[..., None].expand(-1, -1, -1, 2))
    put("crossfire", second, (dirs.prod(-2).sum(-1)) * (second > 0),
        u.masked_fill(enemy | ~b[..., 5].bool(), 0).amax(-1))
    put("intercept", (u.flip((1,)) > u) & (b.flip((1,))[..., 19] < .35) & obs.bullet_mask[rows])

    dx, dy = sim.tx.flip((1,)) - sim.tx, sim.ty.flip((1,)) - sim.ty
    length = torch.hypot(dx, dy).clamp_min(1e-12)
    ux, uy = dx[rows] / length[rows], dy[rows] / length[rows]
    fx, fy = axes(sim.trot)
    # Motion is expressed in the previous frame's barrel basis.
    px, py = axes(sim.trot[rows] - TURN_SPEED * turn)
    side = feat.motion[rows, :, 0, 1]
    vx, vy = forward * px - side * py, forward * py + side * px
    vx, vy = vx.flip((1,)) - vx, vy.flip((1,)) - vy
    signs = feat.motion[rows, ..., 2].sign()
    run = (signs == signs[..., :1]).int().cumprod(-1).sum(-1) * signs[..., 0] / O.HISTORY
    put("kinematics", *ego(ux, uy, fx[rows], fy[rows]), -(vx * ux + vy * uy), -vx * uy + vy * ux, run)

    scale = sim.scale[:, None]
    mx, my = sim.tx + fx * scale * (4.5/16), sim.ty + fy * scale * (4.5/16)
    wall = torch.empty_like(sim.tx)
    K._launch("rays", sim, wall.numel(), 1, tx=mx, ty=my, dx=fx, dy=fy, distance=wall)
    # Euclidean distance from the muzzle to the peer's two sprite rectangles, in cells.
    af, ar = ego((mx - sim.tx.flip((1,))) / scale, (my - sim.ty.flip((1,))) / scale,
                 fx.flip((1,)), fy.flip((1,)))
    body = torch.hypot((af.abs() - BH/2*DISPLAY_SCALE).clamp_min(0),
                       (ar.abs() - BW/2*DISPLAY_SCALE).clamp_min(0))
    barrel = torch.hypot(torch.maximum(-af, af + SHAPE_BARREL_TIP_Y*DISPLAY_SCALE).clamp_min(0),
                         (ar.abs() - SHAPE_BARREL_HALF_WIDTH*DISPLAY_SCALE).clamp_min(0))
    put("cover", ((wall/scale - torch.minimum(body, barrel))/8).clamp(-1, 1)[rows])
    out["leaf_topop"], out["leaf_topor"] = p[..., O.PUB:].half(), r[..., O.REL:].half()
    mouth, passage = best_passage_mouth(sim, obs.cell)
    # Cast from each peer towards the subject's selected mouth centre.
    mouth = mouth.flip((1,))
    dx = (mouth // O.MAX_H + .5) * scale - sim.tx
    dy = (mouth % O.MAX_H + .5) * scale - sim.ty
    length = torch.hypot(dx, dy)
    divisor = length.clamp_min(1e-12)
    wall = ray_distance(sim, (dx/divisor)[..., None], (dy/divisor)[..., None]).squeeze(-1)
    put("mouth", ((wall > length).flip((1,)) & passage)[rows])
    put("fire", (sim.trigger_released & (sim.fired < MAX_BULLETS))[rows])
    frame = sim.frame[rows].float()
    put("time", 12 / (12 + (cap-frame).clamp_min(0)), ((frame - 2*cap/3)/(cap/3)).clamp(0, 1))
    return out
