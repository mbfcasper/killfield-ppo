"""Observation features for the tensor simulation (src/tsim.py), computed on the device for every seat.

Everything is a function of the public state (maze, both tank poses, bullets); no button of the other
seat is read. Coordinates are egocentric: "forward" is the direction the barrel points, "right" is 90
degrees clockwise on screen. Lengths are in cells.

Scalars (SCALARS floats per seat):
  self      cell fraction x, y; cell x / 12, y / 10; ammo left / 5; trigger released; wall contact x2;
            maze w / 12, h / 10; time / 1000; both alive flags
  opponent  position forward/right, distance; its heading as sin/cos relative to ours; the bearing
            from its barrel to us as sin/cos; its ammo left / 5
  walls     16 rays from the hull centre, every 22.5 degrees from forward: distance to the first wall
  aim       a shot fired now along forward and along +-10, 20, 30 degrees, followed for three
            segments (two ricochets): the closest it passes to the opponent and how far along its
            path; the same seven for the opponent's barrel against us
  path      maze path length to the opponent's cell and the direction of the first step

Bullets (10 slots x BULLET floats, with a mask): position forward/right, velocity forward/right,
ours or theirs, bounced, life left, and its three-segment path's closest pass to us and to the
opponent with the path length to each.

The wall model for rays is the stroke centre lines on a uniform grid (thickness and the floored grid
lines are ignored: under two pixels), and a ricochet mirrors the crossed axis. That is information for
the policy, not physics: the simulation itself stays exact.
"""
import math

import torch

from tsim import BULLET_LIFETIME, BULLET_SPEED, DEG, MAX_BULLETS, MAX_H, MAX_W, SLOTS

RAYS = 16
AIM_OFFSETS = (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)
SEGMENTS = 3
SCALARS = 13 + 8 + RAYS + 4 * len(AIM_OFFSETS) + 3
BULLET = 11
CELLS = MAX_W * MAX_H
FAR = 255


def ray_cast(sim, e, ox, oy, dx, dy):
    """Distance along the unit direction (dx, dy) from (ox, oy) to the first wall stroke crossed.
    e: [m]; the rest [m, k]. Returns the distance [m, k] and whether the stroke was vertical."""
    scale = sim.scale[e][:, None]
    w, h = sim.mw[e][:, None], sim.mh[e][:, None]
    hw, vw = sim.hw[e].flatten(1), sim.vw[e].flatten(1)
    cx = torch.floor(ox / scale).long().clamp(0, MAX_W - 1)
    cy = torch.floor(oy / scale).long().clamp(0, MAX_H - 1)
    cx, cy = torch.minimum(cx, w - 1), torch.minimum(cy, h - 1)
    big = torch.full_like(ox, 1e9)
    sx, sy = dx > 0, dy > 0
    inv_x = torch.where(dx.abs() > 1e-9, 1.0 / dx.abs().clamp(min=1e-9), big)
    inv_y = torch.where(dy.abs() > 1e-9, 1.0 / dy.abs().clamp(min=1e-9), big)
    tx = torch.where(sx, (cx + 1).to(ox.dtype) * scale - ox, ox - cx.to(ox.dtype) * scale) * inv_x
    ty = torch.where(sy, (cy + 1).to(ox.dtype) * scale - oy, oy - cy.to(ox.dtype) * scale) * inv_y
    dist = torch.zeros_like(ox)
    vertical = torch.zeros_like(sx)
    done = torch.zeros_like(sx)
    for _ in range(MAX_W + MAX_H):
        go_x = tx <= ty
        line_x = cx + sx.long()                       # the vertical grid line crossed, at row cy
        line_y = cy + sy.long()                       # the horizontal grid line crossed, at column cx
        wall = torch.where(go_x, vw.gather(1, (line_x * MAX_H + cy).clamp(0, vw.shape[1] - 1)),
                           hw.gather(1, (line_y * MAX_W + cx).clamp(0, hw.shape[1] - 1)))
        stop = ~done & wall
        dist = torch.where(stop, torch.where(go_x, tx, ty), dist)
        vertical = torch.where(stop, go_x, vertical)
        done = done | stop
        if bool(done.all()):
            break
        adv_x, adv_y = ~done & go_x, ~done & ~go_x
        cx = torch.where(adv_x, cx + torch.where(sx, 1, -1), cx).clamp(0, MAX_W - 1)
        cy = torch.where(adv_y, cy + torch.where(sy, 1, -1), cy).clamp(0, MAX_H - 1)
        tx = torch.where(adv_x, tx + scale * inv_x, tx)
        ty = torch.where(adv_y, ty + scale * inv_y, ty)
    dist = torch.where(done, dist, torch.minimum(tx, ty))
    return dist, vertical


def closest_pass(sim, e, ox, oy, dx, dy, px, py):
    """Follow a point from (ox, oy) along (dx, dy) for SEGMENTS straight segments, mirroring at each
    wall, and return the closest distance to (px, py) and the path length at that moment. [m, k]."""
    best = torch.full_like(ox, 1e9)
    best_len = torch.zeros_like(ox)
    travelled = torch.zeros_like(ox)
    for segment in range(SEGMENTS):
        reach, vertical = ray_cast(sim, e, ox, oy, dx, dy)
        along = ((px - ox) * dx + (py - oy) * dy).clamp(min=0.0)
        along = torch.minimum(along, reach)
        gap = torch.hypot(ox + along * dx - px, oy + along * dy - py)
        better = gap < best
        best = torch.where(better, gap, best)
        best_len = torch.where(better, travelled + along, best_len)
        if segment + 1 < SEGMENTS:
            back = (reach - 0.5).clamp(min=0.0)
            ox, oy = ox + back * dx, oy + back * dy
            dx, dy = torch.where(vertical, -dx, dx), torch.where(vertical, dy, -dy)
            travelled = travelled + back
    return best, best_len


def update_paths(sim, env):
    """All-pairs maze distances for the environments in `env`, kept in sim.path [n, 120, 120] (uint8)."""
    if not hasattr(sim, "path"):
        sim.path = torch.full((sim.n, CELLS, CELLS), FAR, dtype=torch.uint8, device=sim.device)
        cell = torch.arange(CELLS, device=sim.device)
        sim._cell_x, sim._cell_y = cell // MAX_H, cell % MAX_H
    if env.shape[0] == 0:
        return
    x, y = sim._cell_x[None, :], sim._cell_y[None, :]
    w, h = sim.mw[env][:, None], sim.mh[env][:, None]
    hw, vw = sim.hw[env].flatten(1), sim.vw[env].flatten(1)
    inside = (x < w) & (y < h)
    # An open edge to each of the four neighbours (up, down, left, right), per cell.
    opens = torch.stack((
        inside & (y > 0) & ~hw.gather(1, (y * MAX_W + x).expand(env.shape[0], -1)),
        inside & (y < h - 1) & ~hw.gather(1, ((y + 1) * MAX_W + x).expand(env.shape[0], -1)),
        inside & (x > 0) & ~vw.gather(1, (x * MAX_H + y).expand(env.shape[0], -1)),
        inside & (x < w - 1) & ~vw.gather(1, ((x + 1) * MAX_H + y).expand(env.shape[0], -1)),
    ), 1)                                                        # [k, 4, 120]
    cell = torch.arange(CELLS, device=sim.device)
    neighbour = torch.stack((cell - 1, cell + 1, cell - MAX_H, cell + MAX_H)).clamp(0, CELLS - 1)   # [4, 120]
    dist = torch.full((env.shape[0], CELLS, CELLS), FAR, dtype=torch.int16, device=sim.device)
    dist[:, cell, cell] = 0
    for _ in range(CELLS):
        best = dist
        for d in range(4):
            via = dist[:, :, neighbour[d]] + 1                    # [k, source, cell]: step from the neighbour
            via = torch.where(opens[:, d][:, None, :], via, torch.full_like(via, FAR))
            best = torch.minimum(best, via)
        best = best.clamp(max=FAR)
        if torch.equal(best, dist):
            break
        dist = best
    sim.path[env] = dist.to(torch.uint8)
    sim._opens = getattr(sim, "_opens", torch.zeros(sim.n, 4, CELLS, dtype=torch.bool, device=sim.device))
    sim._opens[env] = opens


def observe(sim):
    """Features for both seats: scalars [n, 2, SCALARS], bullets [n, 2, SLOTS, BULLET], mask [n, 2, SLOTS]."""
    n, dt = sim.n, sim.dtype
    e = sim.env_ids.repeat_interleave(2)                           # [2n], entry = env * 2 + seat
    scale = sim.scale[e]
    x, y, rot = sim.tx.flatten(), sim.ty.flatten(), sim.trot.flatten()
    ox, oy, orot = sim.tx.flip(1).flatten(), sim.ty.flip(1).flatten(), sim.trot.flip(1).flatten()
    rad = (rot - 90.0) * DEG
    fx, fy = torch.cos(rad), torch.sin(rad)                        # forward; right = (-fy, fx)
    orad = (orot - 90.0) * DEG
    ofx, ofy = torch.cos(orad), torch.sin(orad)

    def ego(vx, vy):
        return vx * fx[:, None] + vy * fy[:, None], -vx * fy[:, None] + vy * fx[:, None]

    alive, oalive = sim.alive.flatten().to(dt), sim.alive.flip(1).flatten().to(dt)
    cellx, celly = x / scale, y / scale
    own = torch.stack((
        cellx - torch.floor(cellx), celly - torch.floor(celly), torch.floor(cellx) / MAX_W, torch.floor(celly) / MAX_H,
        (MAX_BULLETS - sim.fired.flatten()).to(dt) / MAX_BULLETS, sim.trigger_released.flatten().to(dt),
        sim.hit_something.flatten().to(dt), sim.wall_sliding.flatten().to(dt),
        sim.mw[e].to(dt) / MAX_W, sim.mh[e].to(dt) / MAX_H, sim.frame[e].to(dt) / 1000.0, alive, oalive,
    ), 1)

    rel_f, rel_r = ego((ox - x)[:, None], (oy - y)[:, None])
    rel_f, rel_r = rel_f[:, 0] / scale, rel_r[:, 0] / scale
    away = torch.hypot(rel_f, rel_r)
    # The opponent's heading relative to ours, and how far its barrel points away from us.
    heading_c, heading_s = ofx * fx + ofy * fy, -ofx * fy + ofy * fx
    to_us_x, to_us_y = (x - ox) / (away * scale).clamp(min=1e-6), (y - oy) / (away * scale).clamp(min=1e-6)
    bearing_c, bearing_s = ofx * to_us_x + ofy * to_us_y, -ofx * to_us_y + ofy * to_us_x
    opp = torch.stack((rel_f / 8.0, rel_r / 8.0, away / 12.0, heading_c, heading_s, bearing_c, bearing_s,
                       (MAX_BULLETS - sim.fired.flip(1).flatten()).to(dt) / MAX_BULLETS), 1)

    ray_angle = rad[:, None] + torch.arange(RAYS, device=sim.device, dtype=dt) * (2.0 * math.pi / RAYS)
    walls, _ = ray_cast(sim, e, x[:, None].expand(-1, RAYS), y[:, None].expand(-1, RAYS),
                        torch.cos(ray_angle), torch.sin(ray_angle))
    walls = (walls / scale[:, None]).clamp(max=8.0) / 8.0

    fan = torch.tensor(AIM_OFFSETS, device=sim.device, dtype=dt) * DEG
    k = fan.shape[0]

    def aim(sx, sy, srad, tx, ty):
        ang = srad[:, None] + fan
        gap, length = closest_pass(sim, e, sx[:, None].expand(-1, k), sy[:, None].expand(-1, k),
                                   torch.cos(ang), torch.sin(ang), tx[:, None].expand(-1, k), ty[:, None].expand(-1, k))
        return (gap / scale[:, None]).clamp(max=4.0) / 4.0, (length / scale[:, None]).clamp(max=24.0) / 24.0

    aim_gap, aim_len = aim(x, y, rad, ox, oy)
    threat_gap, threat_len = aim(ox, oy, orad, x, y)

    my_cell = (torch.floor(cellx).long().clamp(0, MAX_W - 1) * MAX_H + torch.floor(celly).long().clamp(0, MAX_H - 1))
    op_cell = (torch.floor(ox / scale).long().clamp(0, MAX_W - 1) * MAX_H
               + torch.floor(oy / scale).long().clamp(0, MAX_H - 1))
    from_opp = sim.path[e, op_cell]                                # [2n, 120]: distance from the opponent's cell
    steps = from_opp.gather(1, my_cell[:, None])[:, 0].to(dt)
    cell = torch.arange(CELLS, device=sim.device)
    neighbour = torch.stack((cell - 1, cell + 1, cell - MAX_H, cell + MAX_H)).clamp(0, CELLS - 1)
    options = from_opp.gather(1, neighbour[:, my_cell].t()).to(torch.int16)                 # [2n, 4]
    options = torch.where(sim._opens[e, :, my_cell], options, torch.full_like(options, FAR + 1))
    step_dir = options.argmin(1)
    step_x = torch.tensor([0.0, 0.0, -1.0, 1.0], device=sim.device, dtype=dt)[step_dir]
    step_y = torch.tensor([-1.0, 1.0, 0.0, 0.0], device=sim.device, dtype=dt)[step_dir]
    step_f, step_r = ego(step_x[:, None], step_y[:, None])
    reachable = (steps < FAR).to(dt)
    path = torch.stack((steps.clamp(max=40.0) / 40.0, step_f[:, 0] * reachable, step_r[:, 0] * reachable), 1)

    scalars = torch.cat((own, opp, walls, aim_gap, aim_len, threat_gap, threat_len, path), 1)

    # Bullets, from each seat's point of view.
    bx, by = sim.bx.repeat_interleave(2, 0), sim.by.repeat_interleave(2, 0)                 # [2n, SLOTS]
    bvx, bvy = sim.bvx.repeat_interleave(2, 0), sim.bvy.repeat_interleave(2, 0)
    mask = sim.b_active.repeat_interleave(2, 0)
    seat = torch.arange(2, device=sim.device).repeat(n)
    mine = (sim.b_owner.repeat_interleave(2, 0) == seat[:, None]).to(dt)
    speed = torch.hypot(bvx, bvy).clamp(min=1e-6)
    ux, uy = bvx / speed, bvy / speed
    ux, uy = torch.where(mask, ux, torch.ones_like(ux)), torch.where(mask, uy, torch.zeros_like(uy))   # an empty slot's ray ends at once
    pos_f, pos_r = ego(bx - x[:, None], by - y[:, None])
    vel_f, vel_r = ego(ux, uy)
    sc = scale[:, None]
    gap_me, len_me = closest_pass(sim, e, bx, by, ux, uy, x[:, None].expand(-1, SLOTS), y[:, None].expand(-1, SLOTS))
    gap_op, len_op = closest_pass(sim, e, bx, by, ux, uy, ox[:, None].expand(-1, SLOTS), oy[:, None].expand(-1, SLOTS))
    bullets = torch.stack((
        pos_f / sc / 8.0, pos_r / sc / 8.0, vel_f, vel_r, mine,
        sim.b_bounced.repeat_interleave(2, 0).to(dt), sim.b_life.repeat_interleave(2, 0).to(dt) / BULLET_LIFETIME,
        (gap_me / sc).clamp(max=4.0) / 4.0, (len_me / sc).clamp(max=24.0) / 24.0,
        (gap_op / sc).clamp(max=4.0) / 4.0, (len_op / sc).clamp(max=24.0) / 24.0,
    ), 2)
    bullets = bullets * mask[..., None].to(dt)
    return scalars.view(n, 2, SCALARS), bullets.view(n, 2, SLOTS, BULLET), mask.view(n, 2, SLOTS)
