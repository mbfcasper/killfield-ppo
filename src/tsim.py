"""Batched tensor simulation of the Killfield duel: N rounds at once on one device (PyTorch).

A port of `engine/src/game.rs` at commit 0ccc4ab of github.com/Cichlider/killfield, for the
18 button actions of `kf_set_hybrid_action` and the browser wheel's between-frame inputs:

- tank motion: five substeps, the wall probes, separation, sliding with friction, tangent alignment,
  and the ten-degree lattice snap;
- edge-triggered fire, five bullets a tank. Button shots wait one frame. Between-frame wheel
  shots spawn before rotation and move on the next step;
- bullets: seven substeps a frame with the engine's ricochet rule, one hit test a frame, harmless to
  their owner until the first bounce, 250 frames of life;
- a round: after a death the world stays live until the 75th step after the last death, then the round
  is scored (the surviving seat, or 2 for a double KO).

Mazes are not generated here. They come from a bank dumped from the real engine by
`src/dump_engine.mjs`, so their distribution is the engine's; the two spawn cells are drawn uniformly
from the cells reachable from the engine's first spawn cell, and the headings from the engine's 32.

`tasks/002-gpu-ppo-2026-11-23/parity.py` replays engine traces through this file in float64. Training
runs it in float32. Nothing here runs on the Mac.
"""
import json
import math
import os
from weakref import WeakKeyDictionary

import torch

FPS = 25
MAX_W, MAX_H = 12, 10
MAX_BULLETS = 5                 # in flight, per tank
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

# Wall probe points in local sprite units (rotation 0 points up, -y), as in game.rs.
PROBES_FRONT = [[-BW / 2, -BH / 2], [-BW / 4, -BH / 2], [BW / 4, -BH / 2], [BW / 2, -BH / 2],
                [-TW / 6, (-TH / 16) * 11], [TW / 6, (-TH / 16) * 11]]
PROBES_REAR = [[-BW / 2, BH / 2], [-BW / 4, BH / 2], [0.0, BH / 2], [BW / 4, BH / 2], [BW / 2, BH / 2]]
PROBES_RIGHT = [[BW / 2, (-BH / 6) * 2], [BW / 2, -BH / 6], [BW / 2, 0.0], [BW / 2, BH / 6], [BW / 2, (BH / 6) * 2]]
PROBES_LEFT = [[-BW / 2, (-BH / 6) * 2], [-BW / 2, -BH / 6], [-BW / 2, 0.0], [-BW / 2, BH / 6], [-BW / 2, (BH / 6) * 2]]
_D = math.sqrt(0.5)
SEPARATION_DIRS = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [_D, _D], [_D, -_D], [-_D, _D], [-_D, -_D]]


def maze_scale(w, h):
    """setup_battle: the cell size in pixels."""
    return min((MOVIE_HEIGHT - HEIGHT_TO_BOTTOM) / (h + 0.125), MOVIE_WIDTH / (w + 0.125))


def maze_scales(w, h):
    return torch.minimum((MOVIE_HEIGHT - HEIGHT_TO_BOTTOM) / (h.to(torch.float64) + 0.125),
                         MOVIE_WIDTH / (w.to(torch.float64) + 0.125))


def norm_rot(deg):
    """Normalise to (-180, 180], as game.rs norm_rot (Rust % is fmod)."""
    d = torch.fmod(deg, 360.0)
    d = torch.where(d > 180.0, d - 360.0, d)
    return torch.where(d <= -180.0, d + 360.0, d)


def point_in_shape(x, y, rot, bx, by, disp):
    """Closed body and barrel rectangles in sprite coordinates (broadcastable tensors)."""
    c, sn = torch.cos(rot * DEG), torch.sin(rot * DEG)
    dx, dy = bx - x, by - y
    lx, ly = (dx * c + dy * sn) / disp, (-dx * sn + dy * c) / disp
    return ((lx >= -BW / 2) & (lx <= BW / 2) & (ly >= -BH / 2) & (ly <= BH / 2)) | \
           ((lx.abs() <= SHAPE_BARREL_HALF_WIDTH) & (ly >= SHAPE_BARREL_TIP_Y) & (ly <= 0.0))


def cell_neighbors(x, y, width, height, step_x, step_y):
    """Neighbour IDs and destination bounds for sources on the padded grid.

    Check both coordinates against the actual maze before flattening. A
    missing neighbour uses the source ID as a safe address for masked reads.
    """
    nx, ny = x[..., None] + step_x, y[..., None] + step_y
    inside = (nx >= 0) & (nx < width[..., None]) & (ny >= 0) & (ny < height[..., None])
    source = (x * MAX_H + y)[..., None]
    return torch.where(inside, nx * MAX_H + ny, source), inside


_plane_tables = WeakKeyDictionary()
_reset_tables = WeakKeyDictionary()


class MazeBank:
    """Immutable maze geometry. Cell addresses use x * MAX_H + y throughout."""

    def __init__(self, w, h, hw, vw, reach=None, *, start=None):
        self.w, self.h, self.hw, self.vw = w, h, hw, vw
        cells = MAX_W * MAX_H
        self.path = w.new_empty((len(w), cells, cells), dtype=torch.uint8)
        self.reach = hw.new_empty((len(w), cells))
        self.dead_end = w.new_empty((len(w), cells), dtype=torch.float32)
        self.open_sides = self.path.new_empty((len(w), cells))
        self.planes = w.new_empty((len(w), 6, MAX_H, MAX_W), dtype=torch.float64)
        if start is None:
            start = reach.long().argmax(1)
        # Tensor callers can supply a flattened start directly. Validate before
        # any gather; negative indices would otherwise select from the far end.
        valid_size = (w > 0) & (w <= MAX_W) & (h > 0) & (h <= MAX_H)
        valid_start = (start >= 0) & (start // MAX_H < w) & (start % MAX_H < h)
        if not bool((valid_size & valid_start).all()):
            raise ValueError("maze dimensions or first spawn cell outside the supported grid")
        cell = torch.arange(cells, device=w.device)
        x, y = cell // MAX_H, cell % MAX_H
        # Rust calc_reachable pushes left, right, up, down, marking cells on push.
        step_x = cell.new_tensor((-1, 1, 0, 0))
        step_y = cell.new_tensor((0, 0, -1, 1))
        for i in range(0, len(w), 128):
            rows = slice(i, i + 128)
            width, height = w[rows, None], h[rows, None]
            valid = (x < width) & (y < height)
            walls = torch.stack((vw[rows, x, y], vw[rows, x + 1, y],
                                 hw[rows, y, x], hw[rows, y + 1, x]), -1)
            nb, bounds = cell_neighbors(x, y, width, height, step_x, step_y)
            edges = ~walls & bounds & valid[..., None]
            distance = torch.full_like(self.path[rows], 255, dtype=torch.int16)
            distance[:, cell, cell] = torch.where(valid, 0, 255).short()
            env = torch.arange(len(width), device=w.device)
            for d in range(4):
                index = env[:, None], cell, nb[..., d]
                distance[index] = torch.where(edges[..., d], 1, distance[index])
            for k in range(cells):
                distance = torch.minimum(distance, distance[:, :, k:k+1] + distance[:, k:k+1, :])
            self.path[rows] = distance.byte()
            component = distance[env, start[rows]] < 255
            self.reach[rows] = component
            depth = self._dead_ends(edges, nb, start[rows])
            self.dead_end[rows] = depth.float().masked_fill(~component, float("nan"))
            self.open_sides[rows] = edges.sum(-1)
            planes = [valid, *(walls[..., d] & valid for d in (2, 1, 3, 0)), depth.double() / 5]
            self.planes[rows] = torch.stack(planes, 1).view(-1, 6, MAX_W, MAX_H).transpose(2, 3)

    @staticmethod
    def _dead_ends(edges, nb, start):
        """Batched Rust DFS then find_dead_ends. Synchronous leaf peeling changes tree penalties."""
        n, cells, _ = edges.shape
        row = torch.arange(n, device=start.device)
        seen = torch.zeros_like(edges[..., 0])
        seen[row, start] = True
        # Slot 'cells' is scratch for masked writes. Real stack entries
        # occupy slots 0..cells-1 and contain only cell IDs.
        stack = start.new_zeros((n, cells + 1))
        order = torch.zeros_like(stack)
        stack[:, 0] = start
        size = torch.ones_like(start)
        length = torch.zeros_like(size)
        for _ in range(cells):
            live = size > 0
            size = size - live.long()
            at = torch.where(live, stack[row, size], start)
            order[row, torch.where(live, length, cells)] = at
            length = length + live.long()
            for d in range(4):
                dest = nb[row, at, d]
                push = live & edges[row, at, d] & ~seen[row, dest]
                stack[row, torch.where(push, size, cells)] = dest
                size = size + push.long()
                seen[row, dest] |= push
        depth = torch.zeros_like(seen, dtype=torch.int16)
        # Every original entry pops once. Each labelled cell pushes at most once.
        for _ in range(2 * cells):
            live = length > 0
            length = length - live.long()
            at = torch.where(live, order[row, length], start)
            dest = nb[row, at]
            adjacent = edges[row, at]
            penalty = depth[row[:, None], dest]
            open_edge = adjacent & (penalty == 0)
            count = open_edge.sum(-1)
            mark = live & (depth[row, at] == 0) & (count <= 1)
            value = torch.where(adjacent & (penalty > 0), (penalty - 1).clamp_min(1), 5).amin(-1)
            depth[row, at] = torch.where(mark, value, depth[row, at])
            push = mark & (count == 1)
            direction = open_edge.byte().argmax(1, keepdim=True)
            next_cell = dest.gather(1, direction).squeeze(1)
            order[row, torch.where(push, length, cells)] = next_cell
            length = length + push.long()
        return depth

    def __len__(self):
        return self.w.shape[0]

    def observation_planes(self, dtype, *, native=False):
        # The CUDA frame kernel narrows through kf_real even with double output.
        narrow = native and self.planes.is_cuda
        tables = _plane_tables.setdefault(self, {})
        key = dtype, narrow
        if key not in tables:
            planes = self.planes.float() if narrow else self.planes
            tables[key] = planes.to(dtype)
        return tables[key]

    def reset_tables(self, dtype):
        tables = _reset_tables.setdefault(self, {})
        if dtype not in tables:
            scale = maze_scales(self.w, self.h)
            lines = torch.arange(max(MAX_W, MAX_H) + 1, device=scale.device, dtype=torch.float64)
            grid = torch.floor(lines * scale[:, None]).to(dtype)
            bands = self.hw.new_zeros((len(self), 2 * MAX_W + 3, 2 * MAX_H + 3))
            for offset in range(3):
                bands[:, 1+offset:1+offset+2*MAX_W:2, 1::2] |= self.hw.transpose(1, 2)
                bands[:, 1::2, 1+offset:1+offset+2*MAX_H:2] |= self.vw
            tables[dtype] = (scale.to(dtype), torch.floor(scale / 16.).to(dtype),
                             grid[:, :MAX_W+1], grid[:, :MAX_H+1], bands)
        return tables[dtype]

    def to(self, device):
        device = torch.device(device)
        if (device == torch.device("cuda") and self.w.is_cuda
                and os.environ.get("KF_MAZE_BANK_INDEX") == "1"):
            device = torch.device("cuda", torch.cuda.current_device())
        if self.w.device == device:
            return self
        result = object.__new__(MazeBank)
        for name, tensor in vars(self).items():
            setattr(result, name, tensor.to(device))
        return result

    @staticmethod
    def from_records(records, device="cpu"):
        """Decode engine dump records; compute all maze tables once on the requested device."""
        n = len(records)
        w = torch.tensor([r["w"] for r in records], dtype=torch.long)
        h = torch.tensor([r["h"] for r in records], dtype=torch.long)
        hw = torch.zeros(n, MAX_H + 1, MAX_W, dtype=torch.bool)
        vw = torch.zeros(n, MAX_W + 1, MAX_H, dtype=torch.bool)
        start = []
        for k, r in enumerate(records):
            mw, mh = r["w"], r["h"]
            if not (1 <= mw <= MAX_W and 1 <= mh <= MAX_H):
                raise ValueError(f"maze record {k} has unsupported dimensions {mw} x {mh}")
            hw[k, :mh+1, :mw] = torch.tensor([c == "1" for c in r["hw"]]).view(mh+1, mw)
            vw[k, :mw+1, :mh] = torch.tensor([c == "1" for c in r["vw"]]).view(mw+1, mh)
            scale = maze_scale(mw, mh)
            x, y = r["tanks"][0][:2]
            cx, cy = int(x // scale), int(y // scale)
            if not (0 <= cx < mw and 0 <= cy < mh):
                raise ValueError(f"maze record {k} has first spawn cell {(cx, cy)} outside {mw} x {mh}")
            start.append(cx * MAX_H + cy)
        return MazeBank(*(v.to(device) for v in (w, h, hw, vw)),
                        start=torch.tensor(start, device=device, dtype=torch.long))

    @staticmethod
    def from_jsonl(path, limit=None, device="cpu"):
        records = []
        with open(path) as f:
            for line in f:
                records.append(json.loads(line))
                if limit and len(records) >= limit:
                    break
        return MazeBank.from_records(records, device=device)


class TensorSim:
    """N independent rounds. Tanks are indexed [env, seat]; bullets [env, slot]."""

    def __init__(self, n, bank, device="cpu", dtype=torch.float32, seed=0):
        self.n, self.device, self.dtype = n, torch.device(device), dtype
        self.bank = bank.to(self.device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        f = dict(device=self.device, dtype=dtype)
        self.probes_front = torch.tensor(PROBES_FRONT, **f)
        self.probes_rear = torch.tensor(PROBES_REAR, **f)
        self.probes_all = torch.tensor(PROBES_FRONT + PROBES_REAR + PROBES_LEFT + PROBES_RIGHT, **f)
        rings = torch.arange(1, SEPARATION_STEPS + 1, **f) / SEPARATION_STEPS
        dirs = torch.tensor(SEPARATION_DIRS, **f)
        self.sep_offsets = (rings[:, None, None] * dirs[None, :, :]).reshape(-1, 2)  # ring-major, as the engine searches
        z = lambda *shape, **kw: torch.zeros(*shape, device=self.device, **kw)
        # maze
        self.mw, self.mh = z(n, dtype=torch.long), z(n, dtype=torch.long)
        self.scale, self.half_t = z(n, dtype=dtype), z(n, dtype=dtype)
        self.gx, self.gy = z(n, MAX_W + 1, dtype=dtype), z(n, MAX_H + 1, dtype=dtype)   # floored grid lines
        self.hw, self.vw = z(n, MAX_H + 1, MAX_W, dtype=torch.bool), z(n, MAX_W + 1, MAX_H, dtype=torch.bool)
        self.wall_bands = z(n, 2 * MAX_W + 3, 2 * MAX_H + 3, dtype=torch.bool)
        self.maze_id = z(n, dtype=torch.long)
        # tanks
        self.tx, self.ty, self.trot = z(n, 2, dtype=dtype), z(n, 2, dtype=dtype), z(n, 2, dtype=dtype)
        self.alive = z(n, 2, dtype=torch.bool)
        self.trigger_released = z(n, 2, dtype=torch.bool)
        self.fired = z(n, 2, dtype=torch.long)            # bullets in flight
        self.hit_something, self.wall_sliding = z(n, 2, dtype=torch.bool), z(n, 2, dtype=torch.bool)
        # bullets
        self.bx, self.by, self.bvx, self.bvy = (z(n, SLOTS, dtype=dtype) for _ in range(4))
        self.b_active, self.b_just, self.b_bounced = (z(n, SLOTS, dtype=torch.bool) for _ in range(3))
        self.b_owner, self.b_life, self.b_id = (z(n, SLOTS, dtype=torch.long) for _ in range(3))
        self.bullet_depth = z(n, dtype=torch.long)
        # round
        self.end_count = torch.full((n,), -1, device=self.device, dtype=torch.long)
        self.frozen = z(n, dtype=torch.bool)
        self.winner = torch.full((n,), -1, device=self.device, dtype=torch.long)
        self.frame = z(n, dtype=torch.long)
        self.env_ids = torch.arange(n, device=self.device)
        self._continuous_turn = None  # one frame of wheel steering, consumed by step

    # ------------------------------------------------------------------ setup

    def lane_tensors(self):
        """State at a frame boundary, excluding immutable geometry helpers and batch indices."""
        constants = {"probes_front", "probes_rear", "probes_all", "sep_offsets", "env_ids"}
        return {k: v for k, v in vars(self).items() if isinstance(v, torch.Tensor) and k not in constants}

    def copy_envs(self, src_ids, dst_ids, *, source=None):
        """Copy a frame boundary, including a pending wheel input, between lanes sharing a bank.

        step() draws no random numbers. gen is a batch-wide reset generator, never lane state.
        Callers using seeded round/action streams copy those separately.
        """
        source = self if source is None else source
        constants = {"probes_front", "probes_rear", "probes_all", "sep_offsets", "env_ids"}
        for name, field in vars(source).items():
            if isinstance(field, torch.Tensor) and name not in constants and name != "_continuous_turn":
                getattr(self, name)[dst_ids] = field[src_ids]
        if source._continuous_turn is not None:
            if self._continuous_turn is None:
                self._continuous_turn = torch.zeros_like(self.alive)
            self._continuous_turn[dst_ids] = source._continuous_turn[src_ids]
        elif self._continuous_turn is not None:
            self._continuous_turn[dst_ids] = False

    def set_maze(self, env, maze):
        """Load bank mazes `maze` into environments `env` (both 1-D long tensors)."""
        w, h = self.bank.w[maze], self.bank.h[maze]
        self.mw[env], self.mh[env] = w, h
        self.hw[env], self.vw[env] = self.bank.hw[maze], self.bank.vw[maze]
        self.maze_id[env] = maze
        if os.environ.get("KF_TRIM_LAUNCHES") == "1":
            for dest, table in zip((self.scale, self.half_t, self.gx, self.gy, self.wall_bands),
                                   self.bank.reset_tables(self.dtype), strict=True):
                dest[env] = table[maze]
            return
        scale = maze_scales(w, h)
        self.scale[env] = scale.to(self.dtype)
        self.half_t[env] = torch.floor(scale / 16.0).to(self.dtype)
        lines_x = torch.arange(MAX_W + 1, device=self.device, dtype=torch.float64)
        lines_y = torch.arange(MAX_H + 1, device=self.device, dtype=torch.float64)
        self.gx[env] = torch.floor(lines_x[None, :] * scale[:, None]).to(self.dtype)
        self.gy[env] = torch.floor(lines_y[None, :] * scale[:, None]).to(self.dtype)
        # Odd indices are grid lines, even indices gaps (including the exterior).
        bands = self.wall_bands.new_zeros(len(env), 2 * MAX_W + 3, 2 * MAX_H + 3)
        hwall, vwall = self.hw[env].transpose(1, 2), self.vw[env]
        for offset in range(3):
            bands[:, 1+offset:1+offset+2*MAX_W:2, 1::2] |= hwall
            bands[:, 1::2, 1+offset:1+offset+2*MAX_H:2] |= vwall
        self.wall_bands[env] = bands

    def set_round(self, env, cells, rotations):
        """Start a round in `env`: cells [k, 2, 2] (cell x, y per seat), rotations [k, 2] in degrees."""
        scale = self.scale[env].to(torch.float64)[:, None]
        self.tx[env] = ((cells[..., 0].to(torch.float64) + 0.5) * scale).to(self.dtype)
        self.ty[env] = ((cells[..., 1].to(torch.float64) + 0.5) * scale).to(self.dtype)
        self.trot[env] = rotations.to(self.dtype)
        self.alive[env] = True
        self.trigger_released[env] = True
        self.fired[env] = 0
        self.hit_something[env] = False
        self.wall_sliding[env] = False
        self.b_active[env] = False
        self.b_just[env] = False
        self.bullet_depth[env] = 0
        self.end_count[env] = -1
        self.frozen[env] = False
        self.winner[env] = -1
        self.frame[env] = 0
        if getattr(self, "_continuous_turn", None) is not None:
            self._continuous_turn[env] = False

    def reset(self, env=None):
        """New maze and spawns for `env` (default: all), drawn as the engine draws them."""
        env = self.env_ids if env is None else env
        k = env.shape[0]
        if k == 0:
            return
        maze = torch.randint(len(self.bank), (k,), device=self.device, generator=self.gen)
        self.set_maze(env, maze)
        # Two different reachable cells, uniformly: Gumbel top-2 over the reachable mask.
        noise = torch.rand(k, MAX_W * MAX_H, device=self.device, generator=self.gen)
        score = torch.where(self.bank.reach[maze], noise, torch.full_like(noise, -1.0))
        picks = score.topk(2, dim=1).indices
        cells = torch.stack((picks // MAX_H, picks % MAX_H), dim=-1)
        headings = torch.randint(32, (k, 2), device=self.device, generator=self.gen).to(torch.float64) * 11.25
        self.set_round(env, cells, norm_rot(headings))

    # ------------------------------------------------------------------ walls

    def _band(self, e, p, grid, limit):
        scale, half = self.scale[e, None], self.half_t[e, None]
        nearest = (p / scale).round().long().clamp(0, limit)
        delta = p - grid[e[:, None], nearest]
        return 2 * nearest + (delta > half).long() - (delta < -half).long() + 1

    def wall_hit(self, e, px, py):
        """Exact square-cap strokes, queried in the grid of wall bands and gaps.

        Along each axis a point is either in a closed band around a floored grid
        line or in the open gap beside it. The union of all stroke rectangles
        is constant on each Cartesian product of those intervals.
        """
        i = self._band(e, px, self.gx, MAX_W)
        j = self._band(e, py, self.gy, MAX_H)
        return self.wall_bands[e[:, None], i, j]

    def _probe_offsets(self, e, rot, probes):
        s = (DISPLAY_SCALE * self.scale[e])[:, None, None]
        th = rot * DEG
        c, sn = torch.cos(th)[..., None], torch.sin(th)[..., None]
        lx, ly = probes[:, 0], probes[:, 1]
        return s * (lx * c - ly * sn), s * (lx * sn + ly * c)

    def probe_hit(self, e, x, y, rot, probes):
        """Any of the probes of a tank inside a wall. Poses: [m] or [m, candidates]."""
        shape = x.shape
        x, y, rot = (v.reshape(shape[0], -1) for v in (x, y, rot))
        dx, dy = self._probe_offsets(e, rot, probes)
        px, py = x[..., None] + dx, y[..., None] + dy
        hit = self.wall_hit(e, px.flatten(1), py.flatten(1)).view(px.shape).any(-1)
        return hit.view(shape)

    def any_side_hit(self, e, x, y, rot):
        return self.probe_hit(e, x, y, rot, self.probes_all)

    def separate(self, e, x, y, rot, hit=None, dense=False):
        """First of the 40 offsets clearing all probes (engine ring/direction order)."""
        if hit is None:
            hit = self.any_side_hit(e, x, y, rot)
        if dense:
            # Bound peak probe memory even when a compacted batch is large.
            if x.numel() > 1024:
                parts = [self.separate(*(v[i:i+1024] for v in (e, x, y, rot, hit)), dense=True)
                         for i in range(0, x.numel(), 1024)]
                return tuple(torch.cat(v) for v in zip(*parts))
        else:
            # Dynamic compaction pays for itself before 40 x 21 wall probes.
            ids = hit.nonzero().flatten()
            if ids.numel() == 0:
                return x, y, ~hit
            sx, sy, ok = self.separate(e[ids], x[ids], y[ids], rot[ids], hit[ids], True)
            return x.index_copy(0, ids, sx), y.index_copy(0, ids, sy), (~hit).index_copy(0, ids, ok)
        base = (SEPARATION_BASE * self.scale[e] / 50.0)[:, None]
        cand_x = x[:, None] + self.sep_offsets[:, 0] * base
        cand_y = y[:, None] + self.sep_offsets[:, 1] * base
        # All 40 offsets fit in a box 0.04 cells wide, narrower than either a
        # wall band or a gap for every engine cell size. Each probe therefore
        # samples at most four band pairs. Gather those four flags once, not
        # 40 sets of grid indices, while testing the original summed coordinates.
        dx, dy = self._probe_offsets(e, rot[:, None], self.probes_all)

        def split(candidates, delta, grid, limit):
            low = self._band(e, candidates.amin(1, keepdim=True) + delta[:, 0], grid, limit)
            high = (low + 1).clamp_max(2 * limit + 2)
            line = grid[e[:, None], (low // 2).clamp_max(limit)]
            half = self.half_t[e, None]
            gap = low % 2 == 0
            boundary = torch.where(gap, line - half, line + half)
            points = candidates[..., None] + delta
            upper = (points > boundary[:, None]) | (gap[:, None] & (points == boundary[:, None]))
            return low, high, upper

        i, ii, right = split(cand_x, dx, self.gx, MAX_W)
        j, jj, below = split(cand_y, dy, self.gy, MAX_H)
        row = e[:, None]
        top = torch.where(right, self.wall_bands[row, ii, j][:, None], self.wall_bands[row, i, j][:, None])
        bottom = torch.where(right, self.wall_bands[row, ii, jj][:, None], self.wall_bands[row, i, jj][:, None])
        free = ~torch.where(below, bottom, top).any(-1)
        found = free.any(1)
        first = free.to(torch.int8).argmax(1, keepdim=True)
        return (torch.where(hit & found, cand_x.gather(1, first)[:, 0], x),
                torch.where(hit & found, cand_y.gather(1, first)[:, 0], y), ~hit | found)

    def tank_step(self, e, x, y, rot, buttons, active, *, dense=False, continuous_turn=None):
        """Pure frame update on flat pose vectors. buttons is the nine-way held move.

        The default compacts both expensive collision branches. dense=True is
        the fixed-shape CUDA reference used for comparisons.
        """
        dense = dense and self.device.type != "cpu"
        initial = x, y, rot
        throttle, turn = buttons // 3, buttons % 3
        scale = self.scale[e]
        move = torch.where(throttle == 2, FORWARD_SPEED, torch.where(throttle == 0, -BACKUP_SPEED, 0.0)) \
            * (scale / 50.0) / MOVE_STEPS
        turn_size = ((turn - 1).to(self.dtype) * TURN_SPEED) / MOVE_STEPS
        wants = active & (buttons != 4)
        x, y, _ = self.separate(e, x, y, rot, wants & self.any_side_hit(e, x, y, rot), dense)
        old_x, old_y, old_rot = x, y, rot

        # Optimistic pass: all five substeps, ignoring walls.
        for _ in range(MOVE_STEPS):
            rot = norm_rot(rot + turn_size)
            rad = (rot - 90.0) * DEG
            x = x + torch.cos(rad) * move
            y = y + torch.sin(rad) * move
        hit_something = torch.zeros_like(active)
        wall_sliding = torch.zeros_like(active)

        blocked = active & self.any_side_hit(e, x, y, rot)
        if dense:
            cx, cy, cr, hit, slide = self._careful(e, old_x, old_y, old_rot, move, turn_size, True)
            x, y, rot = (torch.where(blocked, a, b) for a, b in zip((cx, cy, cr), (x, y, rot)))
            hit_something, wall_sliding = blocked & hit, blocked & slide
        else:
            # One device count for the expensive five-substep blocked-tank replay.
            ids = blocked.nonzero().flatten()
            if ids.numel():
                cx, cy, cr, hit, slide = self._careful(e[ids], old_x[ids], old_y[ids], old_rot[ids],
                                                       move[ids], turn_size[ids], False)
                x, y, rot = x.index_copy(0, ids, cx), y.index_copy(0, ids, cy), rot.index_copy(0, ids, cr)
                hit_something = hit_something.index_copy(0, ids, hit)
                wall_sliding = wall_sliding.index_copy(0, ids, slide)

        # Button controllers keep the ten-degree lattice.
        offset = torch.fmod(360.0 + rot, TURN_SPEED)
        snap = ~hit_something & (turn_size != 0) & (offset != 0)
        if continuous_turn is not None:
            snap &= ~continuous_turn
        snapped = torch.where(offset < TURN_SPEED / 2, norm_rot(rot - offset), norm_rot(rot + (TURN_SPEED - offset)))
        rot = torch.where(snap, snapped, rot)

        x, y, rot = (torch.where(active, a, b) for a, b in zip((x, y, rot), initial))
        return x, y, rot, hit_something, wall_sliding

    def pre_step(self, fire_now, rotation):
        """Apply one browser wheel dispatch, seat 0 then seat 1. Return accepted snaps [n,2].

        Both inputs have shape [n,2]. fire_now is a bool press/release tap and
        rotation is absolute degrees (NaN skips the snap). Pass False/NaN for
        keyboard seats. For a wheel seat clear the step fire bit and suppress turn
        on success. A finite heading selects continuous input for any fallback
        turn on this tick. The viewer sends neutral movement when it has no heading.
        """
        from tkern import frame_enabled, frame_pre_step
        if (fire_now.shape != (self.n, 2) or rotation.shape != (self.n, 2)
                or fire_now.dtype != torch.bool or not rotation.is_floating_point()
                or fire_now.device != self.tx.device or rotation.device != self.tx.device):
            raise ValueError("expected bool fire_now and floating rotation, both [n,2] on the sim device")
        rotation = rotation.float()  # kf_set_rotation_if_clear takes f32, even in the f64 engine
        if frame_enabled(self):
            snapped, self._continuous_turn = frame_pre_step(self, fire_now, rotation)
            return snapped
        self._continuous_turn = torch.isfinite(rotation)
        target = norm_rot(torch.where(self._continuous_turn, rotation, 0.).to(self.dtype))
        active = self.alive & ~self.frozen[:, None]
        snapped = torch.empty_like(active)
        for seat in (0, 1):
            tap = active[:, seat] & fire_now[:, seat]
            self._spawn(tap, seat, immediate=True)
            self.trigger_released[:, seat] |= tap  # release even if the press was rejected
            blocked = self.any_side_hit(self.env_ids, self.tx[:, seat], self.ty[:, seat], target[:, seat])
            snapped[:, seat] = active[:, seat] & self._continuous_turn[:, seat] & ~blocked
            self.trot[:, seat] = torch.where(snapped[:, seat], target[:, seat], self.trot[:, seat])
        return snapped

    def step(self, actions, *, events=None):
        """Advance one frame, returning a bool per newly scored round.

        An optional uint8 [n] output receives the WASM step event flags for parity checks.
        """
        from tkern import frame_enabled, frame_step
        if events is not None and (events.shape != (self.n,) or events.dtype != torch.uint8
                                   or events.device != self.tx.device or not events.is_contiguous()):
            raise ValueError("events must be a contiguous uint8 [n] on the sim device")
        continuous = getattr(self, "_continuous_turn", None)
        self._continuous_turn = None
        if frame_enabled(self):
            return frame_step(self, actions, continuous, events)
        self.frame += 1
        ending = self.alive.sum(1) <= 1
        self.end_count = torch.where(ending & (self.end_count >= 0), self.end_count - 1, self.end_count)
        scored = ending & (self.end_count == FRAMES_FROZEN) & ~self.frozen
        self.frozen |= scored
        survivor = torch.where(self.alive[:, 0], 0, torch.where(self.alive[:, 1], 1, 2))
        self.winner = torch.where(scored, survivor, self.winner)
        active = self.alive & ~self.frozen[:, None]
        pose = self.tank_step(self.env_ids.repeat_interleave(2), self.tx.flatten(), self.ty.flatten(),
                              self.trot.flatten(), actions.flatten() // 2, active.flatten(),
                              continuous_turn=None if continuous is None else continuous.flatten())
        self.tx, self.ty, self.trot, hit, slide = (v.view(self.n, 2) for v in pose)
        self.hit_something = torch.where(active, hit, self.hit_something)
        self.wall_sliding = torch.where(active, slide, self.wall_sliding)
        fire = (actions % 2 == 1) & active
        if events is not None:
            events.copy_(scored.to(torch.uint8) * 64)
        for seat in (0, 1):
            shoot = self._spawn(fire[:, seat], seat)
            if events is not None:
                events |= shoot.to(torch.uint8) * 2
        self.trigger_released |= active & ~fire
        self._bullets(events)
        return scored

    def _careful(self, e, x, y, rot, move, turn_size, dense):
        """The blocked branch of tank_update for a subset of tanks, from their pose before the frame."""
        hit_something = torch.zeros_like(x, dtype=torch.bool)
        wall_sliding = torch.zeros_like(hit_something)
        tangent_axis = torch.zeros_like(x, dtype=torch.long)
        scale = self.scale[e]
        eps = torch.clamp(scale * 1e-9, min=1e-9)
        for _ in range(MOVE_STEPS):
            step_x, step_y, step_rot = x, y, rot
            rot = norm_rot(rot + turn_size)
            hit = self.any_side_hit(e, x, y, rot)
            sx, sy, ok = self.separate(e, x, y, rot, hit, dense)
            wall_sliding |= hit & ok
            stuck = hit & ~ok
            x, y = torch.where(stuck, step_x, sx), torch.where(stuck, step_y, sy)
            rot = torch.where(stuck, step_rot, rot)
            hit_something |= stuck
            rad = (rot - 90.0) * DEG
            dx, dy = torch.cos(rad) * move, torch.sin(rad) * move
            lead = torch.where((move > 0)[:, None], self.probe_hit(e, x + dx, y + dy, rot, self.probes_front)[:, None],
                               self.probe_hit(e, x + dx, y + dy, rot, self.probes_rear)[:, None])[:, 0] & (move != 0)
            # resolve_wall_contact: drop the blocked axis, keep the other with friction.
            x_blocked = (dx.abs() > eps) & self.any_side_hit(e, x + dx, y, rot)
            y_blocked = (dy.abs() > eps) & self.any_side_hit(e, x, y + dy, rot)
            one = x_blocked != y_blocked
            tx = torch.where(x_blocked, torch.zeros_like(dx), dx)
            ty = torch.where(y_blocked, torch.zeros_like(dy), dy)
            normal = torch.where(x_blocked, dx.abs(), dy.abs())
            remaining = torch.hypot(dx, dy)
            usable = one & (torch.hypot(tx, ty) > eps) & (remaining > eps)
            retention = torch.clamp(1.0 - SLIDE_DRAG * normal / torch.clamp(remaining, min=1e-30), SLIDE_MIN, SLIDE_MAX)
            tx, ty = tx * retention, ty * retention
            slid = usable & (torch.hypot(tx, ty) > eps)
            axis = torch.where(slid, torch.where(x_blocked, 2, 1), 0)
            nx = torch.where(lead, torch.where(usable, x + tx, x), x + dx)
            ny = torch.where(lead, torch.where(usable, y + ty, y), y + dy)
            wall_sliding |= lead & (axis != 0)
            hit_something |= lead & (axis == 0)
            tangent_axis = torch.where(lead & (axis != 0), axis, tangent_axis)
            x, y = nx, ny
        # Contact torque, once a frame: turn up to two degrees toward the wall's direction.
        turning = tangent_axis != 0
        heading = torch.where(tangent_axis == 1, 90.0, 0.0).to(rot.dtype)
        first = norm_rot(heading - rot)
        second = norm_rot(norm_rot(heading + 180.0) - rot)
        delta = torch.where(first.abs() <= second.abs(), first, second)
        twist = torch.clamp(delta, -ALIGN_SPEED, ALIGN_SPEED)
        new_rot = norm_rot(rot + twist)
        accept = turning & (twist.abs() >= 1e-9) & ~self.any_side_hit(e, x, y, new_rot)
        rot = torch.where(accept, new_rot, rot)
        return x, y, rot, hit_something, wall_sliding

    def muzzle(self, e, x, y, rot):
        rad = (rot - 90.0) * DEG
        c, s, scale = torch.cos(rad), torch.sin(rad), self.scale[e]
        return (x + c * scale * 4.5 / 16.0, y + s * scale * 4.5 / 16.0,
                c * BULLET_SPEED / BULLET_SUBSTEPS * (scale / 50.0),
                s * BULLET_SPEED / BULLET_SUBSTEPS * (scale / 50.0))

    def _spawn(self, pressed, seat, *, immediate=False):
        shoot = pressed & self.trigger_released[:, seat] & (self.fired[:, seat] < MAX_BULLETS)
        env = self.env_ids
        slot = (~self.b_active).to(torch.int8).argmax(1)
        state = self.muzzle(env, self.tx[:, seat], self.ty[:, seat], self.trot[:, seat])
        self.bullet_depth += shoot.long()
        for field, value in zip((self.bx, self.by, self.bvx, self.bvy, self.b_active, self.b_just,
                                 self.b_bounced, self.b_owner, self.b_life, self.b_id),
                                (*state, True, not immediate, False, seat, BULLET_LIFETIME, self.bullet_depth)):
            field[env, slot] = torch.where(shoot, value, field[env, slot])
        self.fired[:, seat] += shoot.long()
        self.trigger_released[:, seat] &= ~shoot
        return shoot

    def bullet_step(self, env, x, y, vx, vy, bounced, *, count=False):
        """Pure wall-only frame. Last result is a bounce flag, or the substep count if requested."""
        events = torch.zeros_like(bounced, dtype=torch.uint8)
        for _ in range(BULLET_SUBSTEPS):
            px, py = x, y
            x, y = x + vx, y + vy
            probes_x = torch.stack((x, px - vx, px + vx), 1)
            probes_y = torch.stack((y, py + vy, py - vy), 1)
            hits = self.wall_hit(env, probes_x, probes_y)
            hit, on_x, on_y = hits[:, 0], hits[:, 1], hits[:, 2]
            flip_y = hit & ~(on_y & ~on_x)        # y flips unless only the y-inverted probe hit
            flip_x = hit & ~(on_x & ~on_y)        # x flips unless only the x-inverted probe hit
            vx, vy = torch.where(flip_x, -vx, vx), torch.where(flip_y, -vy, vy)
            x, y = torch.where(hit, px + vx, x), torch.where(hit, py + vy, y)
            events += hit
        frame_bounce = events != 0
        return x, y, vx, vy, bounced | frame_bounce, events if count else frame_bounce

    def _bullets(self, events=None):
        moving = self.b_active & ~self.b_just & ~self.frozen[:, None]
        self.b_just = torch.zeros_like(self.b_just)
        fields = self.bx, self.by, self.bvx, self.bvy, self.b_bounced
        updated = self.bullet_step(self.env_ids.repeat_interleave(SLOTS), *(v.flatten() for v in fields))
        self.bx, self.by, self.bvx, self.bvy, self.b_bounced = (
            torch.where(moving, new.view_as(old), old) for new, old in zip(updated, fields))

        # Each seat dies to its oldest colliding bullet. A bullet can kill both
        # seats on the same frame (the Rust seat loop does not break). Thus
        # selecting the first id independently for each seat is exactly the
        # creation-order loop, including how many rounds of ammo it returns.
        seat = torch.arange(2, device=self.device)[None, :, None]
        inside = point_in_shape(self.tx[..., None], self.ty[..., None], self.trot[..., None],
                                self.bx[:, None], self.by[:, None], DISPLAY_SCALE * self.scale[:, None, None])
        dangerous = (self.b_owner[:, None] != seat) | self.b_bounced[:, None]
        hits = moving[:, None] & self.alive[..., None] & dangerous & inside
        first = torch.where(hits, self.b_id[:, None], torch.iinfo(torch.long).max).amin(-1, keepdim=True)
        kills = hits & (self.b_id[:, None] == first)
        self.alive &= ~kills.any(-1)
        removed = kills.any(1)
        self.end_count = torch.where(removed.any(1), FRAMES_BEFORE_END, self.end_count)
        self.b_life -= moving.long()
        expired = moving & (self.b_life <= 0) & ~removed
        if events is not None:
            bounce = (moving & updated[-1].view_as(moving)).any(1)
            events |= (bounce.byte() * 4) | (removed.any(1).byte() * 24) | (expired.any(1).byte() * 32)
        self.fired.scatter_add_(1, self.b_owner, -(kills.sum(1) + expired.long()))
        self.b_active &= ~(removed | expired)

    # ------------------------------------------------------------------ views

    @property
    def path_lengths(self):
        return self.bank.path[self.maze_id]

    @property
    def dead_end_depth(self):
        return self.bank.dead_end[self.maze_id]

    @property
    def open_sides(self):
        return self.bank.open_sides[self.maze_id]

    @property
    def maze_planes(self):
        return self.bank.planes[self.maze_id].to(self.dtype)

    def bullets_in_order(self):
        """Active bullets as the engine lists them (creation order): positions [n, SLOTS, 2] and a mask."""
        order = torch.where(self.b_active, self.b_id, torch.full_like(self.b_id, 1 << 30)).argsort(1)
        pos = torch.stack((self.bx.gather(1, order), self.by.gather(1, order)), -1)
        return pos, self.b_active.gather(1, order)
