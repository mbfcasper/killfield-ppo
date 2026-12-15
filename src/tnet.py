"""Killfield two-seat networks. All seat-indexed outputs use [environment, observer, ...].

Pass a MazeCache in inference, scoped to one maze bank and one version of the
weights. Omit it when training. A leaf takes maze_cells=root.maze_cells(obs, cache).
Only the final conversion from public utilities to search values uses tanh.
"""
import argparse
import os
from copy import deepcopy
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import tobs


@dataclass(frozen=True)
class NetConfig:
    role: str
    width: int
    seat_blocks: int
    pair_blocks: int
    bullet_width: int
    maze_width: int
    attention_blocks: int = 0
    # False by default so configurations from earlier checkpoints still load.
    input_stats: bool = False
    # "private": the outcome head reads the private trunk h (every network before R2.9). "public": it reads the
    # public pair trunk, as the utility does, and is made consistent between the seats (seat i's win is seat j's
    # loss; double KO and undecided are shared), so a search can value double KOs and stalls (plan-v4).
    outcome_head: str = "private"
    # A pooled root's residual blocks can read their input through a LayerNorm mixed in by a learned scalar gate,
    # h = x + g (LN(x) - x) with g = 0 at first (T0.2 on, the user 2026-11-25): a network given it by
    # src/widen.py --gated-norm computes exactly what it did, and PPO decides how much normalisation to use.
    # Teachers ("teacher" role) have a plain pre-LayerNorm instead; integer export (src/tquant.py) has neither.
    gated_norm: bool = False
    contract_version: int = tobs.VERSION

    @property
    def bullet_mode(self):
        return "attn" if self.attention_blocks else "pool"


def checkpoint_config(data):
    """Resolve the observation contract of a floating checkpoint, including legacy v2 configs."""
    options = dict(data["config"])
    version = data.get("contract_version", options.get("contract_version", tobs.VERSION))
    if options.setdefault("contract_version", version) != version:
        raise ValueError("checkpoint and network observation contracts disagree")
    tobs.widths(version)
    return NetConfig(**options)


PRESETS = {
    "root_12m": NetConfig("root", 768, 5, 4, 128, 64, input_stats=True),
    "root": NetConfig("root", 1088, 5, 4, 128, 64, input_stats=True),
    "root_48m": NetConfig("root", 1536, 5, 4, 128, 64, input_stats=True),
    # Teacher grown from a 24M root by src/widen.py (width x2, one more block in each stack): 115M parameters.
    "root_115m": NetConfig("root", 2176, 6, 5, 128, 64, input_stats=True),
    "root_115m_ln": NetConfig("root", 2176, 6, 5, 128, 64, input_stats=True, gated_norm=True),
    "leaf_0p1m": NetConfig("leaf", 112, 1, 1, 24, 64),
    "leaf_0p2m": NetConfig("leaf", 160, 1, 1, 32, 64),
    "leaf": NetConfig("leaf", 272, 1, 1, 32, 64),
    "leaf_2m": NetConfig("leaf", 560, 1, 1, 64, 64),
    "teacher_attn": NetConfig("teacher", 768, 5, 4, 128, 32, 3),
    "smoke": NetConfig("root", 32, 1, 1, 16, 8, input_stats=True),
}

# Analytic MACs per joint decision (two seats, all ten bullet slots, hot maze).
# Counts include attention QK/AV, exclude bias, normalization and reductions.
#             parameters      act()     all heads    extra per distinct cold maze
# root_12m    12,370,820   24,788,864   37,032,320   13,685,760
# root        24,432,900   48,888,064   73,196,160   13,685,760
# root_48m    48,201,092   96,389,504  144,469,376   13,685,760
# leaf_0p1m      104,524      218,336      337,280            0
# leaf           518,228    1,047,360    1,693,088            0
# leaf_2m      2,072,148    4,202,304    6,893,664            0
# teacher_attn 12,576,964   33,911,168   45,958,016    3,525,120


def preset(name, *, leaf_width=None, leaf_depth=None):
    """Build a serializable configuration, including custom search leaves."""
    cfg = PRESETS[name]
    if leaf_width is None and leaf_depth is None:
        return cfg
    if cfg.role != "leaf":
        raise ValueError("Leaf width and depth require a leaf preset")
    if leaf_width is not None:
        if leaf_width < 1:
            raise ValueError("Leaf width must be positive")
        cfg = replace(cfg, width=leaf_width)
    if leaf_depth is not None:
        if leaf_depth < 0:
            raise ValueError("Leaf depth must be nonnegative")
        cfg = replace(cfg, seat_blocks=leaf_depth, pair_blocks=leaf_depth)
    return cfg


class Moments(nn.Module):
    """Parallel population variance. Collection and installation are explicit."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("var", torch.ones(width))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, rows):
        rows = rows.reshape(-1, rows.shape[-1]).float()
        if not len(rows):
            return
        var, mean = torch.var_mean(rows, dim=0, unbiased=False)
        delta = mean - self.mean
        self.count.add_(len(rows))
        fraction = (len(rows) / self.count).float()
        self.var.lerp_(var, fraction).add_(delta.square() * fraction * (1 - fraction))
        self.mean.lerp_(mean, fraction)

    def forward(self, x):
        return (x - self.mean) * torch.rsqrt(self.var.clamp_min(1e-4))


class Block(nn.Module):
    def __init__(self, width, teacher, gated=False, *, hidden=None):
        super().__init__()
        self.norm = nn.LayerNorm(width) if teacher or gated else None
        # gated (pooled roots, NetConfig.gated_norm): h = x + gate (LN(x) - x), the gate starting at zero.
        self.gate = nn.Parameter(torch.zeros(())) if gated and not teacher else None
        self.a = nn.Linear(width, width if hidden is None else hidden)
        self.b = nn.Linear(width if hidden is None else hidden, width)

    def forward(self, x):
        h = x
        if self.norm is not None:
            h = self.norm(x)
            if self.gate is not None:
                h = x + self.gate * (h - x)
        return x + self.b(F.relu(self.a(h)))


class MazeConv(nn.Module):
    """Shared 3x3 convolution expressed as fixed routing and one affine per cell.

    The same layout exports as nine fixed neighbor offsets for integer inference.
    """

    def __init__(self, inputs, outputs, dilation):
        super().__init__()
        self.dilation = dilation
        self.linear = nn.Linear(9 * inputs, outputs)

    def forward(self, x):
        h, w = x.shape[1:3]
        d = self.dilation
        padded = F.pad(x, (0, 0, d, d, d, d))
        neighbors = [padded[:, y:y+h, x0:x0+w] for y in (0, d, 2*d)
                     for x0 in (0, d, 2*d)]
        return self.linear(torch.cat(neighbors, -1))


class MazeEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = MazeConv(tobs.MAZE_PLANES, width, 1)
        self.layers = nn.ModuleList(MazeConv(width, width, d) for d in (1, 2, 4))

    def convolution_maps(self, planes):
        """CUDA training path. Return NCHW maps using the existing affine parameters."""
        x = planes.contiguous(memory_format=torch.channels_last)
        for index, layer in enumerate((self.stem, *self.layers)):
            linear = layer.linear
            # MazeConv concatenates neighbors in (dy, dx, channel) order.
            kernel = linear.weight.view(linear.out_features, 3, 3, -1).permute(0, 3, 1, 2)
            branch = F.conv2d(x, kernel, linear.bias, padding=layer.dilation, dilation=layer.dilation)
            x = F.relu(branch if index == 0 else x + branch)
        return x

    def training_cells(self, planes, keys, inverse, cell):
        # cuDNN saves convolution inputs for backward, without the ninefold
        # neighborhood tensor. Bound individual convolution workspaces by chunk.
        parts = [self.convolution_maps(planes.index_select(0, k)) for k in keys.split(1024)]
        maps = parts[0] if len(parts) == 1 else torch.cat(parts)
        return maps.permute(0, 2, 3, 1)[inverse[:, None], cell % tobs.MAX_H, cell // tobs.MAX_H]

    def forward(self, planes):
        x = F.relu(self.stem(planes.permute(0, 2, 3, 1)))
        for layer in self.layers:
            x = F.relu(x + layer(x))
        # Contract cell index is x * MAX_H + y.
        return x.transpose(1, 2).flatten(1, 2)


class BankObservation(tobs.Obs):
    """A frame owns its IDs. Slices and simulation shards share immutable planes."""

    @property
    def maze(self):
        # Dense compatibility view for callers outside the rollout fast path.
        return self.bank_planes[self.maze_id]

    @maze.setter
    def maze(self, bank_planes):
        self.bank_planes = bank_planes


def unique_rows(ids):
    keys, inv = ids.unique(sorted=True, return_inverse=True)
    rows = torch.empty_like(keys)
    rows.scatter_reduce_(0, inv, torch.arange(len(ids), device=ids.device),
                         reduce="amin", include_self=False)
    return keys, rows, inv


def encode_maps(encoder, planes, rows):
    """Limit the nine-neighbor expansion, including its saved backward activations."""
    if len(rows) <= 1024:
        return encoder(planes[rows])
    maps = []
    for part in rows.split(1024):
        x = planes[part]
        if torch.is_grad_enabled():
            maps.append(checkpoint(encoder, x, use_reentrant=False, preserve_rng_state=False))
        else:
            maps.append(encoder(x))
    return torch.cat(maps)


def maze_rows(obs):
    if isinstance(obs, BankObservation):
        keys, inv = obs.maze_id.unique(sorted=True, return_inverse=True)
        return obs.bank_planes, keys, keys, inv
    keys, rows, inv = unique_rows(obs.maze_id)
    return obs.maze, keys, rows, inv


class MazeCache:
    """Sorted bank IDs. A bounded cache can still serve a batch larger than itself."""

    def __init__(self, capacity=None, *, device_lookup=False):
        self.capacity = capacity
        self.device_lookup = device_lookup
        self.keys = self.maps = None

    @torch.no_grad()
    def lookup(self, encoder, obs):
        if self.device_lookup:
            return self.fixed_lookup(encoder, obs)
        planes, keys, rows, inv = maze_rows(obs)
        if self.keys is None:
            stored, maps = keys, encode_maps(encoder, planes, rows)
        else:
            pos = torch.searchsorted(self.keys, keys).clamp_max(len(self.keys) - 1)
            missing = (self.keys[pos] != keys).nonzero().flatten()
            if not missing.numel():
                return self.maps, pos[inv]
            fresh = encode_maps(encoder, planes, rows[missing])
            if self.capacity is not None and len(self.keys) + len(missing) > self.capacity:
                # Keep this call's working set. Fill hits from the previous generation.
                maps = self.maps[pos]
                maps[missing] = fresh
                stored = keys
            else:
                stored, order = torch.cat((self.keys, keys[missing])).sort()
                maps = torch.cat((self.maps, fresh))[order]

        if self.capacity is None or len(stored) <= self.capacity:
            self.keys, self.maps = stored, maps
        else:
            self.keys = stored[:self.capacity].clone()
            self.maps = maps[:self.capacity].clone()
        return maps, torch.searchsorted(stored, keys)[inv]

    def fixed_lookup(self, encoder, obs):
        """Pin all hits, then put each distinct miss in an unpinned slot."""
        ids = obs.maze_id
        n = len(ids)
        capacity = self.capacity
        if n > capacity:
            raise ValueError("fixed lookup needs a cache at least as large as its forward batch")
        if self.keys is None or len(self.keys) <= capacity:
            # Keep speculative writes disjoint from one another and all cache hits.
            # A dense startup fill has sorted keys and no spare slots. Preserve
            # those exact encodings when switching to device-side replacement.
            keys, maps = self.keys, self.maps
            self.keys = ids.new_full((capacity + min(capacity, 256),), -1)
            if keys is not None:
                self.keys[:len(keys)] = keys
                self.maps = maps.new_empty((len(self.keys), *maps.shape[1:]))
                self.maps[:len(keys)] = maps
        keys, order = self.keys[:capacity].sort()
        wanted, rows = ids.sort()
        pos = order[torch.searchsorted(keys, wanted).clamp_max(capacity - 1)]
        hit = self.keys[pos] == wanted
        first = ~hit
        first[1:] &= wanted[1:] != wanted[:-1]
        rank = first.long().cumsum(0) - 1
        count = AsyncCounts(rank[-1:] + 1)
        pinned = ids.new_zeros(capacity + 1)
        pinned.scatter_(0, torch.where(hit, pos, capacity), 1)
        free = pinned[:capacity].argsort()
        # Keep new keys in rank order, including when a whole cold batch misses.
        fresh = first.long().argsort(descending=True, stable=True)
        dest = free[rank.clamp_min(0)]
        inverse = torch.empty_like(ids)
        inverse[rows] = torch.where(hit, pos, dest)
        start = 0
        while start < n:
            stop = count.get(0, n)
            if start >= stop:
                break
            # Speculate a small first page while the count travels to the CPU.
            size = min(32 if start == 0 else 256, stop - start)
            index = torch.arange(start, start + size, device=ids.device)
            src = fresh[index]
            slot = torch.where(first[src], free[index], capacity + index - start)
            maps = encoder(obs.bank_planes[wanted[src]] if isinstance(obs, BankObservation) else obs.maze[rows[src]])
            if self.maps is None:
                self.maps = maps.new_empty((len(self.keys), *maps.shape[1:]))
            self.maps[slot] = maps
            self.keys[slot] = wanted[src]
            start += size
        return self.maps, inverse


class AsyncCounts:
    """A scheduling hint. Never read pinned memory until its CUDA event is complete."""

    def __init__(self, counts):
        self.host = torch.empty_like(counts, device="cpu", pin_memory=True)
        self.host.copy_(counts, non_blocking=True)
        self.event = torch.cuda.Event()
        self.event.record(torch.cuda.current_stream(counts.device))
        self.values = None

    def get(self, index, upper):
        if self.values is None and self.event.query():
            self.values = self.host.tolist()
        return upper if self.values is None else self.values[index]


class BulletEncoder(nn.Module):
    def __init__(self, cfg, pub, bul):
        super().__init__()
        w = cfg.bullet_width
        self.project = nn.Linear(bul, w)
        if cfg.bullet_mode == "attn":
            self.tank = nn.Linear(pub, w)
            self.roles = nn.Parameter(torch.randn(2, w) * 0.02)
            self.blocks = nn.ModuleList(
                nn.TransformerEncoderLayer(w, 4, 2*w, dropout=0., batch_first=True,
                                           norm_first=True)
                for _ in range(cfg.attention_blocks))
        else:
            self.pool = nn.Linear(w, w)

    def forward(self, bullets, mask, pub, other_pub):
        # Mask before projection too, so padding never influences a token.
        tokens = self.project(bullets.masked_fill(~mask[..., None], 0))
        if hasattr(self, "pool"):
            tokens = F.relu(self.pool(F.relu(tokens))).masked_fill(~mask[..., None], 0)
            mean = tokens.sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1)
            return torch.cat((mean, tokens.amax(-2)), -1)
        # Project each subject just once in a joint decision.
        if pub.size(1) == 2:
            tanks = self.tank(pub)
            pair = torch.stack((tanks, tanks.flip((1,))), 2)
        else:
            pair = self.tank(torch.stack((pub, other_pub), 2))
        pair = pair + self.roles
        tokens = torch.cat((pair, tokens), 2).flatten(0, 1)
        padding = F.pad(~mask.flatten(0, 1), (2, 0), value=False)
        for block in self.blocks:
            tokens = block(tokens, src_key_padding_mask=padding)
        return tokens[:, 0].reshape(*pub.shape[:2], -1)


class Network(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = c = config
        teacher = c.role == "teacher"
        leaf = c.role == "leaf"
        self.pub, self.rel = tobs.widths(c.contract_version, leaf=leaf)
        self.bul = tobs.LEAF_BUL if leaf else tobs.BUL
        self.maze_encoder = None if leaf else MazeEncoder(c.maze_width)
        sizes = dict(pub=self.pub, priv=tobs.PRIV, rel=self.rel, glob=tobs.GLOB,
                     bullets=self.bul)
        self.norms = nn.ModuleDict({k: Moments(v) for k, v in sizes.items()}
                                   if teacher or c.input_stats else {})
        self.bullets = BulletEncoder(c, self.pub, self.bul)
        w = c.width
        self.seat = nn.Sequential(nn.Linear(self.pub + c.maze_width, w), nn.ReLU(),
                                  *(Block(w, teacher, c.gated_norm) for _ in range(c.seat_blocks)))
        self.private = nn.Sequential(nn.Linear(tobs.PRIV, 32), nn.ReLU(), nn.Linear(32, w))
        self.unknown = nn.Parameter(torch.zeros(w))
        b = c.bullet_width * (1 if c.bullet_mode == "attn" else 2)
        self.pair = nn.Sequential(nn.Linear(2*w + b + self.rel + tobs.GLOB, w), nn.ReLU(),
                                  *(Block(w, teacher, c.gated_norm) for _ in range(c.pair_blocks)))
        self.actor = nn.Linear(w, tobs.ACTIONS)
        self.critic = nn.Linear(w, 1)
        self.utility = nn.Linear(w, 1)
        self.outcome = nn.Linear(w, 4)
        self.move = nn.Linear(w, tobs.MOVES)
        self.fire = nn.Linear(w, 1)
        self.death = nn.Linear(w, 2)

    @torch.no_grad()
    def update_stats(self, obs, learner=None, *, moments=None):
        """learner is the live learner mask; both subjects' public features are inputs."""
        for k, norm in (self.norms if moments is None else moments).items():
            x = getattr(obs, k)
            if k in ("pub", "rel") and self.config.contract_version == tobs.TOPO_VERSION:
                x = self.input_columns(x, k)
            if k == "bullets":
                x = x[obs.bullet_mask if learner is None else obs.bullet_mask & learner[..., None]]
            elif learner is not None:
                if k in ("priv", "rel"):
                    x = x[learner]
                else:
                    x = x[learner.any(1)]
            norm.update(x[..., :norm.mean.numel()])

    def normalize(self, key, x):
        return self.norms[key](x) if key in self.norms else x

    def input_columns(self, x, block):
        return tobs.network_columns(x, block, self.config.contract_version, self.config.role == "leaf")

    @torch.no_grad()
    def folded_for_export(self):
        """Independent eval copy taking raw contract inputs. Load EMA first if desired."""
        if self.config.role == "teacher" or self.config.attention_blocks:
            raise ValueError("Integer export requires a pooled root or leaf")
        model = deepcopy(self).eval()
        if not model.norms:
            return model

        def fold(key, linear, offset=0):
            norm = model.norms[key]
            columns = linear.weight[:, offset:offset + norm.mean.numel()]
            # W ((x - mean) * scale) + b = W' x + (b - W' mean).
            # Compute once in double before rounding the export coefficients.
            scaled = columns.double() * norm.var.clamp_min(1e-4).rsqrt().double()
            linear.bias.copy_(linear.bias.double() - scaled @ norm.mean.double())
            columns.copy_(scaled)

        fold("pub", model.seat[0])
        fold("priv", model.private[0])
        fold("bullets", model.bullets.project)
        pair = model.pair[0]
        fold("rel", pair, pair.in_features - self.rel - tobs.GLOB)
        fold("glob", pair, pair.in_features - tobs.GLOB)
        model.norms = nn.ModuleDict()
        model.config = replace(model.config, input_stats=False)
        return model

    def maze_cells(self, obs, cache=None):
        if self.maze_encoder is None:
            raise ValueError("Leaf needs the root's cached maze cell features")
        if cache is None:
            planes, _, rows, inv = maze_rows(obs)
            maps = encode_maps(self.maze_encoder, planes, rows)
        else:
            if torch.is_grad_enabled():
                raise ValueError("Cached maze encodings are inference-only")
            maps, inv = cache.lookup(self.maze_encoder, obs)
        return maps[inv[:, None], obs.cell]

    def features(self, obs, cache=None, maze_cells=None, observer=None, *, seat_stack=None, pair_stack=None):
        if maze_cells is None:
            maze_cells = self.maze_cells(obs, cache)
        pub = self.normalize("pub", self.input_columns(obs.pub, "pub"))
        seat = self.seat if seat_stack is None else seat_stack
        pair = self.pair if pair_stack is None else pair_stack
        z = seat(torch.cat((pub, maze_cells), -1))
        def select(x):
            if observer is None:
                return x
            return x[torch.arange(len(x), device=x.device), observer][:, None]

        bullets = self.normalize("bullets", select(obs.bullets)[..., :self.bul])
        b = self.bullets(bullets, select(obs.bullet_mask), select(pub), select(pub.flip((1,))))
        other = select(z.flip((1,))) + self.unknown
        z = select(z)
        shared = torch.cat((other, b, self.normalize("rel", self.input_columns(select(obs.rel), "rel")),
                            self.normalize("glob", obs.glob)[:, None].expand(-1, z.size(1), -1)), -1)
        focal = z + self.private(self.normalize("priv", select(obs.priv)))
        h = pair(torch.cat((focal, shared), -1))
        return h, z, shared

    def act(self, obs, cache=None, maze_cells=None, observer=None):
        h, _, _ = self.features(obs, cache, maze_cells, observer)
        return self.actor(h), self.critic(h).squeeze(-1)

    def public_trunk(self, z, shared, *, pair_stack=None):
        # Opposite search values with strict seat privacy require comparable
        # utilities on the same public information. Reuse the trunk weights.
        pair = self.pair if pair_stack is None else pair_stack
        return pair(torch.cat((z + self.unknown, shared), -1))

    def heads(self, h, public):
        """Every head from the private trunk h and the public trunk (training can freeze both and fit these)."""
        clean = os.environ.get("KF_OUTCOME_CLEAN") == "1"
        if clean:
            public = public.detach()
        with torch.autocast(public.device.type, enabled=False):
            u = self.utility(public.to(self.utility.weight.dtype)).squeeze(-1).float()
        if self.config.outcome_head == "public":
            outcome = symmetric_outcome(self.outcome(public))
        else:
            outcome = self.outcome(h.detach() if clean else h)
        return dict(logits=self.actor(h), critic=self.critic(h).squeeze(-1), u=u,
                    v=torch.tanh((u - u.flip((1,))) * 0.5), outcome=outcome,
                    move=self.move(h), fire=self.fire(h).squeeze(-1), death=self.death(h))

    def forward(self, obs, cache=None, maze_cells=None):
        h, z, shared = self.features(obs, cache, maze_cells)
        return self.heads(h, self.public_trunk(z, shared))


OUTCOME_SWAP = (1, 0, 2, 3)     # win and loss exchange between the seats; double KO and undecided stay


def symmetric_outcome(logits):
    """Outcome logits [n, 2, 4] made consistent between the seats: average each seat's with the other seat's,
    win and loss exchanged."""
    return 0.5 * (logits + logits.flip((1,))[..., list(OUTCOME_SWAP)])


@torch.no_grad()
def update_ema(ema, policy, decay=0.95, *, foreach=True):
    targets, sources = list(ema.parameters()), list(policy.parameters())
    if hasattr(policy, "opponent_critic"):
        sources = [p for name, p in policy.named_parameters() if not name.startswith("opponent_critic.")]
    if foreach and targets[0].is_cuda:
        torch._foreach_lerp_(targets, sources, 1 - decay)
    else:
        for target, source in zip(targets, sources, strict=True):
            target.lerp_(source, 1 - decay)
    # Moments describe observed inputs and are already time-aggregated.
    for target, source in zip(ema.buffers(), policy.buffers(), strict=True):
        target.copy_(source)


def parameter_counts():
    return {name: sum(p.numel() for p in Network(cfg).parameters())
            for name, cfg in PRESETS.items()}


def decision_macs(cfg):
    """Dense MACs for act(), forward(), and one additional cold maze."""
    leaf = cfg.role == "leaf"
    pub, rel = tobs.widths(cfg.contract_version, leaf=leaf)
    bul = tobs.LEAF_BUL if leaf else tobs.BUL
    w, b, m = cfg.width, cfg.bullet_width, cfg.maze_width
    slots = tobs.SLOTS
    bullet = slots * bul * b
    if cfg.attention_blocks:
        tokens = slots + 2
        bullet += pub * b + cfg.attention_blocks * (
            8 * tokens * b * b + 2 * tokens * tokens * b)
        bullet_code = b
    else:
        bullet += slots * b * b
        bullet_code = 2 * b
    seat = (pub + m) * w + cfg.seat_blocks * 2 * w * w
    common = seat + tobs.PRIV * 32 + 32 * w + bullet
    pair = (2*w + bullet_code + rel + tobs.GLOB) * w + cfg.pair_blocks * 2*w*w
    act = 2 * (common + pair + w * (tobs.ACTIONS + 1))
    heads = tobs.ACTIONS + 1 + 1 + 4 + tobs.MOVES + 1 + 2
    full = 2 * (common + 2*pair + w*heads)
    cold = 0 if leaf else tobs.CELLS * 9 * (tobs.MAZE_PLANES*m + 3*m*m)
    return act, full, cold


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", choices=PRESETS)
    parser.add_argument("--leaf-width", type=int)
    parser.add_argument("--leaf-depth", type=int,
                        help="Residual blocks in each of the seat and pair stacks")
    args = parser.parse_args()
    names = [args.net] if args.net else list(PRESETS)
    if args.net is None and (args.leaf_width is not None or args.leaf_depth is not None):
        names = ["leaf"]
    for name in names:
        try:
            cfg = preset(name, leaf_width=args.leaf_width, leaf_depth=args.leaf_depth)
        except ValueError as exc:
            parser.error(str(exc))
        count = sum(p.numel() for p in Network(cfg).parameters())
        act, full, cold = decision_macs(cfg)
        print(f"{name:12s} {count:,} parameters, {act:,} policy+critic MACs, "
              f"{full:,} all-head MACs, {cold:,} cold-maze MACs")


# ValueModel              r1234 params / MACs     r12345 params / MACs
# leaf_v2_0p2m               218,379 / 496,256       219,915 / 499,328
# leaf_v2_0p1m               122,907 / 275,744       124,251 / 278,432
# Includes all value heads and attention-weighted sums, ten slots per seat.
# The small pair blocks have width 128 with an 80-wide inner projection.
# Public-only ValueModel presets (seat, bullet, pair widths). The PPO Network
# factory has a separate contract with actor, private and maze branches.
LEAF_VALUE_PRESETS = {"leaf_v2_0p2m": (112, 48, 160), "leaf_v2_0p1m": (96, 32, 128)}


class ConditionedBulletPool(nn.Module):
    def __init__(self, pub, bul, width):
        super().__init__()
        self.context = nn.Linear(pub, 16)
        self.project = nn.Linear(bul, width)
        self.pool = nn.Linear(width, width)
        self.score = nn.Linear(width, 2)

    def forward(self, bullets, mask, pub, other_pub):
        context = F.pad(self.context(pub), (0, self.project.out_features - 16))
        hidden = F.relu(self.project(bullets) + context.unsqueeze(-2))
        tokens = F.relu(self.pool(hidden)).masked_fill(~mask[..., None], 0)
        logits = self.score(tokens).float().masked_fill(~mask[..., None], -1e9)
        weights = logits.softmax(dim=-2).to(tokens.dtype)
        attended = weights.transpose(-2, -1) @ tokens
        return torch.cat((attended.flatten(-2), tokens.amax(-2)), -1)
