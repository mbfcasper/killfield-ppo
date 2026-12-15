"""JAX port of tnet.Network for the pooled presets (root and leaf; no attention teacher).

Parameters are a flat dict keyed by the torch state_dict names, weights in torch layout [out, in], so a torch
checkpoint converts with from_torch() and converts back with to_torch() (kfexport.py and the web bot read the
torch names). The input moments (norms.*) are kept apart from the trained parameters in `stats`: they are
buffers, updated by update_stats(), never by the optimizer.

    cfg = tnet.PRESETS["root"]
    params, stats = init(cfg, key)                       # or from_torch(state_dict)
    out = forward(cfg, params, stats, obs)               # dict as tnet.Network.forward
    logits, critic = act(cfg, params, stats, obs)        # both seats, as tnet.Network.act

obs is a dict with the tobs.Obs fields (jfeat.observe returns one).
"""
import math
import os

# torch (imported by tsim and tobs) would otherwise autoload the torch_tpu backend, which takes the TPU from JAX.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import jax
import jax.numpy as jnp
import numpy as np

import tobs

HEADS = dict(actor=tobs.ACTIONS, critic=1, utility=1, outcome=4, move=tobs.MOVES, fire=1, death=2)
NORM_KEYS = ("pub", "priv", "rel", "glob", "bullets")


def sizes(cfg):
    leaf = cfg.role == "leaf"
    return dict(pub=tobs.LEAF_PUB if leaf else tobs.PUB, priv=tobs.PRIV, rel=tobs.REL, glob=tobs.GLOB,
                bullets=tobs.LEAF_BUL if leaf else tobs.BUL)


def has_stats(cfg):
    return cfg.role == "teacher" or cfg.input_stats


def shapes(cfg):
    """Every trained tensor's name and torch shape, in state_dict order."""
    if cfg.attention_blocks or cfg.role == "teacher":
        raise ValueError("jnet ports the pooled root and leaf networks only")
    s = sizes(cfg)
    w, bw, m = cfg.width, cfg.bullet_width, cfg.maze_width
    out = {}

    def linear(name, i, o):
        out[f"{name}.weight"] = (o, i)
        out[f"{name}.bias"] = (o,)

    if cfg.role != "leaf":
        linear("maze_encoder.stem.linear", 9 * tobs.MAZE_PLANES, m)
        for k in range(3):
            linear(f"maze_encoder.layers.{k}.linear", 9 * m, m)
    linear("bullets.project", s["bullets"], bw)
    linear("bullets.pool", bw, bw)
    linear("seat.0", s["pub"] + m, w)
    for k in range(cfg.seat_blocks):
        linear(f"seat.{k + 2}.a", w, w)
        linear(f"seat.{k + 2}.b", w, w)
    linear("private.0", tobs.PRIV, 32)
    linear("private.2", 32, w)
    out["unknown"] = (w,)
    linear("pair.0", 2 * w + 2 * bw + tobs.REL + tobs.GLOB, w)
    for k in range(cfg.pair_blocks):
        linear(f"pair.{k + 2}.a", w, w)
        linear(f"pair.{k + 2}.b", w, w)
    for name, o in HEADS.items():
        linear(name, w, o)
    return out


def init(cfg, key, dtype=jnp.float32):
    """torch.nn.Linear's default initialisation (uniform +-1/sqrt(fan_in)); unknown starts at zero."""
    params = {}
    for name, shape in shapes(cfg).items():
        key, sub = jax.random.split(key)
        if name == "unknown":
            params[name] = jnp.zeros(shape, dtype)
            continue
        fan_in = shapes(cfg)[name.rsplit(".", 1)[0] + ".weight"][1]
        bound = 1 / math.sqrt(fan_in)
        params[name] = jax.random.uniform(sub, shape, dtype, -bound, bound)
    return params, init_stats(cfg)


def init_stats(cfg):
    if not has_stats(cfg):
        return {}
    return {k: dict(mean=jnp.zeros(v, jnp.float32), var=jnp.ones(v, jnp.float32), count=jnp.zeros((), count_dtype()))
            for k, v in sizes(cfg).items()}


def count_dtype():
    """Row counts in float64 when x64 is on (as tnet), else float32 (spacing 1,024 at 1e10 rows: harmless)."""
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def from_torch(state_dict, cfg, dtype=jnp.float32):
    """(params, stats) from a tnet.Network state_dict (torch tensors or numpy arrays)."""
    def arr(v):
        return np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)

    expected = shapes(cfg)
    params = {}
    for name, shape in expected.items():
        value = arr(state_dict[name])
        if value.shape != shape:
            raise ValueError(f"{name}: shape {value.shape}, expected {shape}")
        params[name] = jnp.asarray(value, dtype)
    stats = {}
    if has_stats(cfg):
        for k in sizes(cfg):
            stats[k] = dict(mean=jnp.asarray(arr(state_dict[f"norms.{k}.mean"]), jnp.float32),
                            var=jnp.asarray(arr(state_dict[f"norms.{k}.var"]), jnp.float32),
                            count=jnp.asarray(arr(state_dict[f"norms.{k}.count"]), count_dtype()))
    extra = set(state_dict) - set(expected) - {f"norms.{k}.{f}" for k in stats for f in ("mean", "var", "count")}
    if extra:
        raise ValueError(f"unexpected tensors {sorted(extra)[:8]}")
    return params, stats


def to_torch(params, stats):
    """A tnet.Network state_dict (float32 torch tensors; count in float64)."""
    import torch
    out = {k: torch.from_numpy(np.asarray(v, np.float32).copy()) for k, v in params.items()}
    for k, s in stats.items():
        out[f"norms.{k}.mean"] = torch.from_numpy(np.asarray(s["mean"], np.float32).copy())
        out[f"norms.{k}.var"] = torch.from_numpy(np.asarray(s["var"], np.float32).copy())
        out[f"norms.{k}.count"] = torch.from_numpy(np.asarray(s["count"], np.float64).copy())
    return out


# ---------------------------------------------------------------- layers

def linear(params, name, x):
    w = params[f"{name}.weight"]
    return jnp.dot(x.astype(w.dtype), w.T) + params[f"{name}.bias"]


def _block(wa, ba, wb, bb, x):
    h = jax.nn.relu(jnp.dot(x.astype(wa.dtype), wa.T) + ba)
    return x + jnp.dot(h, wb.T) + bb


_block_remat = jax.checkpoint(_block)


def blocks(params, prefix, count, x, remat=False):
    """Residual blocks x + b(relu(a(x))). remat recomputes each block in the backward pass (training memory)."""
    fn = _block_remat if remat else _block
    for k in range(count):
        a, b = f"{prefix}.{k + 2}.a", f"{prefix}.{k + 2}.b"
        x = fn(params[f"{a}.weight"], params[f"{a}.bias"], params[f"{b}.weight"], params[f"{b}.bias"], x)
    return x


def normalize(stats, key, x):
    if key not in stats:
        return x
    s = stats[key]
    return (x - s["mean"]) * jax.lax.rsqrt(jnp.maximum(s["var"], 1e-4))


def maze_conv(params, name, x, dilation):
    """tnet.MazeConv on NHWC maps: the affine over (dy, dx, channel) neighbours as a dilated 3x3 convolution."""
    w = params[f"{name}.weight"]                                  # [out, 9 * in]
    kernel = w.reshape(w.shape[0], 3, 3, -1).transpose(1, 2, 3, 0)  # HWIO
    y = jax.lax.conv_general_dilated(x.astype(w.dtype), kernel, (1, 1), ((dilation, dilation),) * 2,
                                     rhs_dilation=(dilation, dilation),
                                     dimension_numbers=("NHWC", "HWIO", "NHWC"))
    return y + params[f"{name}.bias"]


def maze_maps(params, planes):
    """[n, MAZE_PLANES, MAX_H, MAX_W] -> [n, CELLS, maze_width], cell index x * MAX_H + y."""
    x = jax.nn.relu(maze_conv(params, "maze_encoder.stem.linear", planes.transpose(0, 2, 3, 1), 1))
    for k, d in enumerate((1, 2, 4)):
        x = jax.nn.relu(x + maze_conv(params, f"maze_encoder.layers.{k}.linear", x, d))
    return x.transpose(0, 2, 1, 3).reshape(x.shape[0], tobs.CELLS, -1)


def maze_cells(params, obs, maps=None):
    """Each seat's cell features [n, 2, maze_width]. Pass maps [n, CELLS, m] to reuse an encoding."""
    if maps is None:
        maps = maze_maps(params, obs["maze"])
    return jnp.take_along_axis(maps, obs["cell"][..., None].astype(jnp.int32), 1)


def bullet_code(params, bullets, mask):
    tokens = linear(params, "bullets.project", jnp.where(mask[..., None], bullets, 0))
    tokens = jnp.where(mask[..., None], jax.nn.relu(linear(params, "bullets.pool", jax.nn.relu(tokens))), 0)
    mean = tokens.sum(-2) / jnp.maximum(mask.sum(-1, keepdims=True), 1).astype(tokens.dtype)
    return jnp.concatenate((mean, tokens.max(-2)), -1)


# ---------------------------------------------------------------- network

def features(cfg, params, stats, obs, cells=None, observer=None, remat=False):
    """(h, z, shared) as tnet.Network.features. observer [n] selects one seat per environment."""
    s = sizes(cfg)
    if cells is None:
        cells = maze_cells(params, obs)
    pub = normalize(stats, "pub", obs["pub"][..., :s["pub"]])
    z = blocks(params, "seat", cfg.seat_blocks,
               jax.nn.relu(linear(params, "seat.0", jnp.concatenate((pub, cells.astype(pub.dtype)), -1))), remat)
    n = z.shape[0]

    def select(x):
        if observer is None:
            return x
        return x[jnp.arange(n), observer][:, None]

    bullets = normalize(stats, "bullets", select(obs["bullets"])[..., :s["bullets"]])
    b = bullet_code(params, bullets, select(obs["bullet_mask"]))
    other = select(jnp.flip(z, 1)) + params["unknown"]
    z = select(z)
    glob = normalize(stats, "glob", obs["glob"])[:, None]
    shared = jnp.concatenate((other, b, normalize(stats, "rel", select(obs["rel"])),
                              jnp.broadcast_to(glob, (n, z.shape[1], glob.shape[-1]))), -1)
    focal = z + linear(params, "private.2", jax.nn.relu(linear(params, "private.0",
                                                                normalize(stats, "priv", select(obs["priv"])))))
    h = pair(cfg, params, jnp.concatenate((focal, shared), -1), remat)
    return h, z, shared


def pair(cfg, params, x, remat=False):
    return blocks(params, "pair", cfg.pair_blocks, jax.nn.relu(linear(params, "pair.0", x)), remat)


def act(cfg, params, stats, obs, cells=None, observer=None):
    h, _, _ = features(cfg, params, stats, obs, cells, observer)
    return linear(params, "actor", h), linear(params, "critic", h)[..., 0]


def forward(cfg, params, stats, obs, cells=None, outcome=None, remat=False):
    """All heads, as tnet.Network.forward.

    outcome="public" reads the outcome head from the public pair trunk (the one the utility uses) and makes it
    consistent between the seats: seat i's win is seat j's loss, double KO and undecided are shared. tnet reads it
    from the private trunk h ("private"). None: the configuration's outcome_head, as tnet.
    """
    outcome = outcome or getattr(cfg, "outcome_head", "private")
    h, z, shared = features(cfg, params, stats, obs, cells, remat=remat)
    public = pair(cfg, params, jnp.concatenate((z + params["unknown"], shared), -1), remat)
    # tnet keeps the utility in float32 (outside autocast), as do the search values derived from it.
    u = linear(params, "utility", public)[..., 0].astype(jnp.float32)
    if outcome == "public":
        o = linear(params, "outcome", public)
        o = 0.5 * (o + jnp.flip(o, 1)[..., jnp.array([1, 0, 2, 3])])
    elif outcome == "private":
        o = linear(params, "outcome", h)
    else:
        raise ValueError(f"outcome head {outcome!r}")
    return dict(logits=linear(params, "actor", h), critic=linear(params, "critic", h)[..., 0], u=u,
                v=jnp.tanh((u - jnp.flip(u, 1)) * 0.5), outcome=o,
                move=linear(params, "move", h), fire=linear(params, "fire", h)[..., 0],
                death=linear(params, "death", h))


# ---------------------------------------------------------------- input statistics

def moments_rows(cfg, obs, learner=None):
    """Per input group: (rows, weight) for update_stats. learner [n, 2] marks the live learner seats."""
    s = sizes(cfg)
    out = {}
    for k in NORM_KEYS:
        x = obs[k][..., :s[k]] if k in ("pub", "bullets") else obs[k]
        if k == "bullets":
            weight = obs["bullet_mask"] if learner is None else obs["bullet_mask"] & learner[..., None]
        elif learner is None:
            weight = jnp.ones(x.shape[:-1], bool)
        elif k in ("priv", "rel"):
            weight = learner
        elif k == "glob":
            weight = learner.any(1)
        else:   # pub: both subjects' public features are inputs
            weight = jnp.broadcast_to(learner.any(1)[:, None], x.shape[:-1])
        out[k] = (x.reshape(-1, x.shape[-1]), weight.reshape(-1))
    return out


def update_stats(stats, rows):
    """tnet.Moments.update with masked rows: parallel population mean and variance."""
    new = {}
    for k, s in stats.items():
        x, wt = rows[k]
        wt = wt.astype(x.dtype)
        c = wt.sum()
        mean = (x * wt[:, None]).sum(0) / jnp.maximum(c, 1)
        var = (jnp.square(x - mean) * wt[:, None]).sum(0) / jnp.maximum(c, 1)
        count = s["count"] + c.astype(s["count"].dtype)
        # As tnet.Moments: the fraction is rounded to the statistics' dtype.
        fraction = jnp.where(count > 0, c.astype(count.dtype) / jnp.maximum(count, 1), 0).astype(s["mean"].dtype)
        delta = mean - s["mean"]
        v = s["var"] + (var - s["var"]) * fraction + jnp.square(delta) * fraction * (1 - fraction)
        m = s["mean"] + delta * fraction
        keep = c > 0
        new[k] = dict(mean=jnp.where(keep, m, s["mean"]), var=jnp.where(keep, v, s["var"]),
                      count=jnp.where(keep, count, s["count"]))
    return new


def parameter_count(params):
    return sum(int(np.prod(v.shape)) for v in params.values())
