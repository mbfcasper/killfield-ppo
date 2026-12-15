"""Killfield pooled QAT and integer ABI v1. All dimensions use tobs contract v1.

Little endian, no alignment, row-major, no pickle. In wire order:
1. Eight bytes b'KFQPOOL\\0', u16 format version=1, u16 observation version=1.
2. Seven u16: role (0 root, 1 leaf), width, seat_blocks, pair_blocks,
   bullet_width, maze_width, input_stats flag. Attention is always absent.
3. 32 bytes: zero for root, SHA256 of the *entire* matching root file for leaf.
4. Six tables in order pub, priv, rel, glob, bullets, maze: u16 width, then
   width float32 means, then width float32 gains. Leaf uses its prefix widths.
5. width int16 codes for the learned unknown-seat vector, unit 2^-9.
6. u16 affine count; each record starts with u16 UTF-8 name length and name.
7. u32 rows, u32 columns, i8 input exponent, i8 output exponent, u8 output
   kind (0 signed, 1 unsigned ReLU, 2 residual delta, 3 head).
8. rows u8 right shifts, rows*columns int8 weights, rows int32 biases.
9. Weight unit in row r is 2^(output_exp-input_exp-shift[r]); bias unit
   is 2^(output_exp-shift[r]). All codes times their unit give real values.
10. Raw SHA256 (32 bytes) of all preceding bytes. No trailing fields.

Record order (names match tnet): root maze_encoder.stem.linear, then
maze_encoder.layers.{0,1,2}.linear; bullets.project, bullets.pool, private.0,
private.2; seat followed by pair, each with .0 then .a and .b for sequential
block indices 2 through block_count+1; actor, critic, utility, outcome, move,
fire, death. Dimensions describe W[output,input]; y = W x + bias. The byte
ReLU's output exponent is the next affine's input exponent. Signed stream
exponents are -9. DELTA stays int32 until added to the skip and clipped.

Finite raw inputs: binary32 subtraction of mean, separately rounded binary32
multiply by gain, round-to-nearest-even, clamp to [-8191,8191], cast to int16.
Use IEEE round-to-nearest-even, gradual underflow and no contraction/fast-math.
Gain includes 512 and frozen inverse standard deviation (1 without Moments).
Integer cells from any root use unit 2^-9, range [0,8191], x-major cell order.
Weights use [-127,127], rounded nearest-even, biases nearest-even. Every dot
starts with bias, then sums products. Shift s rounds as floor((a+2^(s-1))/2^s)
for s>0 (equivalently (a >> s) + ((a >> (s-1)) & 1)); identity for s=0. Add residual in wide
precision BEFORE saturation. Signed streams clamp to +/-8191, ReLU branches
feeding block.b, private.2 and bullets.pool to [0,127]. Heads clamp to signed
int16, unit 2^-10, including utility, move and fire. Nonlinear probabilities
and tanh are caller operations. A zero-count pool is zero; active nonnegative
tokens use elementwise max and nearest integer mean (half up). Count division
is an exact small-integer reduction, independent of all quantization scales.

Call prepare_qat(float_net, calibration=obs, maze_cells=cells_for_leaf)
after installing stage-1 weights and Moments. On a representative batch each
byte ReLU gets one power-of-two unit covering its positive peak + 12.5%.
Without calibration its unit is 1/32. All other activation units are fixed.
Each row gets the finest power-of-two unit covering its absolute weight peak,
subject to shifts 0..30. Units and input statistics freeze at preparation.
Train float master parameters with STE. Double GEMM on integer-valued codes
is exact for every admitted int32 accumulator, including under trainer AMP.
This favors a reproducible baseline over training throughput.

Native AVX2: byte ReLU consumers use vpmaddubsw then vpmaddwd with ones
(2*127*127 < 32768). Every other product, including signed Block.a, mixed
pair/seat inputs, maze and heads, sign-extends weights and uses vpmaddwd.
This handles 16 rather than 32 products per vector and needs byte expansion.
"""
import hashlib
import io
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import tobs
from tnet import NetConfig, unique_rows


MAGIC = b"KFQPOOL\0"
STREAM = -9
HEAD = -10
LIMIT = 8191
SIGNED, BYTE, DELTA, OUTPUT = range(4)
HEADS = {"actor": "logits", "critic": "critic", "utility": "u", "outcome": "outcome",
         "move": "move", "fire": "fire", "death": "death"}


def _widths(c):
    leaf = c.role == "leaf"
    return dict(pub=tobs.LEAF_PUB if leaf else tobs.PUB, priv=tobs.PRIV, rel=tobs.LEAF_REL if leaf else tobs.REL,
                glob=tobs.GLOB, bullets=tobs.LEAF_BUL if leaf else tobs.BUL, maze=tobs.MAZE_PLANES)


@dataclass(frozen=True)
class Spec:
    name: str
    cols: int
    rows: int
    kind: int = SIGNED
    byte_source: str = ""


def _specs(c):
    if c.role not in ("leaf", "root") or c.attention_blocks:
        raise ValueError("Integer inference requires a pooled root or leaf")
    if getattr(c, "gated_norm", False):
        raise ValueError("Integer inference has no LayerNorm; distil a gated-norm teacher into a plain root")
    w, m, b = c.width, c.maze_width, c.bullet_width
    widths = _widths(c)
    if c.role == "root":
        yield Spec("maze_encoder.stem.linear", 9*tobs.MAZE_PLANES, m)
        for i in range(3):
            yield Spec(f"maze_encoder.layers.{i}.linear", 9*m, m, DELTA)
    yield Spec("bullets.project", widths["bullets"], b, BYTE)
    yield Spec("bullets.pool", b, b, SIGNED, "bullets.project")
    yield Spec("private.0", tobs.PRIV, 32, BYTE)
    yield Spec("private.2", 32, w, DELTA, "private.0")
    for trunk, inputs, blocks in (("seat", widths["pub"] + m, c.seat_blocks),
                                  ("pair", 2*w + 2*b + widths["rel"] + tobs.GLOB, c.pair_blocks)):
        yield Spec(trunk + ".0", inputs, w)
        for i in range(blocks):
            block = f"{trunk}.{i+2}"
            yield Spec(block+".a", w, w, BYTE)
            yield Spec(block+".b", w, w, DELTA, block+".a")
    for name, rows in zip(HEADS, (tobs.ACTIONS, 1, 1, 4, tobs.MOVES, 1, 2), strict=True):
        yield Spec(name, w, rows, OUTPUT)


def _ste(x, rounded):
    return rounded.detach() + (x - x.detach())


def _round(x):
    return _ste(x, x.round())


def _key(name):
    return name.replace(".", "/")


def _clip(x, kind):
    if kind == BYTE:
        return x.clamp(0, 127)
    if kind == OUTPUT:
        return x.clamp(-32768, 32767)
    return x if kind == DELTA else x.clamp(-LIMIT, LIMIT)


class QAffine(nn.Module):
    def __init__(self, layer, spec, ex, ey):
        super().__init__()
        self.spec = spec
        self.weight = nn.Parameter(layer.weight.detach().clone())
        self.bias = nn.Parameter(layer.bias.detach().clone())
        peak = self.weight.detach().double().abs().amax(1)
        ew = (peak / 127).log2().ceil().clamp(ey-ex-30, ey-ex)
        # Zero rows can subsequently learn. Give them a typical row's scale.
        ew = torch.where(peak == 0, ew.new_tensor(max(ey-ex-30, min(-8, ey-ex))), ew)
        self.register_buffer("weight_unit", ew.exp2())
        self.register_buffer("input_unit", ew.new_tensor(2.**ex))
        self.register_buffer("output_unit", ew.new_tensor(2.**ey))

    def codes(self):
        w = _round(self.weight.double() / self.weight_unit[:, None]).clamp(-127, 127)
        b = _round(self.bias.double() / (self.input_unit * self.weight_unit))
        return w, b

    def forward(self, x):
        w, b = self.codes()
        acc = F.linear(x.double() / self.input_unit, w, b)
        scaled = acc * (self.input_unit * self.weight_unit / self.output_unit)
        code = _ste(scaled, (scaled + .5).floor())
        return (_clip(code, self.spec.kind) * self.output_unit).to(self.weight.dtype)


def _prove(spec, weights, bias, shifts):
    bound = 127 if spec.byte_source else LIMIT
    bounds = weights.long().abs().sum(1) * bound + bias.long().abs()
    if spec.kind == DELTA:
        shift = shifts.long()
        rounded_bound = (bounds + ((1 << shift) >> 1)) >> shift
        bounds = torch.maximum(bounds, rounded_bound + LIMIT)
    bad = (bounds >= 2**31).nonzero()
    if bad.numel():
        row = int(bad[0, 0])
        raise ValueError(f"{spec.name} row {row}: int32 absolute bound {int(bounds[row])}")


class IntAffine(nn.Module):
    def __init__(self, spec, ex, ey, shifts, weights, biases):
        super().__init__()
        self.spec, self.ex, self.ey = spec, ex, ey
        self.register_buffer("shifts", shifts)
        self.register_buffer("weight", weights)
        self.register_buffer("bias", biases)

    def forward(self, x):
        rows = x.reshape(-1, self.spec.cols).long()
        weights = self.weight.long()
        if rows.device.type == "cpu":
            acc = rows @ weights.T
        else:
            # CUDA GEMM lacks a portable int64 path. Limit broadcast storage.
            chunks = []
            for batch in rows.split(64):
                tiles = [(batch[:, None, :] * tile).sum(-1) for tile in weights.split(32)]
                chunks.append(torch.cat(tiles, 1))
            acc = torch.cat(chunks, 0)
        acc = acc + self.bias
        shift = self.shifts.long()
        half = (1 << shift) >> 1
        shifted = (acc + half) >> shift
        code = _clip(shifted, self.spec.kind)
        dtype = {BYTE: torch.uint8, DELTA: torch.int32}.get(self.spec.kind, torch.int16)
        return code.to(dtype).reshape(*x.shape[:-1], self.spec.rows)


class _Boundary(nn.Module):
    def __init__(self, mean, gain):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("gain", gain)

    def forward(self, x):
        centered = x.float() - self.mean.float()
        scaled = centered * self.gain.float()
        return scaled.round().clamp(-LIMIT, LIMIT).to(torch.int16)


class _Graph(nn.Module):
    """The graph operates on real dyadic values during QAT and on codes at play."""
    integer = False
    output_scales = {name: 2.**HEAD for name in HEADS.values()}
    maze_scale = 2.**STREAM

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleDict()
        self.quantizers = nn.ModuleDict()

    def layer(self, name):
        return self.layers[_key(name)]

    @property
    def critic(self):
        return self.layer("critic")

    def _input(self, key, raw):
        q = self.quantizers[key](raw)
        return q if self.integer else q.to(self.unknown.dtype) * self.maze_scale

    def _add(self, x, y):
        if self.integer:
            return (x.long() + y.long()).clamp(-LIMIT, LIMIT).short()
        return (x + y).clamp(-LIMIT*self.maze_scale, LIMIT*self.maze_scale)

    def _unknown(self):
        if self.integer:
            return self.unknown
        return _round(self.unknown / self.maze_scale).clamp(-LIMIT, LIMIT) * self.maze_scale

    def _maze(self, planes):
        x = self._input("maze", planes.permute(0, 2, 3, 1))
        for i, d in enumerate((1, 1, 2, 4)):
            h, w = x.shape[1:3]
            padded = F.pad(x, (0, 0, d, d, d, d))
            neighbors = [padded[:, y:y+h, j:j+w] for y in (0, d, 2*d) for j in (0, d, 2*d)]
            name = "stem" if i == 0 else f"layers.{i-1}"
            branch = self.layer(f"maze_encoder.{name}.linear")(torch.cat(neighbors, -1))
            x = (branch if i == 0 else self._add(x, branch)).clamp_min(0)
        return x.transpose(1, 2).flatten(1, 2)

    def maze_cells(self, obs, cache=None):
        if self.config.role == "leaf":
            raise ValueError("Leaf needs the root's maze cells")
        if cache is None:
            _, rows, inv = unique_rows(obs.maze_id)
            maps = self._maze(obs.maze[rows])
        else:
            if not self.integer and torch.is_grad_enabled():
                raise ValueError("Cached maze encodings are inference-only")
            maps, inv = cache.lookup(self._maze, obs)
        return maps[inv[:, None], obs.cell]

    def _trunk(self, name, n, x):
        x = self.layer(name+".0")(x).clamp_min(0)
        for i in range(n):
            prefix = f"{name}.{i+2}."
            hidden = self.layer(prefix+"a")(x)
            x = self._add(x, self.layer(prefix+"b")(hidden))
        return x

    def _bullets(self, raw, mask):
        codes = self._input("bullets", raw).masked_fill(~mask[..., None], 0)
        tokens = self.layer("bullets.project")(codes)
        tokens = self.layer("bullets.pool")(tokens).clamp_min(0)
        tokens = tokens.masked_fill(~mask[..., None], 0)
        count = mask.sum(-1, keepdim=True).clamp_min(1)
        if self.integer:
            total = tokens.sum(-2)
            mean = torch.div(total + (count >> 1), count, rounding_mode="floor").short()
        else:
            avg = (tokens.double() / self.maze_scale).sum(-2) / count
            mean = (_ste(avg, (avg + .5).floor()) * self.maze_scale).to(tokens.dtype)
        return torch.cat((mean, tokens.amax(-2)), -1)

    def features(self, obs, cache=None, maze_cells=None, observer=None):
        cells = self.maze_cells(obs, cache) if maze_cells is None else maze_cells
        if self.integer:
            if cells.dtype != torch.int16:
                raise ValueError("Expected int16 root maze cell codes")
            cells = cells.clamp(0, LIMIT)
        elif maze_cells is not None:
            # Integer root codes or real-valued cells (float/QAT distillation).
            if cells.is_floating_point():
                cells = _round(cells / self.maze_scale).clamp(0, LIMIT) * self.maze_scale
            else:
                cells = cells.clamp(0, LIMIT).to(self.unknown.dtype) * self.maze_scale
        sizes = _widths(self.config)
        pub = self._input("pub", obs.pub[..., :sizes["pub"]])
        z = self._trunk("seat", self.config.seat_blocks, torch.cat((pub, cells), -1))

        def select(x):
            if observer is None:
                return x
            return x[torch.arange(len(x), device=x.device), observer][:, None]

        bullets = self._bullets(select(obs.bullets)[..., :sizes["bullets"]], select(obs.bullet_mask))
        other = self._add(select(z.flip((1,))), self._unknown())
        z = select(z)
        rel = self._input("rel", select(obs.rel)[..., :sizes["rel"]])
        glob = self._input("glob", obs.glob)[:, None].expand(-1, z.size(1), -1)
        shared = torch.cat((other, bullets, rel, glob), -1)
        private = self.layer("private.0")(self._input("priv", select(obs.priv)))
        focal = self._add(z, self.layer("private.2")(private))
        h = self._trunk("pair", self.config.pair_blocks, torch.cat((focal, shared), -1))
        return h, z, shared

    def act(self, obs, cache=None, maze_cells=None, observer=None):
        h, _, _ = self.features(obs, cache, maze_cells, observer)
        return self.layer("actor")(h), self.critic(h).squeeze(-1)

    def forward(self, obs, cache=None, maze_cells=None):
        h, z, shared = self.features(obs, cache, maze_cells)
        public = torch.cat((self._add(z, self._unknown()), shared), -1)
        public = self._trunk("pair", self.config.pair_blocks, public)
        result = {}
        public_outcome = getattr(self.config, "outcome_head", "private") == "public"
        for layer, key in HEADS.items():
            value = self.layer(layer)(public if key == "u" or (key == "outcome" and public_outcome) else h)
            result[key] = value.squeeze(-1) if key in ("critic", "u", "fire") else value
        if public_outcome:
            o = result["outcome"]
            swapped = o.flip((1,))[..., [1, 0, 2, 3]]
            result["outcome"] = torch.div(o + swapped, 2, rounding_mode="floor") if self.integer else 0.5 * (o + swapped)
        if not self.integer:
            u = result["u"]
            result["v"] = ((u - u.flip((1,))) * .5).tanh()
        return result


class QNetwork(_Graph):
    def update_stats(self, obs, learner=None):
        """Stage-1 Moments are frozen throughout QAT, including PPO updates."""


class IntNetwork(_Graph):
    integer = True

    def check_root(self, root):
        if (self.config.role != "leaf" or root.config.role != "root"
                or self.root_sha256 != root.sha256 or self.config.maze_width != root.config.maze_width):
            raise ValueError("Incompatible root for leaf maze cells")


@torch.no_grad()
def prepare_qat(network, *, calibration=None, maze_cells=None):
    """Calibrate on an Obs, or stream root Obs batches into the same peak statistics."""
    specs = list(_specs(network.config))
    model = QNetwork(network.config)
    model.unknown = nn.Parameter(network.unknown.detach().clone())
    peaks = {}
    if calibration is not None:
        hooks = []
        def observe(name):
            def hook(module, args, out):
                peak = out.detach().amax().clamp_min(0)
                peaks[name] = torch.maximum(peak, peaks.get(name, peak))
            return hook
        try:
            for spec in specs:
                if spec.kind == BYTE:
                    hooks.append(network.get_submodule(spec.name).register_forward_hook(observe(spec.name)))
            cells = maze_cells
            if cells is not None and not cells.is_floating_point():
                cells = cells.to(network.unknown.dtype) * model.maze_scale
            if isinstance(calibration, tobs.Obs):
                network(calibration, maze_cells=cells)
            else:
                if cells is not None or model.config.role == "leaf":
                    raise ValueError("Use one aligned calibration batch and maze_cells for a leaf")
                for batch in calibration:
                    network(batch)
        finally:
            for hook in hooks:
                hook.remove()
    units = {}
    for spec in specs:
        layer = network.get_submodule(spec.name)
        if tuple(layer.weight.shape) != (spec.rows, spec.cols):
            raise ValueError(f"Unexpected affine shape for {spec.name}")
        ex = units[spec.byte_source] if spec.byte_source else STREAM
        ey = HEAD if spec.kind == OUTPUT else STREAM
        if spec.kind == BYTE:
            peak = float(peaks[spec.name]) if spec.name in peaks else 0.
            ey = max(STREAM, min(15, math.ceil(math.log2(1.125 * peak / 127)))) if peak else -5
        units[spec.name] = ey
        model.layers[_key(spec.name)] = QAffine(layer, spec, ex, ey)
    for k, size in _widths(network.config).items():
        mean = network.unknown.new_zeros(size, dtype=torch.float32)
        gain = torch.full_like(mean, 1/model.maze_scale)
        if k in network.norms:
            norm = network.norms[k]
            mean = norm.mean.detach().float().clone()
            gain = gain * norm.var.detach().float().clamp_min(1e-4).rsqrt()
        model.quantizers[k] = _Boundary(mean, gain)
    return model.train(network.training)


def _array_bytes(t, dtype):
    return t.detach().cpu().numpy().astype(dtype, copy=False).tobytes(order="C")


def _root_field(c, digest):
    if c.role == "root":
        if digest is not None:
            raise ValueError("Root files do not have a parent")
        return bytes(32)
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("Leaf requires the SHA256 hex digest of its root file")
    data = bytes.fromhex(digest)
    if len(data) != 32 or not any(data):
        raise ValueError("Invalid root SHA256")
    return data


@torch.no_grad()
def export_int(network, path, *, root_sha256=None):
    """Write after validating all rows. Return SHA256 of the entire file."""
    if not isinstance(network, (QNetwork, IntNetwork)):
        network = prepare_qat(network)
    c = network.config
    specs = list(_specs(c))
    if isinstance(network, IntNetwork):
        if root_sha256 is not None and network.root_sha256 != root_sha256:
            raise ValueError("Cannot rebind an integer leaf to another root")
        root_sha256 = network.root_sha256
    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(struct.pack("<9H", 1, tobs.VERSION, int(c.role == "leaf"), c.width,
                          c.seat_blocks, c.pair_blocks, c.bullet_width, c.maze_width, int(c.input_stats)))
    buf.write(_root_field(c, root_sha256))
    for k, n in _widths(c).items():
        table = network.quantizers[k]
        if not (table.mean.isfinite().all() and table.gain.isfinite().all() and (table.gain > 0).all()):
            raise ValueError(f"Invalid {k} boundary")
        buf.write(struct.pack("<H", n))
        buf.write(_array_bytes(table.mean, "<f4"))
        buf.write(_array_bytes(table.gain, "<f4"))
    unknown = network.unknown
    if not network.integer:
        if not unknown.isfinite().all():
            raise ValueError("Invalid unknown-seat vector")
        unknown = (unknown / network.maze_scale).round().clamp(-LIMIT, LIMIT)
    buf.write(_array_bytes(unknown, "<i2"))
    buf.write(struct.pack("<H", len(specs)))
    for spec in specs:
        layer = network.layer(spec.name)
        if network.integer:
            ex, ey, shifts = layer.ex, layer.ey, layer.shifts
            w, b = layer.weight, layer.bias
        else:
            ex, ey = (int(unit.log2().item()) for unit in (layer.input_unit, layer.output_unit))
            shifts = ey - ex - layer.weight_unit.log2()
            w, b = layer.codes()
            bad = (~w.isfinite().all(1) | ~b.isfinite() | (b.abs() >= 2**31)).nonzero()
            if bad.numel():
                raise ValueError(f"{spec.name} row {int(bad[0, 0])}: invalid int32 coefficients")
            w, b = w.to(torch.int8), b.int()
        _prove(spec, w, b, shifts)
        name = spec.name.encode()
        buf.write(struct.pack("<H", len(name)))
        buf.write(name)
        buf.write(struct.pack("<IIbbB", spec.rows, spec.cols, ex, ey, spec.kind))
        buf.write(_array_bytes(shifts, "u1"))
        buf.write(_array_bytes(w, "i1"))
        buf.write(_array_bytes(b, "<i4"))
    payload = buf.getvalue()
    checksum = hashlib.sha256(payload)
    trailer = checksum.digest()
    checksum.update(trailer)
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.write(trailer)
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return checksum.hexdigest()


class _Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def read(self, n):
        end = self.pos + n
        if end > len(self.data):
            raise ValueError("Truncated integer network")
        chunk = self.data[self.pos:end]
        self.pos = end
        return chunk

    def unpack(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))

    def array(self, dtype, n):
        dt = np.dtype(dtype)
        a = np.frombuffer(self.read(dt.itemsize*n), dtype=dt)
        return torch.from_numpy(a.astype(dt.newbyteorder("="), copy=True))


def load_int(path, *, root=None):
    """Load on CPU; use .to(device) to move the reference. root is a loaded root or path."""
    file = Path(path).read_bytes()
    r = _Reader(memoryview(file)[:-32])
    if len(file) < 32 or hashlib.sha256(r.data).digest() != file[-32:]:
        raise ValueError("Integer network checksum mismatch")
    if r.read(len(MAGIC)) != MAGIC or r.unpack("<2H") != (1, tobs.VERSION):
        raise ValueError("Unsupported integer network format or observation contract")
    role, w, seat, pair, b, m, stats = r.unpack("<7H")
    if role > 1 or min(w, b, m) == 0 or stats > 1:
        raise ValueError("Invalid network configuration")
    c = NetConfig(("root", "leaf")[role], w, seat, pair, b, m, input_stats=bool(stats))
    model = IntNetwork(c)
    model.sha256 = hashlib.sha256(file).hexdigest()
    digest = bytes(r.read(32))
    if bool(any(digest)) != bool(role):
        raise ValueError("Invalid root digest field")
    model.root_sha256 = digest.hex() if role else None
    if root is not None:
        model.check_root(root if isinstance(root, IntNetwork) else load_int(root))
    for k, n in _widths(c).items():
        if r.unpack("<H") != (n,):
            raise ValueError(f"Invalid {k} input width")
        mean, gain = r.array("<f4", n), r.array("<f4", n)
        if not (mean.isfinite().all() and gain.isfinite().all() and (gain > 0).all()):
            raise ValueError(f"Invalid {k} boundary")
        model.quantizers[k] = _Boundary(mean, gain)
    unknown = r.array("<i2", w)
    if (unknown.int().abs() > LIMIT).any():
        raise ValueError("Invalid unknown-seat vector")
    model.register_buffer("unknown", unknown)
    specs = list(_specs(c))
    if r.unpack("<H") != (len(specs),):
        raise ValueError("Invalid layer count")
    for spec in specs:
        n, = r.unpack("<H")
        if bytes(r.read(n)).decode() != spec.name:
            raise ValueError(f"Expected layer {spec.name}")
        rows, cols, ex, ey, kind = r.unpack("<IIbbB")
        expected_ex = model.layer(spec.byte_source).ey if spec.byte_source else STREAM
        valid_ey = STREAM <= ey <= 15 if kind == BYTE else ey == (HEAD if kind == OUTPUT else STREAM)
        if ((rows, cols, kind) != (spec.rows, spec.cols, spec.kind)
                or ex != expected_ex or not valid_ey):
            raise ValueError(f"Invalid metadata for {spec.name}")
        shifts = r.array("u1", rows)
        weights = r.array("i1", rows*cols).reshape(rows, cols)
        biases = r.array("<i4", rows)
        if (shifts > 30).any() or (weights == -128).any():
            raise ValueError(f"Invalid coefficients for {spec.name}")
        _prove(spec, weights, biases, shifts)
        model.layers[_key(spec.name)] = IntAffine(spec, ex, ey, shifts, weights, biases)
    if r.pos != len(r.data):
        raise ValueError("Unexpected bytes after affine records")
    return model.eval()
