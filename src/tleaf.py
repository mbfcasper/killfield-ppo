"""Fit a public-trunk probe or a table-free search leaf on paired, settled data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tfeat2 import LEAF_COLUMNS, LEAF_SIZES, leaf_flags, leaf_storage, select_leaf, tactical_indices
from tnet import (Block, BulletEncoder, ConditionedBulletPool, LEAF_VALUE_PRESETS, Moments,
                  Network, preset, symmetric_outcome, update_ema)

LEAVES = ("leaf_0p1m", "leaf_0p2m", "leaf", *LEAF_VALUE_PRESETS)
LEAF_FIELDS = ("pub", "rel", "glob", "bullets", "bullet_mask", "maze_cells")


class ValueModel(nn.Module):
    """Only the public path of the existing leaf architecture is needed at a search node."""
    def __init__(self, mode, teacher_width, maze_width, inputs="v1", moments=False, pre_norm=False):
        super().__init__()
        self.mode = mode
        self.inputs = inputs
        self.norms = nn.ModuleDict()
        self.skip = None
        if mode == "probe":
            width = teacher_width
            self.outcome = nn.Linear(width, 4)
        elif inputs != "v1" or moments or pre_norm or mode in LEAF_VALUE_PRESETS:
            pub, rel, bul = LEAF_SIZES[inputs]
            base, _ = leaf_flags(inputs)
            glob = len(LEAF_COLUMNS.globals(inputs))
            conditioned = mode in LEAF_VALUE_PRESETS
            if conditioned:
                if base not in ("r1234", "r12345", "r1234s0"):
                    raise ValueError("Tactical skip needs rank 4 or higher")
                seat, bw, width = LEAF_VALUE_PRESETS[mode]
                self.bullets = ConditionedBulletPool(pub, bul, bw)
                self.skip_indices = tactical_indices(inputs)
                self.skip = nn.Sequential(nn.Linear(2*len(self.skip_indices), 64),
                                          nn.ReLU(), nn.Linear(64, 12))
            else:
                cfg = preset(mode)
                seat, bw, width = cfg.width, cfg.bullet_width, cfg.width
                self.bullets = BulletEncoder(cfg, pub, bul)
            self.seat = nn.Sequential(nn.Linear(pub + maze_width, seat), nn.ReLU(), Block(seat, pre_norm))
            pair_in = 2 * seat + (3 if conditioned else 2) * bw + rel + glob
            self.pair = nn.Sequential(nn.Linear(pair_in, width), nn.ReLU(),
                                      *(Block(width, pre_norm, hidden=80 if mode == "leaf_v2_0p1m" else None)
                                        for _ in range(2 if conditioned else 1)))
            self.unknown = nn.Parameter(torch.zeros(seat))  # learned seat offset in historical checkpoints
            self.time, self.outcome = nn.Linear(width, 1), nn.Linear(width, 4)
            if moments:
                self.norms.update({k: Moments(n) for k, n in
                                   dict(pub=pub, rel=rel, bullets=bul, glob=glob, maze_cells=maze_width).items()})
        else:
            cfg = replace(preset(mode), maze_width=maze_width)
            net = Network(cfg)
            width = cfg.width
            self.bullets, self.seat, self.pair = net.bullets, net.seat, net.pair
            self.unknown, self.outcome = net.unknown, net.outcome
            self.time = nn.Linear(width, 1)
        self.horizons = nn.Linear(width, 8)

    @torch.no_grad()
    def update_stats(self, x):
        for k, norm in self.norms.items():
            norm.update(x[k][x["bullet_mask"]] if k == "bullets" else x[k])

    def tactical(self, p, r=None):
        # -1 selects a literal zero, even after fitting moments.
        features = torch.cat((p, r), -1) if r is not None else p
        return F.pad(features, (0, 1))[..., list(self.skip_indices)]

    @torch.no_grad()
    def folded_for_export(self):
        net = deepcopy(self).eval()
        if not net.norms:
            return net

        def fold(linear, start, mean, scale):
            w = linear.weight[:, start:start+len(mean)]
            scaled = w.double() * scale.double()
            linear.bias.copy_(linear.bias.double() - scaled @ mean.double())
            w.copy_(scaled)

        def field(k, linear, start=0):
            m = net.norms[k]
            fold(linear, start, m.mean, m.var.clamp_min(1e-4).rsqrt())

        pub = net.norms["pub"]
        field("pub", net.seat[0])
        field("maze_cells", net.seat[0], len(pub.mean))
        field("bullets", net.bullets.project)
        width = net.pair[0].in_features
        globals_start = width - len(net.norms["glob"].mean)
        field("rel", net.pair[0], globals_start - len(net.norms["rel"].mean))
        field("glob", net.pair[0], globals_start)
        if net.skip is not None:
            field("pub", net.bullets.context)
            rel = net.norms["rel"]
            fold(net.skip[0], 0, net.tactical(pub.mean, rel.mean).repeat(2),
                 net.tactical(pub.var.clamp_min(1e-4).rsqrt(), rel.var.clamp_min(1e-4).rsqrt()).repeat(2))
        net.norms = nn.ModuleDict()
        return net

    def cost(self):
        params = sum(p.numel() for p in self.parameters())
        per_seat = 0
        for name, layer in self.named_modules():
            if isinstance(layer, nn.Linear):
                slots = 10 if name in ("bullets.project", "bullets.pool", "bullets.score") else 1
                per_seat += slots * layer.weight.numel()
        if self.skip is not None:
            per_seat += 20 * self.bullets.project.out_features
        return dict(parameters=params, macs=2*per_seat)

    def forward(self, x):
        if self.norms:
            x = {**x, **{k: norm(x[k]) for k, norm in self.norms.items()}}
        if self.mode == "probe":
            public = x["embedding"]
        else:
            pub = x["pub"]
            z = self.seat(torch.cat((pub, x["maze_cells"]), -1)) + self.unknown
            b = self.bullets(x["bullets"], x["bullet_mask"], pub, pub.flip((1,)))
            public = self.pair(torch.cat((z, z.flip((1,)), b, x["rel"],
                                          x["glob"][:, None].expand(-1, 2, -1)), -1))
        outcome = self.outcome(public).float()
        horizons = self.horizons(public).float()
        if self.skip is not None:
            tactical = self.tactical(pub, x["rel"])
            delta = self.skip(torch.cat((tactical, tactical.flip((1,))), -1)).float()
            outcome = outcome + delta[..., :4]
            horizons = horizons + delta[..., 4:]
        horizons = horizons.unflatten(-1, (2, 4))
        # Observer swap exchanges own/opponent; both seats see the same first-death time.
        result = dict(outcome=symmetric_outcome(outcome),
                      horizon=(horizons + horizons.flip((1, 2))) * .5)
        if self.mode != "probe":
            result["log_frames"] = self.time(public).float().mean(1).squeeze(-1)
        return result


def input_fields(mode):
    return ("embedding",) if mode == "probe" else LEAF_FIELDS


def training_fields(mode, distill):
    fields = input_fields(mode) + ("outcome", "horizon")
    if mode != "probe":
        fields += ("to_first",)
        if distill:
            fields += ("teacher",)
    return fields


def read_shard(path, names, device):
    cols = {}
    with np.load(path, allow_pickle=False) as f:
        for k in names:
            a = f[k]
            if k == "embedding":
                t = torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
            else:
                t = torch.from_numpy(a)
            cols[k] = t.to(device)
    return cols


def load_resident(root, files, fields, device, data_on):
    """Return shard tensors in manifest order, or None to read one shard at a time."""
    if data_on == "stream" or (data_on == "auto" and device.type != "cuda"):
        reason = "requested" if data_on == "stream" else f"auto on {device}"
        print(f"Streaming data ({reason})", file=sys.stderr, flush=True)
        return None
    start = time.monotonic()
    if device.type == "cuda":
        # The central directory gives uncompressed sizes (including small NPY
        # headers) without inflating or staging any column.
        required = 0
        for shard in files:
            with ZipFile(root / shard["file"]) as z:
                required += sum(z.getinfo(k + ".npy").file_size for k in fields)
        free, total = torch.cuda.mem_get_info(device)
        reserve = max(2 << 30, total // 10)
        if required + reserve > free:
            print(f"Streaming data ({required:,} bytes estimated, {free:,} free, "
                  f"{reserve:,} reserved for training/inference)", file=sys.stderr, flush=True)
            return None

    def load(shard):
        return read_shard(root / shard["file"], fields, device)

    try:
        # Workers copy individual columns directly to their final device. The
        # completed futures retain device tensors only when loading on CUDA.
        with ThreadPoolExecutor(max_workers=8) as pool:
            shards = list(pool.map(load, files))
    except torch.OutOfMemoryError:
        if device.type != "cuda":
            raise
    else:
        size = sum(t.numel() * t.element_size() for cols in shards for t in cols.values())
        print(f"Resident data on {device}: {size:,} bytes in {time.monotonic()-start:.2f}s",
              file=sys.stderr, flush=True)
        return shards
    # Release failed allocations after leaving the exception/traceback scope.
    torch.cuda.empty_cache()
    print("Streaming data (CUDA ran out of memory during preload)", file=sys.stderr, flush=True)
    return None


def batch(cols, idx, device):
    out = {}
    for k, v in cols.items():
        t = v[idx].to(device)
        out[k] = t.float() if t.is_floating_point() else t
    return out


def pair_order(pairs, seed, epoch, shard, sampler, device, storage_device):
    address = [seed, epoch, shard, 1]
    if sampler == "numpy-v1":
        order = torch.from_numpy(np.random.default_rng(address).permutation(pairs))
    elif sampler == "torch-v1":
        key = int(np.random.SeedSequence(address).generate_state(1, dtype=np.uint64)[0])
        rng = torch.Generator(device=device).manual_seed(key)
        order = torch.randperm(pairs, generator=rng, device=device)
    else:
        raise ValueError(f"Unknown checkpoint sampler {sampler}")
    return order.to(storage_device)


def objective(pred, x, distill):
    logits = pred["outcome"]
    loss = F.cross_entropy(logits.flatten(0, 1), x["outcome"].long().flatten())
    loss += F.binary_cross_entropy_with_logits(pred["horizon"], x["horizon"].float())
    if distill:
        loss += distill * F.kl_div(logits.log_softmax(-1), x["teacher"], reduction="sum") / x["outcome"].numel()
    if "log_frames" in pred:
        # Stalls have no observed first death. Retain them for every classification head.
        valid = x["to_first"] >= 0
        target = x["to_first"].float().clamp_min(0).log1p()
        errors = F.smooth_l1_loss(pred["log_frames"], target, reduction="none")
        loss += (errors * valid).sum() / valid.sum().clamp_min(1)
    return loss


def save_checkpoint(path, state):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args, *, max_updates=None):
    root = Path(args.data)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["format"] in ("killfield-leaf-v2", "killfield-leaf-v3"):
        return train_v2(args, root, manifest)
    if args.inputs != "v1" or args.cross_fit or args.mode in LEAF_VALUE_PRESETS:
        raise ValueError("This experiment requires a v2 collection")
    if manifest["format"] != "killfield-leaf-v1":
        raise ValueError("Incompatible dataset format")
    if not args.legacy_v1:
        return fit_v2(args, root, manifest, Path(args.out))
    config = {k: getattr(args, k) for k in ("mode", "seed", "epochs", "batch", "lr", "ema", "distill")}
    if min(args.batch, args.epochs, args.save_every) < 1 or args.lr <= 0 or args.distill < 0 or not 0 <= args.ema < 1:
        raise ValueError("Invalid training configuration")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = ValueModel(args.mode, manifest["teacher_width"], manifest["maze_width"]).to(device)
    ema = deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    files = [s for s in manifest["shards"] if s["split"] == "train"]
    steps = sum(math.ceil(s["rows"] // 2 / args.batch) for s in files) * args.epochs
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    step = 0
    sampler = "torch-v1"
    if args.resume:
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck["config"] != config or ck["manifest"] != manifest:
            raise ValueError("Resume requires the same data and training configuration")
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        sampler = ck.get("sampler", "numpy-v1")
    elif path.exists():
        raise FileExistsError(f"{path} exists. Use --resume to continue it.")
    if step == steps:
        return
    fields = training_fields(args.mode, args.distill)
    resident = load_resident(root, files, fields, device, args.data_on)
    storage_device = device if resident is not None else torch.device("cpu")
    # Shard and within-shard permutations are functions of their addresses alone.
    # No stochastic layers. Reconstruct the next minibatch without replaying updates.
    cursor = 0
    for epoch in range(args.epochs):
        order = np.random.default_rng([args.seed, epoch]).permutation(len(files))
        for j in order:
            shard = files[j]
            pairs = shard["rows"] // 2
            batches = math.ceil(pairs / args.batch)
            if cursor + batches <= step:
                cursor += batches
                continue
            cols = resident[j] if resident is not None else read_shard(root / shard["file"], fields, storage_device)
            perm = pair_order(pairs, args.seed, epoch, int(j), sampler, device, storage_device)
            for i in range(max(0, step - cursor) * args.batch, pairs, args.batch):
                x = batch(cols, perm[i:i+args.batch], device)
                opt.param_groups[0]["lr"] = args.lr * (.05 + .95 * .5 * (1 + math.cos(math.pi * step / steps)))
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = objective(model(x), x, args.distill if args.mode != "probe" else 0.)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                update_ema(ema, model, args.ema)
                step += 1
                stop = step == steps or (max_updates is not None and step >= max_updates)
                if stop or step % args.save_every == 0:
                    save_checkpoint(path, dict(config=config, manifest=manifest, step=step, sampler=sampler,
                                               model=model.state_dict(), ema=ema.state_dict(),
                                               optimizer=opt.state_dict(), loss=loss.item()))
                    print(f"epoch {epoch+1}, step {step}/{steps}, loss {loss.item():.5f}", flush=True)
                if stop:
                    return loss.item()
            cursor += batches


class RecipeParser(argparse.ArgumentParser):
    def parse_args(self, *args, **kwargs):
        ns = super().parse_args(*args, **kwargs)
        modern = ns.inputs != "v1"
        defaults = dict(epochs=12 if modern else 8, lr=4e-4 if modern else 3e-4,
                        ema=.995 if modern else .99, distill=.25 if ns.legacy_v1 else 2.,
                        horizon_w=.5 if modern else 1., log_frames_w=.1 if modern else 1.,
                        warmup=.02 if modern else 0., moments=modern, pre_norm=modern)
        for key, value in defaults.items():
            if getattr(ns, key) is None:
                setattr(ns, key, value)
        return ns


def parser():
    p = RecipeParser(description=__doc__)
    p.add_argument("--inputs", default="v1", help="v2 view, v3, or r1234[s0]+group+group")
    p.add_argument("--cross-fit", action="store_true", help="fit parity probes and write per-shard predictions")
    p.add_argument("--sidecars", help="probe prediction directory")
    p.add_argument("--moments", action=argparse.BooleanOptionalAction)
    p.add_argument("--pre-norm", action=argparse.BooleanOptionalAction)
    p.add_argument("--outcome-w", type=float, default=.25)
    p.add_argument("--validation", type=float, default=.05, help="fraction of training source rounds")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--train-rounds", type=int, help="maximum number of training rounds after reserving validation")
    p.add_argument("--horizon-w", type=float)
    p.add_argument("--probe-distill", type=float)
    p.add_argument("--log-frames-w", type=float)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup", type=float)
    p.add_argument("--min-lr", type=float)
    p.add_argument("--mode", choices=("probe", *LEAVES), required=True)
    p.add_argument("--legacy-v1", action="store_true", help="replay/resume the original v1 archive recipe")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    add_data_on(p)
    p.add_argument("--batch", type=int, default=512, help="paired states per optimizer step")
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--distill", type=float, help="leaf KL weight (probe fits exact labels only)")
    p.add_argument("--ema", type=float)
    p.add_argument("--seed", type=int, default=27)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--resume", action="store_true")
    return p


def add_data_on(p):
    p.add_argument("--data-on", choices=("auto", "gpu", "stream"), default="auto",
                   help="auto caches on CUDA when it fits; gpu also enables the resident path on a CPU test device")


# Data-v2 collection and training share the ordered paired-shard layout.


def shifted(logits, inverse_temp, shift):
    # One shared offset for both seat-invariant classes.
    z = logits * inverse_temp
    z[..., 2:] += shift
    return z


def fit_symmetric(logits, labels, weights=None):
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    logits = np.asarray(logits, dtype=np.float64).reshape(-1, 4)
    y = labels.reshape(-1)
    rows = np.arange(len(y))
    weight = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    weight = weight / weight.sum()

    def objective(theta):
        z = shifted(logits, *theta)
        norm = logsumexp(z, axis=1)
        nll = np.dot(weight, norm - z[rows, y])
        residual = np.exp(z - norm[:, None])
        residual[rows, y] -= 1
        return nll, [np.dot(weight, (residual * logits).sum(1)), np.dot(weight, residual[:, 2:].sum(1))]

    result = minimize(objective, [1., 0.], method="L-BFGS-B", jac=True,
                      bounds=[(.05, 20.), (-10., 10.)])
    if not result.success:
        raise ValueError(f"Calibration failed: {result.message}")
    return dict(temperature=float(1 / result.x[0]), shift=float(result.x[1]))


def row_metadata(root, files):
    """Pair-level masks, in shard order. A legacy round can span several files."""
    rows, last_end = [], {}
    for shard in files:
        with np.load(root / shard["file"]) as src:
            ids, frames = src["round"], src["frame"]
            exact = "last_override" in src
            if not exact:
                ends = src["branch_end"] if "branch_end" in src else np.zeros_like(ids, bool)
                for rid, frame in zip(ids[ends], frames[ends]):
                    last_end[rid] = max(last_end.get(rid, -1), frame)
            rows.append(dict(round=ids, source=src.get("source_round", ids), frame=frames,
                             future_clean=(src["last_override"] <= frames if exact else ~src["exploration"].any(1)),
                             legacy=not exact, settled=src["outcome"][:, 0] < 4,
                             sibling=np.full(len(ids), shard.get("kind") == "matrix"),
                             live=(src["alive"].all(1) if "alive" in src else np.ones(len(ids), bool))))
    for row in rows:
        if row["legacy"]:
            row["future_clean"] &= np.fromiter((last_end.get(i, -1) for i in row["round"]), np.int64) <= row["frame"]
    return rows


def partition(rows, validation, limit=None):
    if not 0 < validation < 1 or (limit is not None and limit < 1):
        raise ValueError("Invalid validation fraction or training round limit")
    keys = np.unique(np.concatenate([r["source"] for r in rows]))
    if len(keys) < 2:
        raise ValueError("Training and validation need distinct source rounds")
    order = np.random.default_rng(719).permutation(keys)
    count = min(len(keys)-1, math.ceil(len(keys)*validation))
    val = order[:count]
    valid = [np.isin(r["source"], val) for r in rows]
    if limit is not None and limit > len(keys)-count:
        raise ValueError(f"Requested {limit} training sources, only {len(keys)-count} available after validation")
    training = order[count:][:limit]
    return [np.isin(r["source"], training) for r in rows], valid


def train_calibration(root, files, masks=None):
    logits, labels = [], []
    for j, shard in enumerate(files):
        if masks is not None and not masks[j].any():
            continue
        with np.load(root / shard["file"]) as src:
            keep = slice(None) if masks is None else masks[j]
            if "teacher_logits" in src:
                logits.append(src["teacher_logits"][keep])
            else:
                logits.append(np.log(src["teacher"][keep].clip(1e-30)))
            labels.append(src["outcome"][keep])
    if not any(len(x) for x in labels):
        raise ValueError("No settled future-clean training rows for calibration")
    return fit_symmetric(np.concatenate(logits), np.concatenate(labels))


def sidecar_path(directory, shard):
    return Path(directory) / shard["file"]


class ShardViews:
    """Project once per shard on the compute device. Stream the same transform on fallback."""
    def __init__(self, root, files, mode, inputs, fields, device, data_on, sidecars=None, parity=None,
                 masks=None, metadata=None):
        self.root, self.files = root, files
        self.mode, self.inputs, self.device = mode, inputs, device
        self.fields, self.sidecars, self.parity = list(fields), sidecars, parity
        self.masks, self.metadata = masks, metadata
        self.weights = (json.loads((Path(sidecars)/"index.json").read_text())["weights"] if sidecars else None)
        self.storage = ["embedding"] if mode == "probe" else leaf_storage(inputs)
        self.cached = None
        self.lengths = [s["rows"] // 2 for s in files] if masks is None else [int(m.sum()) for m in masks]
        if parity is not None:
            for i, shard in enumerate(files):
                with np.load(root / shard["file"]) as src:
                    self.lengths[i] = int((src["round"] % 2 == parity).sum())
        if not sum(self.lengths):
            raise ValueError("No pairs in the selected round split")
        if data_on == "stream" or (data_on == "auto" and device.type != "cuda"):
            return
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            required = largest = 0
            for j, shard in enumerate(files):
                if not self.lengths[j]:
                    continue
                with ZipFile(root / shard["file"]) as z:
                    raw_size = sum(z.getinfo(k+".npy").file_size for k in self.storage+self.fields)
                if sidecars:
                    raw_size += 16 * shard["rows"]
                largest = max(largest, raw_size)
                required += raw_size * self.lengths[j] / (shard["rows"]//2)
            # Up to four readers may hold an unfiltered input shard at once.
            if required + 4*largest + max(2 << 30, total // 10) > free:
                print("Streaming projected shards (device memory estimate)", file=sys.stderr)
                return
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                self.cached = list(pool.map(self.read, range(len(files))))
        except torch.OutOfMemoryError:
            if device.type != "cuda":
                raise
        if self.cached is None:
            torch.cuda.empty_cache()
            print("Streaming projected shards (preload OOM)", file=sys.stderr)
        else:
            size = sum(v.numel()*v.element_size() for x in self.cached for v in x.values())
            print(f"{mode}/{inputs} resident {size:,} bytes, {size/(2*sum(self.lengths)):.1f} bytes/seat row",
                  file=sys.stderr, flush=True)

    def read(self, j):
        if not self.lengths[j]:
            return {}
        shard = self.files[j]
        raw = read_shard(self.root / shard["file"], self.storage+self.fields, self.device)
        if self.mode == "probe":
            x = raw
        else:
            x = select_leaf(raw, self.inputs)
            x.update({k: raw[k] for k in self.fields})
        if self.sidecars:
            with np.load(sidecar_path(self.sidecars, shard)) as src:
                if src["source_sha256"].item() != shard["sha256"] or src["weights"].tolist() != self.weights:
                    raise ValueError("Probe predictions are for a different shard")
                x["soft_horizon"] = torch.from_numpy(src["horizon"]).to(self.device)
        if self.parity is not None:
            mask = x.pop("round") % 2 == self.parity
            x = {k: v[mask] for k, v in x.items()}
        if self.metadata is not None:
            for k in ("future_clean", "settled"):
                x[k] = torch.as_tensor(self.metadata[j][k], device=self.device)
            if shard.get("kind") == "matrix":
                with np.load(self.root / shard["file"]) as src:
                    x["family_weight"] = torch.as_tensor(src["sampling_weight"], device=self.device).float()
        if self.masks is not None:
            mask = torch.as_tensor(self.masks[j], device=self.device)
            x = {k: v[mask] for k, v in x.items()}
        return x

    def __getitem__(self, j):
        return self.read(j) if self.cached is None else self.cached[j]


def v2_loss(pred, x, cfg, calibration):
    logits = pred["outcome"]
    known = x["settled"]
    clean = known & x["future_clean"]
    weight = x.get("family_weight", 1.)
    ce = F.cross_entropy(logits.flatten(0, 1), x["outcome"].long().flatten(), reduction="none", ignore_index=255)
    loss = cfg["outcome_w"] * (ce.reshape_as(x["outcome"]).mean(1)*clean*weight).sum() / clean.sum().clamp_min(1)
    hz = F.binary_cross_entropy_with_logits(pred["horizon"], x["horizon"].float(), reduction="none")
    loss += cfg["horizon_w"] * (hz.flatten(1).mean(1)*known*weight).sum() / known.sum().clamp_min(1)
    if "teacher_logits" in x or "teacher" in x:
        z = x["teacher_logits"] if "teacher_logits" in x else x["teacher"].clamp_min(1e-30).log()
        target = shifted(z.float(), 1/calibration["temperature"], calibration["shift"]).softmax(-1)
        kl = F.kl_div(logits.log_softmax(-1), target, reduction="none").sum(-1).mean(1)
        loss += cfg["distill"] * (kl*weight).mean()
    if "soft_horizon" in x:
        soft = F.binary_cross_entropy_with_logits(pred["horizon"], x["soft_horizon"], reduction="none")
        loss += cfg["probe_distill"] * (soft.flatten(1).mean(1)*weight).mean()
    if "log_frames" in pred:
        valid = known & (x["to_first"] >= 0)
        error = F.smooth_l1_loss(pred["log_frames"], x["to_first"].float().clamp_min(0).log1p(), reduction="none")
        loss += cfg["log_frames_w"] * (error*valid*weight).sum() / valid.sum().clamp_min(1)
    return loss


def model_from_config(cfg, manifest):
    return ValueModel(cfg["mode"], manifest["teacher_width"], manifest["maze_width"],
                      cfg.get("inputs", "v1"), cfg.get("moments", False), cfg.get("pre_norm", False))


def rate(cfg, step, total):
    warm = int(total * cfg["warmup"])
    if step < warm:
        return cfg["lr"] * (step + 1) / warm
    floor = cfg["min_lr"]
    denom = total if cfg["inputs"] == "v1" and not warm else max(1, total - warm - 1)
    return floor + (cfg["lr"] - floor) * .5 * (1 + math.cos(math.pi * (step - warm) / denom))


@torch.inference_mode()
def validation_metrics(model, views, size, device):
    from tleafeval import binary_auc, metrics, probabilities
    logits, labels, times = [], [], []
    for j, n in enumerate(views.lengths):
        if not n:
            continue
        cols = views[j]
        for i in range(0, n, size):
            x = batch(cols, slice(i, i+size), device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
                logits.append(model(x)["outcome"].reshape(-1, 4).cpu().numpy())
            labels.append(x["outcome"].flatten().cpu().numpy())
            times.append(x["to_first"].repeat_interleave(2).cpu().numpy())
    p = probabilities(np.concatenate(logits).astype(np.float64))
    y, t = np.concatenate(labels), np.concatenate(times)
    out = dict(nll=metrics(p, y)["log_loss"])
    for hi in (25, 150):
        near = (t >= 0) & (t < hi)
        out[f"auc_0_{hi}"] = metrics(p[near], y[near])["auc"]
    near = (t >= 0) & (t < 75)
    out["dk_auc_0_75"] = binary_auc(p[near, 2], y[near] == 2)
    if not math.isfinite(out["nll"]):
        raise ValueError("Nonfinite validation NLL")
    return out


def fit_v2(args, root, manifest, path, parity=None):
    files = [s for s in manifest["shards"] if s["split"] == "train"]
    cfg = {k: getattr(args, k) for k in ("mode", "inputs", "moments", "pre_norm", "epochs", "seed",
                                         "lr", "min_lr", "warmup", "batch", "ema", "distill", "probe_distill",
                                         "horizon_w", "outcome_w", "log_frames_w", "weight_decay")}
    probe = args.mode == "probe"
    device = torch.device(args.device)
    cfg["train_parity"] = parity
    cfg.update(recipe=3, validation=args.validation, train_rounds=args.train_rounds, patience=args.patience)
    if args.patience < 1:
        raise ValueError("Patience must be positive")
    cfg["min_lr"] = cfg["min_lr"] if cfg["min_lr"] is not None else (.05*args.lr if args.inputs=="v1" else 1e-5)
    if cfg["probe_distill"] is None:
        cfg["probe_distill"] = .5 if args.sidecars and args.inputs != "v1" and not probe else 0.
    if cfg["probe_distill"] and (probe or not args.sidecars):
        raise ValueError("Probe horizon distillation requires sidecars and a leaf")
    if not 0 <= args.warmup < 1 or not 0 <= args.ema < 1 or min(args.epochs, args.batch, args.save_every) < 1:
        raise ValueError("Invalid schedule")
    if min(cfg[k] for k in ("distill","probe_distill","horizon_w","outcome_w","log_frames_w","weight_decay","min_lr","lr")) < 0:
        raise ValueError("Negative loss weight or learning rate")
    directory = args.sidecars if cfg["probe_distill"] else None
    if directory:
        record = json.loads((Path(directory)/"index.json").read_text())
        if (record["manifest"] != manifest or record.get("partition") != [args.validation, args.train_rounds]):
            raise ValueError("Regenerate probe sidecars with the same validation split and training budget")
        cfg["probe_weights"] = record["weights"]
    path.parent.mkdir(parents=True, exist_ok=True)
    ck = None
    if path.exists():
        if not args.resume:
            raise FileExistsError(f"Use --resume for {path}")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck["config"] != cfg or ck["manifest"] != manifest:
            raise ValueError(f"Incompatible checkpoint {path}")
        if ck["complete"]:
            return
    torch.manual_seed(args.seed)
    model = model_from_config(cfg, manifest).to(device)
    print(f"{path.name} inputs={args.inputs} pub/rel/bul={LEAF_SIZES[args.inputs]} cost={model.cost()}", flush=True)
    meta = row_metadata(root, files)
    train_mask, val_mask = partition(meta, args.validation, args.train_rounds)
    for i, row in enumerate(meta):
        train_mask[i] &= row["live"]
        if parity is not None:
            train_mask[i] &= row["source"] % 2 == parity
        if probe:
            train_mask[i] &= row["settled"]
        val_mask[i] &= row["future_clean"] & row["settled"] & ~row["sibling"]
    cfg_clean = "legacy branch-end estimate" if any(row["legacy"] for row in meta) else "actual overrides"
    print(f"Validation and exact outcome use {cfg_clean}", flush=True)
    fields = ["outcome", "horizon", "to_first"]
    if not probe:
        if args.distill:
            fields.append("teacher" if manifest["format"] == "killfield-leaf-v1" else "teacher_logits")
    views = ShardViews(root, files, args.mode, args.inputs, fields, device, args.data_on, directory,
                       masks=train_mask, metadata=meta)
    val = ShardViews(root, files, args.mode, args.inputs, ["to_first", "outcome"], device,
                     args.data_on, masks=val_mask)
    total = args.epochs * sum(math.ceil(n / args.batch) for n in views.lengths)
    if not total:
        raise ValueError("No training pairs in selected fold")
    calibration = None
    if ck:
        calibration = ck["calibration"]
    elif not probe and args.distill:
        clean_train = [m & r["future_clean"] & r["settled"] & ~r["sibling"] for m, r in zip(train_mask, meta)]
        calibration = record["calibration"] if directory else train_calibration(root, files, clean_train)
    if calibration:
        print(f"Teacher calibration {calibration}", flush=True)
    if not ck and model.norms:
        for j in range(len(files)):
            if not views.lengths[j]:
                continue
            cols = views[j]
            for i in range(0, views.lengths[j], args.batch*4):
                model.update_stats({k: v[i:i+args.batch*4] for k,v in cols.items()})
    ema = deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    step = 0
    history = []
    best_weights = None
    best_epoch = 0
    if ck:
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        history = ck["validation_history"]
        best_weights, best_epoch = ck["best_weights"], ck["best_epoch"]

    def checkpoint(complete=False):
        save_checkpoint(path, dict(config=cfg, manifest=manifest, model=model.state_dict(),
                                   ema=best_weights if complete else ema.state_dict(), optimizer=opt.state_dict(),
                                   step=step, calibration=calibration, complete=complete, best_epoch=best_epoch,
                                   best_weights=best_weights, validation_history=history, clean_rule=cfg_clean))
    cursor = 0
    for epoch in range(args.epochs):
        for j in np.random.default_rng([args.seed, epoch]).permutation(len(files)):
            n = views.lengths[j]
            batches = math.ceil(n / args.batch)
            if cursor + batches <= step:
                cursor += batches
                continue
            cols = views[j]
            perm = pair_order(n, args.seed, epoch, int(j), "torch-v1", device, device)
            for i in range(max(0, step-cursor)*args.batch, n, args.batch):
                x = batch(cols, perm[i:i+args.batch], device)
                opt.param_groups[0]["lr"] = rate(cfg, step, total)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
                    loss = v2_loss(model(x), x, cfg, calibration)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                update_ema(ema, model, args.ema)
                step += 1
                if step % args.save_every == 0:
                    checkpoint()
            cursor += batches
        if epoch < len(history):
            continue
        scores = validation_metrics(ema.eval(), val, args.batch, device)
        history.append(scores)
        print(json.dumps(dict(epoch=epoch+1, validation=scores)), flush=True)
        if not best_epoch or scores["nll"] < history[best_epoch-1]["nll"]:
            best_epoch = epoch+1
            best_weights = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        complete = epoch+1-best_epoch >= args.patience or step == total
        checkpoint(complete)
        if complete:
            return


@torch.inference_mode()
def probe_sidecars(args, root, manifest, out, paths):
    from tleafdata import sha256
    device = torch.device(args.device)
    models = []
    weights = [sha256(p) for p in paths]
    for parity, path in enumerate(paths):
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck["config"]["train_parity"] != parity or not ck["complete"]:
            raise ValueError("Incomplete cross-fit")
        model = model_from_config(ck["config"], manifest)
        model.load_state_dict(ck["ema"])
        models.append(model.to(device).eval())
    for shard in manifest["shards"]:
        path = sidecar_path(out, shard)
        if path.exists():
            with np.load(path) as old:
                if old["source_sha256"].item()==shard["sha256"] and old["weights"].tolist()==weights:
                    continue
        with np.load(root/shard["file"]) as src:
            source_key = "source_round" if "source_round" in src else "round"
        cols = read_shard(root/shard["file"], ("embedding",source_key), device)
        fold = cols[source_key] % 2
        outcome = torch.empty((len(fold), 2, 4), dtype=torch.float32, device=device)
        horizon = outcome.new_empty((len(fold), 2, 2, 4), dtype=torch.float16)
        for parity, model in enumerate(models):
            idx = (fold != parity).nonzero().flatten()
            for group in idx.split(args.batch):
                if len(group):
                    x = dict(embedding=cols["embedding"][group].float())
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
                        pred = model(x)
                    outcome[group] = pred["outcome"].softmax(-1)
                    horizon[group] = pred["horizon"].sigmoid().half()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, source_sha256=shard["sha256"], weights=weights, outcome=outcome.cpu().numpy(),
                     horizon=horizon.cpu().numpy(), train_parity=(1-fold).byte().cpu().numpy())
        tmp.replace(path)
    files = [s for s in manifest["shards"] if s["split"] == "train"]
    meta = row_metadata(root, files)
    masks, _ = partition(meta, args.validation, args.train_rounds)
    clean_train = [m & r["future_clean"] & r["settled"] & ~r["sibling"] for m, r in zip(masks, meta)]
    record = dict(manifest=manifest, weights=weights, partition=[args.validation, args.train_rounds],
                  calibration=train_calibration(root, files, clean_train))
    tmp = out/"index.tmp"
    tmp.write_text(json.dumps(record))
    tmp.replace(out/"index.json")


def train_v2(args, root, manifest):
    print("Public/relative/per-slot bullet widths:", LEAF_SIZES, flush=True)
    path = Path(args.out)
    if not args.cross_fit:
        if args.sidecars is None and args.mode != "probe" and args.inputs != "v1":
            sibling = path.parent/"probe"
            if (sibling/"index.json").is_file():
                args.sidecars = str(sibling)
        return fit_v2(args, root, manifest, path)
    if args.mode != "probe":
        raise ValueError("Cross-fitting requires probe mode")
    paths = [path/f"train-parity-{i}.pt" for i in range(2)]
    for parity, fold in enumerate(paths):
        fit_v2(args, root, manifest, fold, parity)
    probe_sidecars(args, root, manifest, path, paths)


if __name__ == "__main__":
    train(parser().parse_args())
