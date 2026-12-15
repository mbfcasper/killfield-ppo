"""Export a pooled-root actor, and paired raw observations / torch logits."""
import argparse
import hashlib
import json
import os
import struct
import subprocess
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

import tfeat2
import tnet
import tobs
from tsim import MazeBank, TensorSim, maze_scale


def actor_tensors(state, cfg, heads=False):
    """File order. Mark the matrices eligible for per-row int8 or resident bfloat16."""
    def linear(name, quantized=False):
        yield name + ".weight", state[name + ".weight"], quantized
        yield name + ".bias", state[name + ".bias"], False

    def trunk(name, blocks):
        yield from linear(name + ".0", True)
        for i in range(2, 2 + blocks):
            prefix = f"{name}.{i}."
            if cfg.gated_norm:
                for key in ("norm.weight", "norm.bias", "gate"):
                    yield prefix + key, state[prefix + key], False
            yield from linear(prefix + "a", True)
            yield from linear(prefix + "b", True)

    pub, rel = tobs.widths(cfg.contract_version)
    for field, size in (("pub", pub), ("priv", tobs.PRIV), ("rel", rel),
                        ("glob", tobs.GLOB), ("bullets", tobs.BUL)):
        for moment in ("mean", "var"):
            key = f"norms.{field}.{moment}"
            value = state[key] if cfg.input_stats else torch.full((size,), float(moment == "var"))
            yield key, value, False
    yield "unknown", state["unknown"], False
    yield from linear("maze_encoder.stem.linear")
    for i in range(3):
        yield from linear(f"maze_encoder.layers.{i}.linear")
    yield from linear("bullets.project")
    yield from linear("bullets.pool")
    yield from trunk("seat", cfg.seat_blocks)
    yield from linear("private.0")
    yield from linear("private.2")
    yield from trunk("pair", cfg.pair_blocks)
    yield from linear("actor", True)
    if heads:
        yield from linear("utility")
        yield from linear("outcome")


def pack_rows(matrix):
    scales = np.abs(matrix).max(axis=1) / np.float32(127)
    x = matrix / np.where(scales == 0, np.float32(1), scales)[:, None]
    # Match C roundf (halfway away from zero), including all-zero rows.
    mag = np.abs(x)
    whole = np.floor(mag)
    q = np.copysign(whole + (mag - whole >= 0.5), x)
    return q.clip(-127, 127).astype(np.int8), scales.astype("<f4")


def write_weights(path, state, cfg, dtype, legacy, heads=False, profile=None):
    entries = []
    word = {"int8": 1, "float16": 2, "bfloat16": 3, "float32": 4}[dtype]
    with path.open("wb") as out:
        def tensor(name, arr, storage_dtype=None):
            # NumPy sees the raw bfloat16 words as integers. Check their exponent.
            finite = (arr & 0x7f80) != 0x7f80 if storage_dtype == "bfloat16" else np.isfinite(arr)
            if not finite.all():
                raise ValueError(f"non-finite coefficients in {name}")
            entries.append(dict(name=name, shape=list(arr.shape), offset=out.tell(),
                                dtype=storage_dtype or arr.dtype.name, bytes=arr.nbytes))
            out.write(arr.tobytes(order="C"))

        version = 4 if profile is not None else 3 if heads else (1 if legacy else 2)
        out.write(struct.pack("<4sIII", b"KFR2", version, word, cfg.contract_version))
        if not legacy:
            out.write(struct.pack("<6I", cfg.width, cfg.seat_blocks, cfg.pair_blocks,
                                  cfg.bullet_width, cfg.maze_width, int(cfg.gated_norm)))
        for name, value, quantized in actor_tensors(state, cfg, heads):
            if dtype == "int8" and quantized:
                matrix = value.float().numpy()
                if profile is not None:
                    spec = profile[name]
                    mode = {"original": 0, "balanced": 1, "float32": 2, "bfloat16": 3}[spec["mode"]]
                    out.write(struct.pack("<I", mode))
                    if mode == 2:
                        tensor(name, matrix.astype("<f4", copy=False))
                        continue
                    if mode == 3:
                        bits = value.float().bfloat16().view(torch.uint16).numpy()
                        tensor(name, bits.astype("<u2", copy=False), "bfloat16")
                        continue
                    if mode == 1:
                        gain = np.asarray(spec["input_gain"], dtype="<f4")
                        if gain.shape != (matrix.shape[1],) or not (gain > 0).all():
                            raise ValueError(f"invalid input gain for {name}")
                        tensor(name + ".input_gain", gain)
                        matrix = matrix / gain
                if not np.isfinite(matrix).all():
                    raise ValueError(f"non-finite coefficients in {name}")
                q, scales = pack_rows(matrix)
                tensor(name, q)
                tensor(name + ".scale", scales)
            elif dtype == "bfloat16" and quantized:
                # PyTorch rounds float32 to nearest even. Preserve the resulting bits on disk.
                bits = value.float().bfloat16().view(torch.uint16).numpy()
                tensor(name, bits.astype("<u2", copy=False), "bfloat16")
            else:
                size = 2 if dtype == "float16" and not name.startswith("norms.") else 4
                arr = value.float().numpy().astype(f"<f{size}", copy=False)
                if profile is not None and name.endswith(".bias"):
                    spec = profile.get(name.removesuffix(".bias") + ".weight", {})
                    if "bias_delta" in spec:
                        delta = np.asarray(spec["bias_delta"], dtype="<f4")
                        if delta.shape != arr.shape:
                            raise ValueError(f"invalid bias correction for {name}")
                        arr = arr + delta
                tensor(name, arr)
    return entries


def trace_sim(record):
    bank = MazeBank.from_records([record])
    sim = TensorSim(1, bank, device="cpu", dtype=torch.float64)
    sim.set_maze(sim.env_ids, sim.env_ids)
    scale = maze_scale(record["w"], record["h"])
    cells = [[int(t[0] // scale), int(t[1] // scale)] for t in record["tanks"]]
    sim.set_round(sim.env_ids, torch.tensor([cells]),
                  torch.tensor([[t[2] for t in record["tanks"]]], dtype=torch.float64))
    return sim


@torch.inference_mode()
def reference(model, traces, n, heads=False, *, exclude_seeds=(), per_trace=None):
    rows = []
    with traces.open() as file:
        for line in file:
            record = json.loads(line)
            if record.get("seed") in exclude_seeds:
                continue
            indices = None if per_trace is None else set(np.linspace(
                0, len(record["frames"]) - 1, per_trace, dtype=int))
            sim = trace_sim(record)
            feat = tfeat2.FeatureState(sim, contract_version=model.config.contract_version)
            for index, frame in enumerate(record["frames"]):
                if (index % 7 == 0 if indices is None else index in indices):
                    obs = feat.observe(sim)
                    for field in fields(obs):
                        val = getattr(obs, field.name)
                        if val.is_floating_point():
                            setattr(obs, field.name, val.float())
                    evaluation = {}
                    if heads:
                        h, z, shared = model.features(obs)
                        public = model.public_trunk(z, shared)
                        result = model.heads(h, public)
                        logits = result["logits"]
                        evaluation = dict(outcome=result["outcome"][0].softmax(-1).tolist(),
                                          v=result["v"][0].tolist(),
                                          public_logits=model.actor(public)[0].tolist())
                    else:
                        logits, _ = model.act(obs)
                    rows.append({**{field.name: getattr(obs, field.name)[0].tolist()
                                    for field in fields(obs) if field.name != "maze_id"},
                                 **evaluation, "logits": logits[0].tolist(), "frame": index,
                                 "trace_seed": record.get("seed")})
                    if len(rows) == n:
                        return rows
                actions = torch.tensor([frame["a"]])
                sim.step(actions)
                feat.after_step(sim, actions)
    raise ValueError(f"only {len(rows)} reference frames available for {n} requested")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dtype", choices=("float16", "float32", "int8", "bfloat16"), default="float16")
    parser.add_argument("--traces", type=Path, help="Recorded traces for the test reference dump; omit to build only")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--version", help="Model version written into kfnet.json")
    parser.add_argument("--int8-profile", type=Path, help="KFR2 v4 per-layer recipe for a headed int8 export")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--policy", action="store_true", help="Export raw policy weights instead of EMA")
    weights.add_argument("--ema-rival", action="store_true",
                         help="Input is a standalone EMA saved under the rival's policy key")
    parser.add_argument("--build-wasm", action="store_true",
                        help="also build the matching fast kfbot.wasm using the checkpoint's contract")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--heads", action="store_true", help="Include the trained public evaluation heads")
    mode.add_argument("--timing-public-heads", action="store_true",
                      help="Route a checkpoint's outcome weights through the public trunk for timing only")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    data = torch.load(args.checkpoint, weights_only=args.ema_rival, map_location="cpu")
    if args.ema_rival and set(data) != {"config", "contract_version", "policy"}:
        parser.error("--ema-rival requires the standalone {config, contract_version, policy} file")
    key = "policy" if args.ema_rival or args.policy else "ema"
    if data.get(key) is None:
        raise ValueError("missing EMA state (use --policy for the raw policy)")
    cfg = tnet.checkpoint_config(data)
    if cfg.role != "root" or cfg.attention_blocks or "layers.actor.weight" in data[key]:
        raise ValueError("the web bot requires a pooled root before QAT")
    model = tnet.Network(cfg).eval()
    model.load_state_dict({k: v for k, v in data[key].items() if not k.startswith("opponent_critic.")})
    del data
    architecture = {k: getattr(cfg, k) for k in ("width", "seat_blocks", "pair_blocks",
                                                  "bullet_width", "maze_width", "gated_norm")}
    r21 = cfg.contract_version == tobs.VERSION and all(
        v == getattr(tnet.PRESETS["root"], k) for k, v in architecture.items())
    heads = args.heads or args.timing_public_heads
    if args.heads and cfg.outcome_head != "public":
        parser.error("--heads requires a public outcome checkpoint")
    if args.timing_public_heads:
        model.config = replace(cfg, outcome_head="public")
    legacy = not heads and r21 and args.dtype in ("float16", "float32")
    version = args.version or ("R2.1" if r21 else args.checkpoint.stem)
    args.out.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    profile = None
    if args.int8_profile:
        recipe = json.loads(args.int8_profile.read_text())
        names = {name for name, _, dense in actor_tensors(model.state_dict(), cfg, heads) if dense}
        if (args.dtype != "int8" or not args.heads or recipe["checkpoint_sha256"] != digest
                or recipe["checkpoint_key"] != key or set(recipe["layers"]) != names):
            parser.error("int8 profile does not match this headed checkpoint export")
        profile = recipe["layers"]
    entries = write_weights(args.out / "kfnet.bin", model.state_dict(), cfg, args.dtype, legacy, heads, profile)
    metadata = dict(version=version, checkpoint_sha256=digest, weights="policy" if args.policy else "ema",
                    checkpoint_key=key, format=4 if profile is not None else 3 if heads else (1 if legacy else 2),
                    architecture=architecture, contract=cfg.contract_version,
                    checkpoint_outcome_head=cfg.outcome_head, timing_public_heads=args.timing_public_heads,
                    dtype=args.dtype, tensors=entries)
    (args.out / "kfnet.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.build_wasm:
        subprocess.run(["bash", Path(__file__).with_name("build_kfbot.sh"), args.out / "kfbot.wasm", "--fast"],
                       env=dict(os.environ, KF_WASM_CONTRACT=str(cfg.contract_version)), check=True)
    rows = reference(model, args.traces, args.samples, heads) if args.traces else []
    if args.traces:
        (args.out / "reference.json").write_text(json.dumps(rows, allow_nan=False) + "\n")
    print(f"{version} {args.dtype}, {len(entries)} tensors, {len(rows)} reference frames, checkpoint {digest}")


if __name__ == "__main__":
    main()

