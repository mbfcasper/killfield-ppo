"""Widen and deepen a pooled root network without changing its function (a teacher that starts as the network it
grows from).

    python src/widen.py R3.0-policy.pt R3.0-tobs2.pt --migrate-only
    python src/widen.py R3.0-policy.pt T0.0-init.pt --width 2176 --seat-blocks 6 --pair-blocks 5 [--new-scale 0.1]
    python src/widen.py T0.1-policy.pt T0.2-init.pt --gated-norm      (same size, LayerNorm behind a zero gate)

Every Linear keeps its trained block; the new units get small random incoming weights (--new-scale times the default
initialisation, zero bias) and every weight from a new unit into an old one is zero. So the widened network computes
exactly what the original did (checked by tests/test_widen.py), while the gradients reach the zero weights (they
multiply nonzero new activations), so PPO starts using the extra width at once. The maze and bullet encoders, the
input moments and the heads' outputs keep their sizes; only the trunk width (seat and pair stacks, private
projection, unknown vector) grows. New residual blocks go at the end of the seat and pair stacks with their second
layer zero (weights and bias), so each starts as the identity and learns from the first update.

--gated-norm gives every residual block of the seat and pair stacks a LayerNorm mixed in by a scalar gate
(tnet.NetConfig.gated_norm: h = x + gate (LN(x) - x)): the LayerNorm starts at weight 1 and bias 0 and the gate at
zero, so the network still computes what it did; the gate's gradient is nonzero, so PPO can turn the norm on.

A v1 input is migrated before widening. --migrate-only preserves trunk dimensions and also accepts
floating-point teachers and leaves. The added Moments use explicit defaults (zero mean, unit variance);
the shared count and every v1 statistic are carried over. All new feature columns start at zero weight.

The output is a tppo2 checkpoint (config, policy, ema, decisions, entropy_decay_steps, contract_version), so
`tppo2.py --init-from` continues the run's schedules from it.
"""
import argparse
import hashlib
import os
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import tnet
import tobs


def input_insertions(cfg):
    """Layer name -> (first inserted column, count), before any trunk widening."""
    if cfg.role == "leaf":
        return {}
    bullet_code = cfg.bullet_width * (1 if cfg.attention_blocks else 2)
    added_pub = tobs.PUB - tobs.V1_PUB
    columns = {"seat.0.weight": (tobs.V1_PUB, added_pub),
               "bullets.project.weight": (tobs.V1_BUL, tobs.BUL - tobs.V1_BUL),
               "pair.0.weight": (2 * cfg.width + bullet_code + tobs.V1_REL, tobs.REL - tobs.V1_REL)}
    if cfg.attention_blocks:
        columns["bullets.tank.weight"] = (tobs.V1_PUB, added_pub)
    return columns


def migrate_state(state, cfg):
    """Convert one v1 float policy or EMA, preserving the maze and global input suffixes."""
    migrated = dict(state)
    for name, (at, count) in input_insertions(cfg).items():
        w = state[name]
        migrated[name] = torch.cat((w[:, :at], w.new_zeros(w.size(0), count), w[:, at:]), dim=1)
    if cfg.role != "leaf":
        for block, extra in (("pub", tobs.PUB - tobs.V1_PUB), ("rel", tobs.REL - tobs.V1_REL),
                             ("bullets", tobs.BUL - tobs.V1_BUL)):
            for stat, default in (("mean", 0), ("var", 1)):
                key = f"norms.{block}.{stat}"
                if key in state:
                    old = state[key]
                    migrated[key] = torch.cat((old, old.new_full((extra,), default)))
    return migrated


def column_map(name, cfg_small, cfg_big):
    """For each input column of the small layer, its index in the big layer."""
    w, W = cfg_small.width, cfg_big.width
    if name == "pair.0.weight":
        # Input: [focal (w), other (w), bullet code (2 b), rel, glob] -> the same pieces at the big width.
        rest = 2 * cfg_small.bullet_width + tobs.REL + tobs.GLOB
        return list(range(w)) + list(range(W, W + w)) + list(range(2 * W, 2 * W + rest))
    return None


def topology_checkpoint(data):
    """Warm-start payload. A rival can itself carry a root for its maze encoder."""
    cfg = tnet.checkpoint_config(data)
    if cfg.contract_version != tobs.VERSION:
        raise ValueError("--topology requires a v2 checkpoint")
    pub, rel = tobs.widths(cfg.contract_version, leaf=cfg.role == "leaf")
    pair_offset = 2*cfg.width + cfg.bullet_width*(1 if cfg.attention_blocks else 2) + rel
    insert = {"seat.0.weight": (pub, len(tobs.TOPO_PUB)),
              "pair.0.weight": (pair_offset, len(tobs.TOPO_REL))}
    if cfg.attention_blocks:
        insert["bullets.tank.weight"] = insert["seat.0.weight"]
    result = dict(config=asdict(replace(cfg, contract_version=tobs.TOPO_VERSION)),
                  contract_version=tobs.TOPO_VERSION)
    for key in ("policy", "ema"):
        if key == "ema" and data.get(key) is None:
            continue
        state = dict(data[key])
        if "seat.0.weight" not in state:
            raise ValueError("topology migration requires floating weights; use a QAT rival with its v2 contract")
        for name, (offset, count) in insert.items():
            w = state[name]
            state[name] = torch.cat((w[:, :offset], w.new_zeros(w.size(0), count), w[:, offset:]), dim=1)
        for block, count in (("pub", len(tobs.TOPO_PUB)), ("rel", len(tobs.TOPO_REL))):
            for stat, default in (("mean", 0), ("var", 1)):
                name = f"norms.{block}.{stat}"
                if name in state:
                    old = state[name]
                    state[name] = torch.cat((old, old.new_full((count,), default)))
        result[key] = state
    for key in ("name", "decisions", "entropy_decay_steps"):
        if key in data:
            result[key] = data[key]
    if data.get("maze_root") is not None:
        result["maze_root"] = topology_checkpoint(data["maze_root"])
    rivals = data.get("league", {}).get("rivals", {})
    if rivals:
        result["frozen_rivals"] = {
            slot: topology_checkpoint(rival) if "seat.0.weight" in rival["policy"] else rival
            for slot, rival in rivals.items() if "policy" in rival
        }
    return result


def write_topology(payload, out, rivals_out):
    """Publish complete files only. The learner is the last file made visible."""
    with TemporaryDirectory(dir=out.parent) as scratch:
        staged = Path(scratch) / "learner.pt"
        rivals = payload.pop("frozen_rivals", {}) if rivals_out else {}
        torch.save(payload, staged)
        if rivals_out:
            rivals_out.parent.mkdir(parents=True, exist_ok=True)
            if rivals_out.exists():
                raise FileExistsError(rivals_out)
            with TemporaryDirectory(dir=rivals_out.parent) as tmp:
                directory = Path(tmp) / "rivals"
                directory.mkdir()
                for slot, rival in rivals.items():
                    torch.save(rival, directory / f"rival-{int(slot)}.pt")
                directory.rename(rivals_out)
        os.link(staged, out)


def widen_state(state, cfg_small, cfg_big, new_scale=0.1, seed=0):
    """A state_dict of Network(cfg_big) that computes what Network(cfg_small) with `state` computes."""
    if replace(cfg_small, width=cfg_big.width, seat_blocks=cfg_big.seat_blocks,
               pair_blocks=cfg_big.pair_blocks, gated_norm=cfg_big.gated_norm) != cfg_big:
        raise ValueError("only the width, the number of blocks and the gated norm may change")
    if cfg_small.gated_norm and not cfg_big.gated_norm:
        raise ValueError("the gated norm cannot be removed")
    if cfg_big.width < cfg_small.width or cfg_big.seat_blocks < cfg_small.seat_blocks \
            or cfg_big.pair_blocks < cfg_small.pair_blocks:
        raise ValueError("the network can only grow")
    torch.manual_seed(seed)
    big = tnet.Network(cfg_big).state_dict()
    out = {}
    for name, target in big.items():
        source = state.get(name)
        part = name.split(".")[2] if name.startswith(("seat.", "pair.")) else None
        if source is None and part in ("norm", "gate") and cfg_big.gated_norm:
            # The gated LayerNorm of a block: weight 1, bias 0, gate 0, so h = x.
            fresh = target.to(state["seat.0.weight"].dtype).clone()
            if name.endswith("norm.weight"):
                fresh.fill_(1.0)
            else:
                fresh.zero_()
            out[name] = fresh
            continue
        if source is None:
            # A new residual block (seat.K / pair.K beyond the original stack): x + b(relu(a(x))) with b = 0.
            if part not in ("a", "b"):
                raise ValueError(f"no source tensor for {name}")
            fresh = target.to(state["seat.0.weight"].dtype).clone()
            if name.split(".")[2] == "a" and name.endswith(".weight"):
                fresh.mul_(new_scale)
            else:
                fresh.zero_()
            out[name] = fresh
            continue
        if source.shape == target.shape:
            out[name] = source.clone()
            continue
        fresh = target.to(source.dtype).clone()
        if name == "unknown":
            fresh.zero_()
            fresh[:source.shape[0]] = source
        elif name.endswith(".bias"):
            fresh.zero_()                                   # new units start at zero bias
            fresh[:source.shape[0]] = source
        elif name.endswith(".weight"):
            fresh.mul_(new_scale)                           # new rows: small random incoming weights
            rows = source.shape[0]
            cols = column_map(name, cfg_small, cfg_big)
            fresh[:rows].zero_()                            # old units read no new input ...
            if cols is None:
                fresh[:rows, :source.shape[1]] = source     # ... and their trained weights, unchanged
            else:
                fresh[:rows, cols] = source
        else:
            raise ValueError(f"unexpected tensor {name} {tuple(source.shape)} -> {tuple(target.shape)}")
        out[name] = fresh
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path, help="tppo2 checkpoint (policy-*.pt or a milestone) of a pooled root")
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--migrate-only", action="store_true", help="keep architecture; migrate a v1 checkpoint")
    mode.add_argument("--topology", action="store_true", help="convert a v2 policy, EMA and frozen rivals to v3")
    p.add_argument("--rivals-out", type=Path, help="write embedded neural rivals as separate --rival files")
    p.add_argument("--league-from", type=Path, help="read the matching generation's league from its actors.pt")
    p.add_argument("--width", type=int, default=2176)
    p.add_argument("--seat-blocks", type=int, default=6)
    p.add_argument("--pair-blocks", type=int, default=5)
    p.add_argument("--new-scale", type=float, default=0.1)
    p.add_argument("--gated-norm", action="store_true", help="add a zero-gated LayerNorm to every residual block")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    data = torch.load(a.source, map_location="cpu", weights_only=False)
    if a.topology:
        if a.out.exists():
            p.error("--topology needs a new output path")
        if a.league_from:
            saved = torch.load(a.league_from, map_location="cpu", weights_only=False, mmap=True)
            data["league"] = saved["league"]
        payload = topology_checkpoint(data)
        with a.source.open("rb") as source:
            payload["migrated_from"] = hashlib.file_digest(source, "sha256").hexdigest()
        write_topology(payload, a.out, a.rivals_out)
        return
    if a.rivals_out or a.league_from:
        p.error("--rivals-out and --league-from are used with --topology")
    cfg = tnet.NetConfig(**data["config"])
    version = data["contract_version"]
    if version not in (1, tobs.VERSION):
        raise ValueError(f"unsupported observation contract {version}")
    if a.migrate_only:
        if version != 1:
            p.error("--migrate-only requires a v1 checkpoint")
        big = cfg
    else:
        if cfg.role != "root" or cfg.attention_blocks:
            p.error("trunk widening requires a pooled root")
        big = replace(cfg, width=a.width, seat_blocks=a.seat_blocks, pair_blocks=a.pair_blocks,
                      gated_norm=cfg.gated_norm or a.gated_norm)
    payload = dict(config=asdict(big), contract_version=tobs.VERSION)
    for key in ("policy", "ema"):
        if key == "ema" and data.get(key) is None:
            continue
        state = data[key]
        if "seat.0.weight" not in state:
            raise ValueError("expected a floating-point tnet checkpoint")
        if version == 1:
            state = migrate_state(state, cfg)
        if big != cfg:
            state = widen_state(state, cfg, big, a.new_scale, a.seed)
            if version == 1:
                # Widening seeds fresh rows randomly; zero their new sensor inputs too.
                for name, (at, count) in input_insertions(big).items():
                    state[name][:, at:at+count].zero_()
        payload[key] = state
    for key in ("decisions", "entropy_decay_steps"):
        if key in data:
            payload[key] = data[key]
    with a.source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    payload["widened_from"] = dict(path=str(a.source), sha256=digest, contract_version=version,
                                   width=cfg.width, seat_blocks=cfg.seat_blocks,
                                   pair_blocks=cfg.pair_blocks, gated_norm=cfg.gated_norm,
                                   new_scale=a.new_scale, seed=a.seed)
    torch.save(payload, a.out)
    count = sum(v.numel() for k, v in payload["policy"].items() if not k.startswith("norms."))
    print(f"{a.source.name} ({cfg.width} wide, {cfg.seat_blocks}+{cfg.pair_blocks} blocks) -> {a.out} "
          f"({big.width} wide, {big.seat_blocks}+{big.pair_blocks} blocks, gated norm {big.gated_norm}, "
          f"{count:,} parameters), "
          f"decisions {payload.get('decisions', 0):,}")


if __name__ == "__main__":
    main()
