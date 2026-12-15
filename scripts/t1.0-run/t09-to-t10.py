"""T0.9 -> T1.0 (the user, 2026-11-28 16:0x Los Angeles): drop the v3 topology inputs and keep training.

    python3 t09-to-t10.py /root/kf/runs/T0.9 /root/kf/runs/T1.0 --hf-prefix models/2026-11-29/T1.0 [--check]

Task 009's mean ablation of T0.9 found that removing both topology groups (TOPO_PUB, 4 columns of pub; TOPO_REL, 8
columns of rel) changes win minus loss by +0.4 (-2.8, +3.6) against the T0.5 parent and T0.8. The ablation set them to
the network's input mean, which is zero after normalisation, so deleting the columns computes exactly that ablated
network. T1.0 is T0.9 as a contract-2 learner: the topology columns are cut from seat.0 and pair.0 (the only layers that
read them; the pooled bullet encoder does not read pub), from the pub and rel input moments, and from rank 0's Adam
moments for those two weights (rank 0's Adam is the one every rank resumes with). Everything else of the committed
generation is kept: the EMA (cut the same way), the league with its v3 snapshots and frozen v3 rivals, every rank's
world, rivals, trap bank and RNG, the step counters and the schedules. The simulator stays on KF_OBS_VERSION=3 (the v3
rivals read the topology columns); a contract-2 network takes the first columns of a v3 observation
(tobs.network_columns).

The output folder gets the converted last.pt (written last), hard links of the generation folder and its policy file,
a copy of .async-snapshots and overrides.json. The source folder is not modified. --check compares the cut layers
with T0.9's on random inputs whose topology columns sit at the mean, and loads both networks strictly.
"""
import argparse
import hashlib
import os
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

GAME = Path(os.environ.get("GAME", "/root/kf/game-t06"))
sys.path.insert(0, str(GAME / "src"))
import tnet  # noqa: E402
import tobs  # noqa: E402

TOPO_PUB, TOPO_REL = len(tobs.TOPO_PUB), len(tobs.TOPO_REL)


def cuts(cfg):
    """Weight name -> (first column, count) of the topology inputs in a contract-3 pooled root."""
    pub2, rel2 = tobs.widths(tobs.VERSION)
    if cfg.attention_blocks or getattr(cfg, "bullet_mode", "pool") == "attn":
        raise ValueError("attention bullet encoders also read pub; not handled")
    bullet_code = 2 * cfg.bullet_width
    return {"seat.0.weight": (pub2, TOPO_PUB), "pair.0.weight": (2 * cfg.width + bullet_code + rel2, TOPO_REL)}


def drop(w, at, count):
    return torch.cat((w[:, :at], w[:, at + count:]), dim=1).contiguous()


def cut_state(state, cfg):
    pub2, rel2 = tobs.widths(tobs.VERSION)
    out = dict(state)
    for name, (at, count) in cuts(cfg).items():
        out[name] = drop(state[name], at, count)
    for block, width in (("pub", pub2), ("rel", rel2)):
        for stat in ("mean", "var"):
            key = f"norms.{block}.{stat}"
            if key in state:
                out[key] = state[key][:width].clone()
    return out


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:  # another filesystem (a test from the disk backup into /dev/shm)
        shutil.copy2(src, dst)


def link_tree(src, dst):
    dst.mkdir()
    for item in sorted(src.iterdir()):
        if item.is_dir():
            link_tree(item, dst / item.name)
        else:
            link(item, dst / item.name)


def check(old, new, cfg_old, cfg_new):
    """The cut seat.0 / pair.0 plus input moments equal T0.9's on inputs whose topology columns are at the mean."""
    torch.manual_seed(0)
    a, b = tnet.Network(cfg_old), tnet.Network(cfg_new)
    strip = lambda s: {k: v for k, v in s.items() if not k.startswith("opponent_critic.")}
    a.load_state_dict(strip(old))
    b.load_state_dict(strip(new))
    pub2, rel2 = tobs.widths(tobs.VERSION)
    n = 64
    worst = 0.0
    with torch.no_grad():
        mean, var = a.norms["pub"].mean, a.norms["pub"].var
        x = mean + var.clamp_min(1e-4).sqrt() * torch.randn(n, mean.numel())
        x[:, pub2:] = mean[pub2:]
        cells = torch.randn(n, cfg_old.maze_width)
        ya = a.seat[0](torch.cat((a.norms["pub"](x), cells), -1))
        yb = b.seat[0](torch.cat((b.norms["pub"](x[:, :pub2]), cells), -1))
        worst = max(worst, (ya - yb).abs().max().item() / ya.abs().max().item())
        mean, var = a.norms["rel"].mean, a.norms["rel"].var
        r = mean + var.clamp_min(1e-4).sqrt() * torch.randn(n, mean.numel())
        r[:, rel2:] = mean[rel2:]
        head = torch.randn(n, 2 * cfg_old.width + 2 * cfg_old.bullet_width)
        g = a.norms["glob"](torch.randn(n, tobs.GLOB))
        ya = a.pair[0](torch.cat((head, a.norms["rel"](r), g), -1))
        yb = b.pair[0](torch.cat((head, b.norms["rel"](r[:, :rel2]), g), -1))
        worst = max(worst, (ya - yb).abs().max().item() / ya.abs().max().item())
    return worst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path, help="T0.9 run folder with a committed last.pt")
    p.add_argument("out", type=Path, help="new run folder (must not exist)")
    p.add_argument("--hf-prefix", required=True, help="Hugging Face folder of the new run")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error(f"{a.out} exists")
    last = a.source / "last.pt"
    state = torch.load(last, map_location="cpu", weights_only=False)
    if state["contract_version"] != tobs.TOPO_VERSION:
        raise ValueError("expected a contract-3 (topology) save")
    cfg_old = tnet.NetConfig(**state["config"])
    cfg_new = replace(cfg_old, contract_version=tobs.VERSION)
    generation, policy_file = state["generation"], state["policy_file"]
    for need in (a.source / generation, a.source / policy_file):
        if not need.exists():
            raise FileNotFoundError(need)

    old_policy, old_ema = state["policy"], state["ema"]
    state["policy"] = cut_state(old_policy, cfg_old)
    state["ema"] = cut_state(old_ema, cfg_old)
    with torch.device("meta"):
        names = [k for k, _ in tnet.Network(cfg_old).named_parameters() if not k.startswith("opponent_critic.")]
    for name, (at, count) in cuts(cfg_old).items():
        slot = state["optimizer"]["state"][names.index(name)]
        for moment in ("exp_avg", "exp_avg_sq"):
            if slot[moment].shape != old_policy[name].shape:
                raise ValueError(f"Adam {moment} of {name} has shape {tuple(slot[moment].shape)}")
            slot[moment] = drop(slot[moment], at, count)
    state["config"] = asdict(cfg_new)
    state["contract_version"] = tobs.VERSION
    state["args"] = dict(state["args"], hf_prefix=a.hf_prefix, out=str(a.out))
    state["converted_from"] = dict(path=str(last), sha256=sha256(last), decisions=state["decisions"],
                                   dropped=dict(pub=list(tobs.TOPO_PUB), rel=list(tobs.TOPO_REL)),
                                   by="tasks/007-t06-2026-11-26/machine/t09-to-t10.py")
    if a.check:
        worst = max(check(old_policy, state["policy"], cfg_old, cfg_new), check(old_ema, state["ema"], cfg_old, cfg_new))
        print(f"check: largest relative difference of the cut layers {worst:.2e}", flush=True)
        if worst > 1e-5:
            raise SystemExit("check failed")

    a.out.mkdir(parents=True)
    link_tree(a.source / generation, a.out / generation)
    link(a.source / policy_file, a.out / policy_file)
    if (a.source / ".async-snapshots").is_dir():
        link_tree(a.source / ".async-snapshots", a.out / ".async-snapshots")
    else:
        print("no .async-snapshots in the source", flush=True)
    if (a.source / "overrides.json").exists():
        shutil.copy2(a.source / "overrides.json", a.out / "overrides.json")
    tmp = a.out / ".last.pt.tmp"
    torch.save(state, tmp)
    tmp.replace(a.out / "last.pt")
    print(f"{last} ({state['decisions']:,} decisions, {generation}) -> {a.out}/last.pt, contract {tobs.VERSION}; "
          f"seat.0 {tuple(state['policy']['seat.0.weight'].shape)}, pair.0 {tuple(state['policy']['pair.0.weight'].shape)}; "
          f"HF {a.hf_prefix}", flush=True)


if __name__ == "__main__":
    main()
