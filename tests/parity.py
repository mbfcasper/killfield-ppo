"""Replay engine traces through src/tsim.py and compare every frame.

    python3 tests/parity.py traces.jsonl [--dtype float64] [--device cpu] [--tol 1e-3]

traces.jsonl comes from `node src/dump_engine.mjs traces`. Every trace becomes one environment: same
maze, same start poses, same button actions each frame. After each step the tank poses, the alive flags,
the bullets (in creation order) and the scoring frame are compared with the engine's. The engine's
numbers are float32 (render buffer), so the tolerance is in pixels and degrees, not bits.

Prints the largest deviation and, for a trace that leaves the tolerance, the first frame that does.
Exit status 1 if any trace diverges.
"""
import argparse, json, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsim import MazeBank, TensorSim, SLOTS, maze_scale  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    records = [json.loads(line) for line in open(args.traces)]
    if args.limit:
        records = records[: args.limit]
    n = len(records)
    bank = MazeBank.from_records(records)
    sim = TensorSim(n, bank, device=args.device, dtype=dtype)
    env = torch.arange(n, device=sim.device)
    sim.set_maze(env, env)
    cells = torch.zeros(n, 2, 2, dtype=torch.long)
    rots = torch.zeros(n, 2, dtype=torch.float64)
    for k, r in enumerate(records):
        scale = maze_scale(r["w"], r["h"])
        for seat in (0, 1):
            x, y, rot = r["tanks"][seat]
            cells[k, seat, 0], cells[k, seat, 1] = int(x // scale), int(y // scale)
            rots[k, seat] = rot
    sim.set_round(env, cells.to(sim.device), rots.to(sim.device))

    length = torch.tensor([len(r["frames"]) for r in records])
    horizon = int(length.max())
    first_bad = [None] * n
    worst = {"pos": 0.0, "rot": 0.0, "bullet": 0.0}
    frames_ok = 0
    scored_frame = torch.full((n,), -1, dtype=torch.long)
    for f in range(horizon):
        actions = torch.full((n, 2), 8, dtype=torch.long)
        for k, r in enumerate(records):
            if f < len(r["frames"]):
                actions[k, 0], actions[k, 1] = r["frames"][f]["a"]
        scored = sim.step(actions.to(sim.device)).cpu()
        scored_frame = torch.where(scored & (scored_frame < 0), torch.tensor(f), scored_frame)
        tx, ty, trot, alive = sim.tx.cpu(), sim.ty.cpu(), sim.trot.cpu(), sim.alive.cpu()
        bpos, bmask = (t.cpu() for t in sim.bullets_in_order())
        for k, r in enumerate(records):
            if f >= len(r["frames"]) or first_bad[k] is not None:
                continue
            fr = r["frames"][f]
            why = None
            for seat in (0, 1):
                ex, ey, erot, ealive = fr["t"][seat]
                dpos = max(abs(float(tx[k, seat]) - ex), abs(float(ty[k, seat]) - ey))
                drot = abs((float(trot[k, seat]) - erot + 180.0) % 360.0 - 180.0)
                if bool(alive[k, seat]) != bool(ealive):
                    why = f"seat {seat} alive {bool(alive[k, seat])} vs engine {bool(ealive)}"
                elif dpos > args.tol or drot > args.tol:
                    why = f"seat {seat} pose off by {dpos:.5f} px, {drot:.5f} deg"
                else:
                    worst["pos"], worst["rot"] = max(worst["pos"], dpos), max(worst["rot"], drot)
            mine = [bpos[k, s].tolist() for s in range(SLOTS) if bool(bmask[k, s])]
            if why is None and len(mine) != len(fr["b"]):
                why = f"{len(mine)} bullets vs engine {len(fr['b'])}"
            if why is None:
                for (mx, my), (ex, ey) in zip(mine, fr["b"]):
                    d = max(abs(mx - ex), abs(my - ey))
                    if d > args.tol:
                        why = f"bullet off by {d:.5f} px"
                        break
                    worst["bullet"] = max(worst["bullet"], d)
            engine_scored = bool(fr["fl"] & 64)
            if why is None and engine_scored != bool(scored[k]):
                why = f"scored {bool(scored[k])} vs engine {engine_scored}"
            if why is None and engine_scored and int(sim.winner[k]) != int(fr["win"]):
                why = f"winner {int(sim.winner[k])} vs engine {int(fr['win'])}"
            if why is None:
                frames_ok += 1
            else:
                first_bad[k] = (f, why)
    bad = [(records[k]["seed"], *first_bad[k]) for k in range(n) if first_bad[k] is not None]
    total = int(length.sum())
    scored_rounds = sum(1 for r in records if r["frames"] and r["frames"][-1]["fl"] & 64)
    print(f"{n} traces, {total} frames, {scored_rounds} rounds scored by the engine; dtype {args.dtype}")
    print(f"frames matching before any divergence: {frames_ok} ({100.0 * frames_ok / max(1, total):.2f} %)")
    print(f"largest deviation among matching frames: tank {worst['pos']:.6f} px, {worst['rot']:.6f} deg, bullet {worst['bullet']:.6f} px")
    print(f"diverged traces: {len(bad)} of {n}")
    for seed, frame, why in bad[:25]:
        print(f"  seed {seed}: frame {frame}: {why}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
