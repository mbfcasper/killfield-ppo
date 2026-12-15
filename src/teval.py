"""Offline evaluation of one network against Neon 3, Neon 3 aggressive and frozen networks on CPU or CUDA.

    python src/teval.py MODEL --mazes EVAL.jsonl [--neon-dir UNPACKED] [--opponent neon3] [--opponent neon3_agg]
        [--opponent R2.1=/root/kf/models/R2.1-v2.pt] [--rounds 2000] [--envs 1000] [--threads 40]
        [--greedy | --move-mode sample|temp:T|sticky:RHO|sticky-ungated:RHO|ar1:ALPHA,TAU,SIGMA]
        [--device cpu|cuda] [--seed 7] [--policy] [--ablate GROUP[,GROUP...]] [--out RESULT.json]

MODEL is a tppo2 checkpoint (a milestone-*m.pt or policy-*m.pt; its EMA weights unless --policy). Each opponent plays
--rounds rounds against it in --envs simultaneous environments of the training simulation (src/tsim.py TensorSim and
src/tfeat2.py features), under the training rules (src/tppo2.py terminal(): a round ends when it is
scored or, still undecided, after --cap frames). Neon opponents run in Node workers (src/tcpurival.py NeonPool on an
unpacked arena page, never committed) and see the float64 mirror of their lanes, as the Neon lanes of training do.

Paired design: round g (g = env + envs x k for an environment's k-th round) is played on maze row g // 2 of --mazes
with the evaluated network in seat g % 2, so every maze is played from both seats and two networks evaluated with the
same arguments meet the same mazes and seats. Use mazes the training never saw (an engine dump of other seeds).

The default draws both joint buttons as in training. Greedy takes the learner's full 18-way argmax. Other modes
draw the learner's movement first and fire conditional on that movement at temperature one. Sticky repeats are
gated by settlement and the dodge/shot tables. Ungated repeats only require a previous frame in this round.
AR(1) perturbs the nine movement logits with round-local noise. Opponent sampling uses the original joint draw.

Feature ablation: --ablate replaces the named input groups (FEATURE_GROUPS: the pub, priv, rel, glob and bullet
column groups of contract 3, "bullets_all", and the composites tables, topology and history) by the network's
training input mean, for the evaluated network only and in both seats' rows; the opponent sees the true inputs.

Speed (measured 2026-11-25 on the vast box's Xeon E7-4860 v2): the tobs v2 tensor features take 2-4 s per frame on
the CPU (src/tfeat2.py survival_features steps the tank carefully over 75 frames), so 2,000 rounds take hours. The
evaluation was set aside (the user); it becomes practical with the v2 features in C (src/kfbot_feat.h, spec step 4)
or on a GPU. --profile prints the milliseconds per phase, --shard I/K and --merge split one evaluation over processes.

The --out JSON includes per opponent the counts of wins, losses, double KOs and undecided rounds from the
evaluated network's side, the score (wins + half the double KOs) / rounds with its standard error, rounds voided by
a Neon desync, seconds, the per-round results by g (for paired comparisons), and both-alive learner persistence
statistics including actual shots and movement entropy in nats.
"""
import argparse
from contextlib import nullcontext
import copy
import hashlib
import json
import math
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

os.environ.pop("KF_FRAME", None)              # the CUDA frame kernels need a GPU; the tensor path runs on the CPU
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch  # noqa: E402

import tobs  # noqa: E402
import tppo2  # noqa: E402
from tcpurival import apply_starts  # noqa: E402
from tnet import MazeCache  # noqa: E402
from tsim import MAX_BULLETS  # noqa: E402

RESULTS = ("win", "loss", "double", "undecided")


def _feature_groups():
    """Input groups the evaluated network can be denied (--ablate), as (block, first column, end column).

    Column positions follow the contract in src/tobs.py; contract 3 appends TOPO_PUB to pub and TOPO_REL to rel."""
    groups = {}
    at = 0
    for name, width in (("state", tobs.PUB_STATE), ("motion", tobs.PUB_MOTION), ("rays", tobs.PUB_RAYS),
                        ("next", tobs.PUB_NEXT), ("place", tobs.PUB_PLACE), ("dodge", tobs.PUB_DODGE),
                        ("shots", tobs.PUB_SHOTS), ("impact", tobs.PUB_IMPACT), ("incoming", tobs.PUB_INCOMING),
                        ("settlement", tobs.PUB_SETTLEMENT), ("snap", tobs.PUB_SNAP),
                        ("topo_pub", len(tobs.TOPO_PUB))):
        groups[name] = [("pub", at, at + width)]
        at += width
    groups["wall_state"] = [("priv", 0, 3)]
    groups["last_action"] = [("priv", 3, tobs.PRIV)]
    groups["rel_core"] = [("rel", 0, tobs.V1_REL)]
    groups["rel_path2"] = [("rel", tobs.V1_REL, tobs.V1_REL + 2)]
    groups["rel_behaviour"] = [("rel", tobs.V1_REL + 2, tobs.REL)]
    groups["topo_rel"] = [("rel", tobs.REL, tobs.REL + len(tobs.TOPO_REL))]
    groups["glob"] = [("glob", 0, tobs.GLOB)]
    groups["bul_basic"] = [("bullets", 0, 7)]
    groups["bul_forecast"] = [("bullets", 7, tobs.V1_BUL)]
    groups["bul_danger"] = [("bullets", tobs.V1_BUL, tobs.BUL)]
    groups["bullets_all"] = [("bullet_mask", 0, 0)]
    composites = dict(tables=("dodge", "shots", "impact", "incoming", "settlement"),
                      topology=("topo_pub", "topo_rel"),
                      history=("motion", "last_action", "rel_behaviour"))
    for name, parts in composites.items():
        groups[name] = [span for part in parts for span in groups[part]]
    return groups


FEATURE_GROUPS = _feature_groups()


def ablate_obs(model, obs, names):
    """A copy of obs with each named group replaced by the network's input mean (zero after normalisation).

    Both seats' rows are replaced, so the evaluated network sees neither its own nor the other tank's values of the
    group; "bullets_all" hides every bullet. The opponent keeps reading the original obs."""
    if not names:
        return obs
    if model.config.contract_version != tobs.TOPO_VERSION:
        raise ValueError("--ablate expects a contract-3 network")
    blocks = {}
    for name in names:
        for block, lo, hi in FEATURE_GROUPS[name]:
            if block == "bullet_mask":
                blocks["bullet_mask"] = torch.zeros_like(obs.bullet_mask)
                blocks["bullets"] = torch.zeros_like(obs.bullets)
                continue
            x = blocks.get(block)
            if x is None:
                x = blocks[block] = getattr(obs, block).clone()
            mean = model.norms[block].mean[lo:hi].to(x.dtype)
            if block == "bullets":
                mask = obs.bullet_mask[..., None]
                x[..., lo:hi] = torch.where(mask, mean, x[..., lo:hi])
            else:
                x[..., lo:hi] = mean
    if "bullet_mask" in blocks:          # hiding every bullet overrides any per-column bullet ablation
        blocks["bullets"] = torch.zeros_like(obs.bullets)
    # A shallow copy keeps the class and, for tnet.BankObservation, its shared bank planes (dataclasses.replace
    # would pass the dense maze view back through the maze setter).
    seen = copy.copy(obs)
    for block, value in blocks.items():
        setattr(seen, block, value)
    return seen


def parse_move_mode(spec):
    if spec == "sample":
        return "sample", ()
    kind, _, args = spec.partition(":")
    try:
        values = tuple(float(v) for v in args.split(","))
    except ValueError:
        values = ()
    if values and all(math.isfinite(v) for v in values):
        if kind in ("temp", "joint") and len(values) == 1 and values[0] > 0:
            return kind, values
        if kind in ("sticky", "sticky-ungated") and len(values) == 1 and 0 <= values[0] <= 1:
            return kind, values
        if kind == "ar1" and len(values) == 3:
            alpha, tau, sigma = values
            if -1 <= alpha <= 1 and tau > 0 and sigma >= 0:
                return kind, values
    raise ValueError(f"invalid --move-mode {spec!r}: expected sample, temp:T, joint:T, sticky:RHO, "
                     "sticky-ungated:RHO or ar1:ALPHA,TAU,SIGMA "
                     "(T and TAU > 0, 0 <= RHO <= 1, |ALPHA| <= 1, SIGMA >= 0)")


def sticky_safe(pub, held):
    # tobs / tfeat2.dodge_table: learner pub[45:81] is 9 x 4. For the held move,
    # columns 0 and 3 are first bullet hit and first wall stop in frames / 48.
    dodge = pub[:, tobs.LEAF_PUB:tobs.LEAF_PUB + tobs.PUB_DODGE].reshape(-1, tobs.MOVES, tobs.DODGE_COLS)
    held_row = dodge[torch.arange(len(pub), device=pub.device), held]
    danger = (held_row[:, 0] <= 8 / tobs.HORIZON) | (held_row[:, 3] <= 8 / tobs.HORIZON)
    # pub[81:146] is 5 x 13. Column 9 is the earliest hit over all nine target moves
    # in frames / 48 (1 for no hit), 12 is ammo at release. Check even with the trigger down.
    shots = pub[:, tobs.V1_PUB - tobs.PUB_SHOTS:tobs.V1_PUB].reshape(-1, tobs.SHOTS, tobs.SHOT_COLS)
    opportunity = (shots[:, :, 9] <= 12 / tobs.HORIZON) & (shots[:, :, 12] > 0.5)
    return ~danger & ~opportunity.any(1)


class LearnerSampler:
    def __init__(self, mode, envs, device, seed, greedy=False):
        self.kind, self.params = mode
        self.greedy = greedy
        self.rows = torch.arange(envs, device=device)
        self.rng = torch.Generator(device=device).manual_seed(seed) if self.kind != "sample" else None
        # Each lane has one learner seat for the whole round. start() clears the row even on a seat swap.
        self.eta = torch.zeros(envs, tobs.MOVES, device=device) if self.kind == "ar1" else None

    def reset(self, ids):
        if self.eta is not None:
            self.eta[ids] = 0

    def draw(self, logits, seats, previous, alive, pub):
        # Preserve the original draw shape, ordering and global RNG consumption for both seats in every mode.
        n = len(seats)
        probs = logits.log_softmax(-1).exp()
        action = torch.multinomial(probs.flatten(0, 1), 1).view(n, 2)
        if self.greedy:
            action[self.rows, seats] = logits[self.rows, seats].argmax(-1)
            return action, logits.new_zeros(n)
        if self.kind == "joint":
            # The browser bot's temperature (src/kfbot_net.h policy_button): all 18 buttons scaled by 1 / T.
            tempered = (logits[self.rows, seats] / self.params[0]).softmax(-1)
            action[self.rows, seats] = torch.multinomial(tempered, 1, generator=self.rng).squeeze(1)
            return action, torch.special.entr(tempered.reshape(n, tobs.MOVES, 2).sum(-1)).sum(-1)
        if self.kind == "sample":
            movement = probs[self.rows, seats].reshape(n, tobs.MOVES, 2).sum(-1)
        else:
            joint = logits[self.rows, seats].reshape(n, tobs.MOVES, 2)
            marginal = joint.logsumexp(-1)
            if self.kind == "ar1":
                alpha, tau, sigma = self.params
                noise = torch.randn(self.eta.shape, device=logits.device, generator=self.rng)
                self.eta.mul_(alpha).add_(noise, alpha=sigma * math.sqrt(1 - alpha**2))
                marginal = (marginal + self.eta) / tau
            elif self.kind == "temp":
                marginal = marginal / self.params[0]
            movement = marginal.softmax(-1)
            if self.kind in ("sticky", "sticky-ungated"):
                held = previous.clamp_min(0)
                eligible = previous >= 0
                if self.kind == "sticky":
                    eligible &= alive & sticky_safe(pub[self.rows, seats], held)
                # Draw directly from (1-rho)*p + rho*delta_held, also the law used for entropy.
                repeat = (eligible * self.params[0]).unsqueeze(1)
                movement = movement * (1 - repeat)
                movement.scatter_add_(1, held[:, None], repeat)
            move = torch.multinomial(movement, 1, generator=self.rng).squeeze(1)
            fire = torch.multinomial(joint[self.rows, move].softmax(-1), 1, generator=self.rng).squeeze(1)
            action[self.rows, seats] = 2 * move + fire
        return action, torch.special.entr(movement).sum(-1)


class Persistence:
    """Keep frame sums in their lanes until the round is accepted. Pool numerators across shards."""

    fields = ("alive_frames", "transitions", "repeats", "throttle_reversals", "turn_reversals", "shots", "entropy_sum")

    def __init__(self, envs, device):
        self.pending = torch.zeros(envs, len(self.fields), device=device, dtype=torch.float64)
        self.total = self.pending.new_zeros(len(self.fields))

    def observe(self, move, previous, alive, shot, entropy):
        transition = alive & (previous >= 0)
        throttle_flip = ((move // 3 - previous // 3).abs() == 2) & transition
        turn_flip = ((move % 3 - previous % 3).abs() == 2) & transition
        self.pending += torch.stack((alive, transition, transition & (move == previous), throttle_flip,
                                     turn_flip, alive & shot, torch.where(alive, entropy, 0.)), dim=1)

    def finish(self, ids, accepted):
        self.total += self.pending[accepted].sum(0)
        self.pending[ids] = 0

    def totals(self):
        return {k: v if k == "entropy_sum" else int(v) for k, v in zip(self.fields, self.total.tolist())}


def persistence_rates(t, rounds):
    def ratio(x, n):
        return x / n if n else None
    frames = t["alive_frames"]
    return dict(repeat_probability=ratio(t["repeats"], t["transitions"]),
                mean_run_length=ratio(frames, frames - t["repeats"]),
                throttle_reversals_per_25=ratio(25 * t["throttle_reversals"], frames),
                turn_reversals_per_25=ratio(25 * t["turn_reversals"], frames),
                shots_per_round=ratio(t["shots"], rounds),
                mean_movement_entropy=ratio(t["entropy_sum"], frames))


class Seats:
    """Which environment plays which round, maze and seat."""

    def __init__(self, envs, rounds, records, offset=0):
        self.envs, self.rounds, self.records, self.offset = envs, rounds, records, offset
        self.count = torch.zeros(envs, dtype=torch.long)     # rounds started per environment
        self.g = torch.full((envs,), -1, dtype=torch.long)   # the round each environment plays (-1: none counted)

    def next(self, ids):
        """Assign each environment its next round; returns (maze rows, learner seats, counted)."""
        ids = ids.cpu()
        g = ids + self.envs * self.count[ids]
        self.count[ids] += 1
        counted = g < self.rounds
        g = g + self.offset
        self.g[ids] = torch.where(counted, g, -1)
        rows = (g // 2) % len(self.records)
        return rows, g % 2, counted


class Timer:
    """Seconds per phase (--profile)."""

    def __init__(self, enabled):
        self.enabled, self.total = enabled, {}

    def __call__(self, name):
        timer = self

        class Span:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                if timer.enabled:
                    timer.total[name] = timer.total.get(name, 0.) + time.perf_counter() - self.t
        return Span()

    def line(self, frames):
        if not self.enabled or not frames:
            return ""
        return "; ms per frame: " + ", ".join(f"{k} {1000*v/frames:.0f}" for k, v in self.total.items())


def merge(paths, out):
    """Sum the shards of one evaluation (same model, mazes and settings)."""
    reports = [json.loads(Path(p).read_text()) for p in paths]
    first = reports[0]
    keys = ("sha256", "weights", "greedy", "mazes_sha256", "rounds", "cap", "seed")
    if (any(r[k] != first[k] for r in reports for k in keys)
            or any(r.get("move_mode", "sample") != first.get("move_mode", "sample") for r in reports)):
        raise ValueError("shards of different evaluations")
    merged = dict(first, shards=len(reports), opponents={})
    for name in first["opponents"]:
        parts = [r["opponents"][name] for r in reports]
        per_round = {g: v for part in parts for g, v in part["per_round"].items()}
        if len(per_round) != sum(len(part["per_round"]) for part in parts):
            raise ValueError(f"overlapping round IDs in {name} shards")
        totals = None
        if any("persistence_totals" in part for part in parts):
            if not all("persistence_totals" in part for part in parts):
                raise ValueError(f"missing persistence totals in {name} shard")
            totals = {k: sum(part["persistence_totals"][k] for part in parts) for k in Persistence.fields}
        merged["opponents"][name] = summarise(per_round, sum(p["voided"] for p in parts),
                                              sum(p["frames"] for p in parts), sum(p["seconds"] for p in parts), totals)
        for k in ("path", "sha256"):
            if k in parts[0]:
                merged["opponents"][name][k] = parts[0][k]
    Path(out).write_text(json.dumps(merged))
    for name, entry in merged["opponents"].items():
        print(line(first["model"], name, entry))


def summarise(per_round, voided, frames, seconds, persistence=None):
    counts = [0, 0, 0, 0]
    for r in per_round.values():
        counts[r] += 1
    total = sum(counts)
    wins, losses, doubles, undecided = counts
    points = [1.0] * wins + [0.0] * losses + [0.5] * doubles + [0.0] * undecided
    mean = sum(points) / max(total, 1)
    var = sum((x - mean) ** 2 for x in points) / max(total - 1, 1)
    entry = dict(rounds=total, **dict(zip(RESULTS, counts)), score=mean, score_se=math.sqrt(var / max(total, 1)),
                 voided=voided, frames=frames, seconds=round(seconds, 1),
                 per_round={str(g): r for g, r in sorted(per_round.items(), key=lambda kv: int(kv[0]))})
    if persistence is not None:
        entry.update(persistence=persistence_rates(persistence, total), persistence_totals=persistence)
    return entry


def line(model, name, e):
    n = max(e["rounds"], 1)
    return (f"{Path(model).name} vs {name}: {e['rounds']} rounds, win {e['win']/n:.1%} loss {e['loss']/n:.1%} "
            f"double {e['double']/n:.1%} undecided {e['undecided']/n:.1%}, score {e['score']:.3f} "
            f"+- {e['score_se']:.3f}, voided {e['voided']}, {e['seconds']:.0f} s")


def load_model(path, prefer_ema, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=False)
    model = tppo2.model_from(data, torch.device(device), prefer_ema=prefer_ema)
    return model.float().eval().requires_grad_(False), data.get("decisions")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def act(model, obs, seats, cache, batch):
    parts = []
    for i in range(0, len(seats), batch):
        idx = slice(i, i + batch)
        logits, _ = model.act(tppo2.take(obs, idx), cache=cache, observer=seats[idx])
        parts.append(logits[:, 0].float())
    return torch.cat(parts)


class RoundRecorder:
    """Buffer counted rounds until settlement so voided games leave no orphan samples."""

    def __init__(self, file, opponent, records, stride):
        self.file, self.opponent, self.records, self.stride = file, opponent, records, stride
        self.pending = {}
        self.last_cells = None

    def observe(self, sim, obs, seats, learner, model, cache, batch):
        active = sim.alive.all(1) & (seats.g >= 0).to(sim.device)
        changed = sim.frame == 0
        if self.last_cells is not None:
            changed |= (obs.cell != self.last_cells).any(1)
        self.last_cells = obs.cell.clone()
        ids = (active & changed).nonzero().flatten()
        positions = torch.column_stack((sim.frame, sim.maze_id, learner, obs.cell))[ids].tolist()
        for g, (frame, maze, seat, a, b) in zip(seats.g[ids.cpu()].tolist(), positions):
            if frame == 0:
                self.pending[g] = dict(maze=maze, seed=self.records[maze]["seed"], seat=seat,
                                       changes=[], samples=[])
            self.pending[g]["changes"].append([frame, a, b])
        take = (active & (sim.frame % self.stride == 0)).nonzero().flatten()
        for chunk in take.split(batch):
            if not len(chunk):
                continue
            # The public head symmetrizes both physical seats. A one-seat forward
            # would incorrectly symmetrize the learner with itself.
            heads = model(tppo2.take(obs, chunk), cache=cache)
            logits = heads["outcome"][torch.arange(len(chunk), device=sim.device), learner[chunk]]
            for g, frame, value in zip(seats.g[chunk.cpu()].tolist(), sim.frame[chunk].tolist(), logits.float().tolist()):
                r = self.pending[g]
                r["samples"].append((frame, r["changes"][-1][1:], value))

    def finish(self, g, result, end, deaths):
        r = self.pending.pop(g)
        samples, changes = r.pop("samples"), r.pop("changes")
        common = dict(r, round=g, opponent=self.opponent, result=result, end=end)
        if result is None:
            self.file.write(json.dumps(dict(common, kind="void")) + "\n")
            return
        for frame, cells, logits in samples:
            self.file.write(json.dumps(dict(common, kind="sample", frame=frame, cells=cells, logits=logits)) + "\n")
        self.file.write(json.dumps(dict(common, kind="end", changes=changes, deaths=deaths)) + "\n")


@torch.no_grad()
def play(model, opponent, a, records, record_file=None, *, persistence=None):
    """One opponent: returns the tally and the per-round results."""
    n = a.envs
    args = Namespace(envs=n, sim_batch=n, seed=a.seed, mazes=a.mazes, maze_limit=0, smoke=False, cap=a.cap,
                     cap_range=None, neon_workers=0, neon_envs_per_worker=1, neon_dir=a.neon_dir,
                     win_seconds=10., win=1., late_win=.5, loss=-1., double_ko=0., undecided=0.)
    dev = torch.device(a.device)
    world = tppo2.new_world(args, dev)
    sim, feat = world[0]
    neon = None
    rival = None
    if opponent["kind"] == "neon":
        os.environ["KF_NEON_KINDS"] = opponent["name"]
        args.neon_workers = math.ceil(n / a.neon_envs_per_worker)
        args.neon_envs_per_worker = a.neon_envs_per_worker
        neon = tppo2.NeonRival(args, world)
        if neon.n != n:
            raise RuntimeError(f"Neon lanes {neon.n} != environments {n}")
        seed_of = {row: record["seed"] for row, record in enumerate(records)}
    else:
        rival, _ = load_model(opponent["path"], prefer_ema=False, device=dev)
    seats = Seats(n, a.rounds // a.shards, records, offset=a.shard * (a.rounds // a.shards))
    timer = Timer(a.profile)
    learner_seat = torch.zeros(n, dtype=torch.long, device=dev)
    caps = torch.full((n,), a.cap, dtype=torch.long, device=dev)
    cache, rival_cache = MazeCache(capacity=4 * n), MazeCache(capacity=4 * n)
    tally = torch.zeros(4, dtype=torch.long)
    per_round = {}
    voided = 0
    sampler = LearnerSampler(parse_move_mode(getattr(a, "move_mode", "sample")), n, dev, a.seed, a.greedy)
    stats = Persistence(n, dev)
    searcher = None
    if getattr(a, "search", ""):
        import tsearch
        searcher = tsearch.Searcher(model, sim, a.search, cache)
    recorder = None
    if record_file is not None:
        recorder = RoundRecorder(record_file, opponent["name"], records, a.record_stride)
        death_frame = torch.full_like(sim.fired, -1)

    def start(ids):
        rows, seat, _ = seats.next(ids)
        learner_seat[ids] = seat.to(dev)
        if neon is not None:
            seeds = [seed_of[int(r)] for r in rows]
            other = 1 - learner_seat
            records_ = neon.pool.begin(ids.tolist(), seeds, other[ids].tolist())
            maze_ids = [neon.pool.maze_ids[s] for s in seeds]
            apply_starts(sim, ids, records_, maze_ids)
            apply_starts(neon.exact, ids, records_, maze_ids)
            neon.seats[ids] = other[ids]
            neon.seeds[ids] = torch.tensor(seeds, dtype=neon.seeds.dtype, device=neon.seeds.device)
        else:
            apply_starts(sim, ids, [records[int(r)] for r in rows], rows.tolist())
        feat.reset(ids)
        sampler.reset(ids)
        if recorder is not None:
            death_frame[ids] = -1

    every = torch.arange(n, device=dev)
    sim.reset(every)
    start(every)
    began = time.time()
    frames = 0
    while (seats.g >= 0).any():
        if neon is not None:
            neon.request()
        with timer("observe"):
            obs = feat.observe(sim)
            if recorder is not None:
                recorder.observe(sim, obs, seats, learner_seat, model, cache, a.batch)
        logits = torch.zeros(n, 2, 18, device=dev)
        with timer("network"):
            seen = ablate_obs(model, obs, getattr(a, "ablate_groups", ()))
            logits[every, learner_seat] = act(model, seen, learner_seat, cache, a.batch)
        with timer("rival"):
            if rival is not None:
                logits[every, 1 - learner_seat] = act(rival, obs, 1 - learner_seat, rival_cache, a.batch)
            else:
                neon.force(logits)
        alive = sim.alive.all(1)
        previous = torch.where(sim.frame > 0, feat.action[every, learner_seat] // 2, -1)
        action, entropy = sampler.draw(logits, learner_seat, previous, alive, obs.pub)
        if searcher is not None:
            searcher.choose(sim, feat, obs, learner_seat, logits[every, learner_seat], action)
        button = action[every, learner_seat]
        # TensorSim._spawn checks the trigger and ammo before advancing any bullets.
        shot = button.remainder(2).bool() & sim.trigger_released[every, learner_seat] & (
            sim.fired[every, learner_seat] < MAX_BULLETS)
        stats.observe(button // 2, previous, alive, shot, entropy)
        bad = []
        if neon is not None:
            bad = sorted(neon.pool.desynced_env_ids)
        with timer("step"):
            scored = sim.step(action)
            if neon is not None:
                neon.mirror(action, scored)
        with timer("after_step"):
            feat.after_step(sim, action)
        done, result, _ = tppo2.terminal(sim, caps, scored, args)
        if recorder is not None:
            death_frame = torch.where(~sim.alive & (death_frame < 0), sim.frame[:, None], death_frame)
        if bad:
            done[bad] = True
        frames += 1
        ids = done.nonzero().flatten()
        if not len(ids):
            continue
        bad_set = set(bad)
        accepted = []
        for i in ids.tolist():
            g = int(seats.g[i])
            if g < 0:
                continue
            if i in bad_set:
                voided += 1
                if recorder is not None:
                    recorder.finish(g, None, int(sim.frame[i]), [])
                continue
            r = int(result[i, learner_seat[i]])
            if recorder is not None:
                recorder.finish(g, r, int(sim.frame[i]), death_frame[i].tolist())
            tally[r] += 1
            per_round[g] = r
            accepted.append(i)
        stats.finish(ids, accepted)
        with timer("reset"):
            sim.reset(ids)
            start(ids)
        if a.progress and frames % a.progress == 0:
            print(f"  {opponent['name']}: frame {frames}, {int(tally.sum())} rounds, {time.time()-began:.0f} s"
                  + timer.line(frames), flush=True)
    if neon is not None:
        neon.close()
    if a.profile:
        print(f"  {opponent['name']}: {frames} frames" + timer.line(frames), flush=True)
    if persistence is not None:
        persistence.update(stats.totals())
    a.search_summary = searcher.summary() if searcher is not None else None
    return tally, per_round, voided, frames, time.time() - began


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?")
    p.add_argument("--mazes", required=True, help="JSONL maze dump (src/dump_engine.mjs), ideally unseen seeds")
    p.add_argument("--neon-dir", help="unpacked arena page (src/unpack_page.mjs)")
    p.add_argument("--opponent", action="append", default=[],
                   help="neon3, neon3_agg, or NAME=CHECKPOINT (a frozen network on the same contract)")
    p.add_argument("--rounds", type=int, default=2000)
    p.add_argument("--envs", type=int, default=1000)
    p.add_argument("--cap", type=int, default=900, help="frames before an unscored round is undecided (training)")
    p.add_argument("--neon-envs-per-worker", type=int, default=64)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--device", default="cpu", help="cpu or cuda (features and networks; Neon workers stay on the CPU with their float64 mirror)")
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--seed", type=int, default=7)
    sampling = p.add_mutually_exclusive_group()
    sampling.add_argument("--greedy", action="store_true", help="the evaluated network plays its most likely button")
    sampling.add_argument("--move-mode", default="sample", metavar="MODE",
                          help="sample, temp:T (movement only), joint:T (all 18 buttons, as the browser bot), "
                               "sticky:RHO, sticky-ungated:RHO or ar1:ALPHA,TAU,SIGMA")
    p.add_argument("--policy", action="store_true", help="the raw policy instead of the EMA")
    p.add_argument("--search", default="", metavar="SPEC",
                   help="play the evaluated network with src/tsearch.py's matrix search (task 010 E1), e.g. k=3,h=4")
    p.add_argument("--fake-quant", action="store_true",
                   help="the evaluated network runs the browser's W8A8 int8 arithmetic (src/kfquant.py)")
    p.add_argument("--fake-quant-float", default=None, metavar="LAYERS",
                   help="with --fake-quant: trunk matrices kept float32 (default: the checkpoint's fake_quant_float)")
    p.add_argument("--progress", type=int, default=0, metavar="FRAMES", help="print progress every FRAMES frames")
    p.add_argument("--profile", action="store_true", help="milliseconds per frame in each phase")
    p.add_argument("--shard", default="0/1", help="I/K: play the I-th of K equal parts of the rounds (merge later)")
    p.add_argument("--merge", nargs="+", metavar="SHARD_JSON", help="sum shard results into --out and stop")
    p.add_argument("--out", type=Path)
    p.add_argument("--record", type=Path, help="write settled frame records and cell changes (JSONL)")
    p.add_argument("--record-stride", type=int, default=8)
    p.add_argument("--ablate", default="", metavar="GROUPS",
                   help="comma-separated input groups the evaluated network sees at their training mean: "
                        + ", ".join(FEATURE_GROUPS))
    if "--merge" in sys.argv:
        a, _ = p.parse_known_args()
        merge(a.merge, a.out)
        return
    a = p.parse_args()
    try:
        parse_move_mode(a.move_mode)
    except ValueError as exc:
        p.error(str(exc))
    if a.record_stride < 1:
        p.error("--record-stride must be positive")
    a.ablate_groups = tuple(g for g in a.ablate.split(",") if g)
    unknown = [g for g in a.ablate_groups if g not in FEATURE_GROUPS]
    if unknown:
        p.error(f"unknown --ablate groups {unknown}; choose from {', '.join(FEATURE_GROUPS)}")
    if not a.model:
        p.error("MODEL is required unless --merge")
    a.shard, _, a.shards = a.shard.partition("/")
    a.shard, a.shards = int(a.shard), int(a.shards or 1)
    if not 0 <= a.shard < a.shards or (a.rounds // a.shards) % 2:
        p.error("--shard I/K needs 0 <= I < K and an even number of rounds per shard")
    if a.record and a.rounds % a.shards:
        p.error("recording needs an equal number of complete seat pairs per shard")
    if a.envs % 2 or a.rounds % 2:
        p.error("--envs and --rounds must be even (both seats of every maze)")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    opponents = []
    for spec in a.opponent or ["neon3"]:
        if spec in ("neon3", "neon3_agg"):
            if not a.neon_dir:
                p.error("Neon opponents need --neon-dir")
            opponents.append(dict(name=spec, kind="neon"))
        else:
            name, _, path = spec.partition("=")
            if not path:
                p.error(f"opponent {spec}: expected neon3, neon3_agg or NAME=CHECKPOINT")
            opponents.append(dict(name=name, kind="net", path=path, sha256=sha256(path)))
    with open(a.mazes) as f:
        records = [json.loads(line) for line in f]
    if a.rounds > 2 * len(records):
        p.error(f"{a.rounds} rounds need {a.rounds // 2} mazes; {a.mazes} has {len(records)}")
    if a.device != "cpu":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    model, decisions = load_model(a.model, prefer_ema=not a.policy, device=a.device)
    if a.fake_quant:
        import kfquant
        if a.fake_quant_float is None:
            data = torch.load(a.model, map_location="cpu", weights_only=False)
            a.fake_quant_float = ",".join(data.get("fake_quant_float") or [])
        a.fake_quant_float = [x for x in a.fake_quant_float.split(",") if x]
        kfquant.apply(model, float_layers=a.fake_quant_float)
    report = dict(model=str(a.model), sha256=sha256(a.model), decisions=decisions,
                  weights="policy" if a.policy else "ema", greedy=a.greedy, move_mode=a.move_mode, mazes=str(a.mazes),
                  mazes_sha256=sha256(a.mazes), rounds=a.rounds, envs=a.envs, cap=a.cap, seed=a.seed,
                  shard=f"{a.shard}/{a.shards}", ablate=list(a.ablate_groups), fake_quant=a.fake_quant,
                  fake_quant_float=a.fake_quant_float if a.fake_quant else None, search=a.search,
                  opponents={})
    if a.record:
        path = Path(f"{a.record}.shard-{a.shard}") if a.shards > 1 else a.record
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
    with (partial.open("w", encoding="utf-8") if a.record else nullcontext()) as file:
        if file is not None:
            names = [opponent["name"] for opponent in opponents]
            file.write(json.dumps(dict(report, kind="header", recorded_opponents=names, stride=a.record_stride)) + "\n")
        for opponent in opponents:
            torch.manual_seed(a.seed)
            totals = {}
            _, per_round, voided, frames, seconds = play(model, opponent, a, records, file, persistence=totals)
            entry = summarise(per_round, voided, frames, seconds, totals)
            if opponent["kind"] == "net":
                entry.update(path=opponent["path"], sha256=opponent["sha256"])
            if getattr(a, "search_summary", None):
                entry["search"] = a.search_summary
            report["opponents"][opponent["name"]] = entry
            print(line(a.model, opponent["name"], entry), flush=True)
    if a.record:
        partial.replace(path)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report))


if __name__ == "__main__":
    main()
