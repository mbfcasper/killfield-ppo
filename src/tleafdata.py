"""Collect paired public leaf views with Monte Carlo labels from settled rounds.

Each NPZ index is a state. Seat-valued fields have axis 1 in physical seat order.
Shared fields are round (= RNG seed), maze, frame, glob, rival_seat (-1 for self),
perturbed (any earlier exploratory action), to_end and to_first (-1 for a stall).
exploration marks the seat whose current action was overridden. first_who is
-1/0/1/2 for absent/self/opponent/simultaneous. horizon[seat, self_or_opp, k]
uses inclusive upper bounds. embedding holds raw bf16 bits in uint16 storage.
"""
import argparse
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import zipfile
from types import SimpleNamespace

import numpy as np
import torch

import tobs
from tfeat2 import FeatureState, leaf_input
from tnet import MazeCache, Network, checkpoint_config, decision_macs
from tsim import FRAMES_BEFORE_END, FRAMES_FROZEN, MazeBank, TensorSim, norm_rot

HORIZONS = (12, 24, 48, 75)
SETTLEMENT = FRAMES_BEFORE_END - FRAMES_FROZEN


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def load_policy(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Network(checkpoint_config(ck))
    weights = ck.get("ema")
    if weights is None:
        weights = ck["policy"]
    model.load_state_dict({k: v for k, v in weights.items() if not k.startswith("opponent_critic.")})
    return model.to(device).eval()


class Streams:
    """Round seed determines setup and every action draw, independent of recycling order."""
    def __init__(self, sim, cap):
        # At the cap only both-alive rounds stall. A late double KO can add two settlements.
        self.draws = torch.empty((sim.n, cap + 2 * SETTLEMENT + 1, 7), device=sim.device)
        self.rival = sim.frame.new_empty(sim.n)
        self.remaining = sim.frame.new_zeros(sim.n)
        self.branch_seat = sim.frame.new_zeros(sim.n)
        self.perturbed = sim.frame.new_zeros(sim.n, dtype=torch.bool)

    def reset(self, sim, ids, seeds, rival_share):
        # Same uniform maze / two distinct reachable cells / 32 headings as TensorSim.reset.
        mazes, scores, headings, rivals, draws = [], [], [], [], []
        for seed in seeds:
            rng = np.random.default_rng(int(seed))
            mazes.append(rng.integers(len(sim.bank)))
            scores.append(rng.random(tobs.CELLS, dtype=np.float32))
            headings.append(rng.integers(32, size=2))
            rivals.append(rng.integers(2) if rng.random() < rival_share else -1)
            draws.append(rng.random(self.draws.shape[1:], dtype=np.float32))
        def tensor(x):
            return torch.as_tensor(np.asarray(x), device=sim.device)
        maze = tensor(mazes)
        sim.set_maze(ids, maze)
        picks = tensor(scores).masked_fill(~sim.bank.reach[maze], -1).topk(2).indices
        cells = torch.stack((picks // tobs.MAX_H, picks % tobs.MAX_H), -1)
        sim.set_round(ids, cells, norm_rot(tensor(headings).double() * 11.25))
        self.draws[ids] = tensor(draws)
        self.rival[ids] = tensor(rivals)
        self.remaining[ids] = 0
        self.perturbed[ids] = False

    def actions(self, sim, logits, p):
        u = self.draws[sim.env_ids, sim.frame.clamp_max(self.draws.size(1) - 1)]
        probs = logits.float().softmax(-1)
        actions = (u[:, :2, None] >= probs.cumsum(-1)).sum(-1).clamp_max(tobs.ACTIONS - 1)
        start = (self.remaining == 0) & sim.alive.all(1) & (u[:, 2] < p)
        self.branch_seat = torch.where(start, (u[:, 3] * 2).long(), self.branch_seat)
        self.remaining = torch.where(start, 1 + (u[:, 4] * 4).long(), self.remaining)
        seats = torch.arange(2, device=sim.device)
        exploring = (self.remaining[:, None] > 0) & (self.branch_seat[:, None] == seats) & sim.alive
        # All 18 button combinations are legal. The engine handles trigger latch and ammo.
        actions = torch.where(exploring, (u[:, 5:7] * tobs.ACTIONS).long(), actions)
        self.remaining = (self.remaining - 1).clamp_min(0)
        return actions, exploring


class HeldStreams(Streams):
    def __init__(self, sim, cap, branch_p, cold_share, cold_temp, single=False):
        super().__init__(sim, cap)
        self.draws = self.draws.new_empty((*self.draws.shape[:2], 11))
        self.branch_p, self.cold_share, self.cold_temp = branch_p, cold_share, cold_temp
        self.held = torch.zeros_like(sim.fired)
        self.move = torch.zeros_like(sim.fired)
        self.ended = torch.zeros_like(sim.alive)
        self.temperature = sim.tx.new_ones(sim.n)
        self.single = single

    def reset(self, sim, ids, seeds, rival_share):
        super().reset(sim, ids, seeds, rival_share)
        self.held[ids] = 0
        self.ended[ids] = False
        cold = [np.random.default_rng([int(s), 723]).random() < self.cold_share for s in seeds]
        self.temperature[ids] = torch.where(torch.tensor(cold, device=sim.device), self.cold_temp, 1.).to(sim.dtype)

    def actions(self, sim, logits, p):
        u = self.draws[sim.env_ids, sim.frame.clamp_max(self.draws.size(1) - 1)]
        free = ~(self.held.bool() | self.ended).any(1)
        action, legacy = super().actions(sim, logits / self.temperature[:, None, None], p * free)
        eligible = sim.alive.all(1)[:, None] & ~legacy.any(1)[:, None]
        start = eligible & (self.held == 0) & ~self.ended & (u[:, 7:9] < self.branch_p)
        if self.single:
            start &= ~self.perturbed[:, None]
            # One seat starts one hold, even when both draws pass.
            start &= (u[:, 7:9] == u[:, 7:9].amin(1, keepdim=True))
            start[:, 1] &= ~start[:, 0]
        random_action = (u[:, 9:11] * tobs.ACTIONS).long()
        self.move = torch.where(start, random_action // 2, self.move)
        self.held = torch.where(start, 4, self.held)
        held = (self.held > 0) & sim.alive
        action = torch.where(held, torch.where(start, random_action, 2 * self.move), action)
        self.ended = self.held == 1
        self.held = (self.held - 1).clamp_min(0)
        return action, legacy | held


def settled(rows, end, deaths, winners, seed, last_override=None):
    idx = rows["round"] - seed
    frame = rows["frame"]
    d = deaths[idx]
    first = np.where(d < 0, np.iinfo(np.int32).max, d).min(axis=1)
    known = d.max(axis=1) >= 0
    hit = (d == first[:, None]) & known[:, None]
    who = np.where(hit.all(1)[:, None], 2, np.where(hit, 0, 1))
    delta = d - frame[:, None]
    within = (delta[..., None] > 0) & (delta[..., None] <= HORIZONS)
    winner = winners[idx, None]
    outcome = np.where(winner < 2, (winner != rows["seat"]), winner)
    rows.update(outcome=outcome.astype("uint8"), to_end=end[idx] - frame,
                to_first=np.where(known, first - frame, -1).astype("int32"),
                first_who=np.where(known[:, None], who, -1).astype("int8"),
                horizon=np.stack((within, within[:, ::-1]), 2))
    if last_override is not None:
        rows["last_override"] = last_override[idx]
    return rows


def concatenate(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


class Shards:
    def __init__(self, out, split, pairs):
        self.out, self.split, self.limit = out, split, pairs
        self.parts, self.records = [], []
        self.count = 0
        self.prefix = split
        self.started = time.monotonic()
        self.rows = 0

    def append(self, rows):
        offset = 0
        while offset < len(rows["round"]):
            n = min(self.limit - self.count, len(rows["round"]) - offset)
            self.parts.append({k: v[offset:offset+n] for k, v in rows.items()})
            offset += n
            self.count += n
            if self.count == self.limit:
                self.flush()

    def flush(self):
        if not self.count:
            return
        name = f"{self.prefix}-{len(self.records):04d}.npz"
        path = self.out / name
        # Write column-wise to bound peak RAM. Level 1 favours collection throughput.
        with zipfile.ZipFile(path.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            raw_bytes = 0
            for k in self.parts[0]:
                col = np.concatenate([p[k] for p in self.parts])
                raw_bytes += col.nbytes
                with z.open(k + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, col, allow_pickle=False)
        path.with_suffix(".tmp").replace(path)
        counts = sum(np.bincount(p["outcome"][p["outcome"] < 4], minlength=4) for p in self.parts)
        n = 2 * self.count
        self.records.append(dict(file=name, split=self.split, rows=n, raw_bytes=raw_bytes, counts=counts.tolist(),
                                 shares=(counts / n).tolist(), sha256=sha256(path), bytes=path.stat().st_size))
        self.rows += n
        print(f"{name} {self.rows:,} seat rows, {self.rows/(time.monotonic()-self.started):.0f} rows/s", flush=True)
        self.parts.clear()
        self.count = 0


def public_rows(sim, feat, ghosts, obs, rows, cells, heads, public, cap, v3):
    from tkern import leaf_measurements
    from tfeat2 import leaf_v3_measurements
    # The v2 owner kernel indexes its input with a fixed 199-column stride.
    compact = SimpleNamespace(pub=obs.pub[..., :tobs.PUB].contiguous(), bullets=obs.bullets)
    values = leaf_measurements(sim, ghosts, feat.forecast, compact, rows)
    values.update(pub=compact.pub[rows], rel=obs.rel[rows, :, :tobs.REL], glob=obs.glob[rows],
                  bullets=obs.bullets[rows], maze_cells=cells[rows])
    if v3:
        values.update(leaf_v3_measurements(sim, feat, ghosts, obs, rows, cap))
    result = {k: v.half().cpu().numpy() for k, v in values.items()}
    result.update(bullet_mask=obs.bullet_mask[rows].cpu().numpy(), teacher_logits=heads["outcome"].float().cpu().numpy(),
                  embedding=public.bfloat16().contiguous().view(torch.uint16).cpu().numpy(),
                  v=heads["v"].half().cpu().numpy())
    return result


def matrix_actions(logits, obs, history, can_fire, side):
    """Complete rectangular product of legally merged candidates; return physical seat buttons."""
    mass = logits.float().softmax(-1).cpu().numpy()
    pub = obs.cpu().numpy()
    last = history.cpu().numpy()
    legal = can_fire.cpu().numpy()
    result = []
    for lane in range(len(pub)):
        sides = []
        for s in (0, 1):
            prior = mass[lane, s].copy()
            if not legal[lane, s]:
                prior[::2] += prior[1::2]
                prior[1::2] = 0
            dodge = pub[lane, s, 45:81].reshape(9, 4)
            # A stored 48/48 can mean no hit or a last-tick hit. Both rank last in urgency.
            escape = max(range(9), key=lambda m: (48*dodge[m, 0]+.5*dodge[m, 1], prior[2*m]))
            hit = pub[lane, s, 146:191].reshape(5, 9)
            payoff = np.where(hit > 0, 1/np.maximum(1, np.rint(12/np.maximum(hit, .01)-12)), 0).sum(1)
            shot = max(range(9), key=lambda m: (payoff[(1, 0, 2)[m%3]] if m//3==1 else 0, prior[2*m+1]))
            incumbent = int(last[lane, s])
            candidates = [incumbent if legal[lane, s] else incumbent & ~1, 2*escape]
            if legal[lane, s]:
                candidates.append(2*shot+1)
            candidates.extend(np.argsort(-prior, kind="stable").tolist())
            sides.append(list(dict.fromkeys(a for a in candidates if legal[lane, s] or a%2==0))[:side])
        result.extend((a, b) for a in sides[0] for b in sides[1])
    return torch.tensor(result, device=logits.device)


def continuation_draws(seed, frame, count):
    return np.random.default_rng([int(seed), int(frame), 923]).random((count, 2), dtype=np.float32)


def override_boundary(last, frame, exploring, moving):
    """An override selected at t affects the state reached at t+1."""
    return torch.where(moving & exploring.any(1), frame+1, last)


class MatrixFamilies:
    """Batch independent parent snapshots, then fork and settle complete rectangles."""
    def __init__(self, args, teacher, writer):
        self.args, self.teacher, self.writer = args, teacher, writer
        self.roots = []
        self.count = 0

    def add(self, sim, feat, lanes, actions, round_id, source, trap, temperature, cell):
        from ttrapbank import capture
        meta = dict(round=round_id[lanes], source_round=source[lanes], is_trap=trap[lanes],
                    temperature=temperature[lanes], parent_cell=cell[lanes], parent_frame=sim.frame[lanes])
        self.roots.append((capture(sim, feat, lanes), actions, meta))
        self.count += len(lanes)
        if self.count >= self.args.matrix_batch:
            self.flush(sim.bank)

    def flush(self, bank):
        if not self.count:
            return
        from ttrapbank import TrapBank
        states, actions, meta = zip(*self.roots)
        merged = {g: {k: torch.cat([s[g][k] for s in states]) for k in group} for g, group in states[0].items()}
        meta = {k: torch.cat([m[k] for m in meta]) for k in meta[0]}
        args, side = self.args, self.args.matrix_side
        buttons = torch.cat(actions)
        seeds, frames = meta["round"].tolist(), meta["parent_frame"].tolist()
        families = np.array([np.random.default_rng([s, f, 922]).random(2) for s, f in zip(seeds, frames)])
        snapshot = TrapBank(merged)
        for depth in (4, 8):
            for mc in (False, True):
                chosen = np.flatnonzero(((families[:, 0] < .5) == (depth == 4)) &
                                        ((families[:, 1] < args.settle_share) == mc))
                if not len(chosen):
                    continue
                roots = buttons.new_tensor(chosen).repeat_interleave(side**2)
                pairs = buttons.view(-1, side**2, 2)[chosen.tolist()].reshape(-1, 2)
                sim = TensorSim(len(roots), bank, buttons.device)
                sim.copy_envs(roots, sim.env_ids, source=snapshot.sim)
                state = FeatureState(sim, contract_version=tobs.TOPO_VERSION)
                state.copy_envs(roots, sim.env_ids, source=snapshot.history)
                self.roll(sim, state, pairs, {k: v[roots] for k, v in meta.items()}, depth, mc)
        self.count = 0
        self.roots.clear()

    def roll(self, sim, feat, buttons, meta, depth, mc):
        from tfeat2 import ghost_rollouts
        from ttrapbank import HISTORY_FIELDS, TANK_FIELDS
        ids, args, policy = sim.env_ids, self.args, self.teacher
        cache = MazeCache(capacity=sim.n)
        def snapshot(prefix):
            fields = [*TANK_FIELDS, "end_count", "winner", "frozen", "bullet_depth", "frame",
                      *(k for k in vars(sim) if k.startswith("b_") or k in ("bx", "by", "bvx", "bvy"))]
            return {prefix+k: getattr(sim, k).cpu().numpy().copy() for k in fields} | {
                prefix+"history_"+k: getattr(feat, k).cpu().numpy().copy() for k in HISTORY_FIELDS}
        row = snapshot("parent_")
        crossed = torch.zeros_like(ids, dtype=torch.bool)
        death = torch.full_like(buttons, -1)
        def advance(a):
            sim.step(a)
            feat.after_step(sim, a)
            death.copy_(torch.where(~sim.alive & (death < 0), sim.frame[:, None], death))
        for tick in range(depth):
            advance(buttons if tick == 0 else buttons & ~1)
            cell = ((sim.tx/sim.scale[:, None]).floor().long().clamp_min(0).minimum(sim.mw[:, None]-1)*tobs.MAX_H
                    + (sim.ty/sim.scale[:, None]).floor().long().clamp_min(0).minimum(sim.mh[:, None]-1))
            crossed |= (cell != meta["parent_cell"]).any(1)
        ghosts = ghost_rollouts(sim, feat.scratch(sim))
        obs = feat.observe(sim, ghosts=ghosts)
        with torch.autocast(sim.device.type, dtype=torch.bfloat16, enabled=sim.device.type=="cuda"):
            cells = policy.maze_cells(obs, cache)
            h, z, shared = policy.features(obs, maze_cells=cells)
            public = policy.public_trunk(z, shared)
            heads = policy.heads(h, public)
        row.update(public_rows(sim, feat, ghosts, obs, ids, cells, heads, public, args.cap, True))
        row.update(snapshot("child_"))
        row.update({k: v.cpu().numpy() for k, v in meta.items()})
        row.update(action_pair=buttons.cpu().numpy(), depth=np.full(sim.n, depth, np.uint8),
                   crossed=crossed.cpu().numpy(), alive=sim.alive.cpu().numpy().copy(), frame=sim.frame.cpu().numpy().copy(),
                   maze=sim.maze_id.cpu().numpy(), seat=np.tile(np.array([0,1], np.uint8), (sim.n,1)),
                   branch_end=np.ones(sim.n, bool), perturbed=np.ones(sim.n, bool), exploration=np.zeros((sim.n,2), bool),
                   last_override=sim.frame.cpu().numpy().copy(), sampling_weight=np.full(sim.n, 1/args.matrix_side**2))
        if mc:
            k = args.matrix_side**2
            count = args.cap + 2*SETTLEMENT + 2
            draws = np.stack([continuation_draws(s, f, count) for s, f in
                              zip(row["round"][::k], row["parent_frame"][::k])])
            draws = torch.as_tensor(draws, device=sim.device)
            end = torch.full_like(ids, -1)
            winner = torch.full_like(ids, 3)
            for tick in range(count):
                ended = sim.frozen | (sim.alive.all(1) & (sim.frame >= args.cap))
                fresh = ended & (end < 0)
                end[fresh] = sim.frame[fresh]
                winner[fresh & sim.frozen] = sim.winner[fresh & sim.frozen]
                if (end >= 0).all():
                    break
                with torch.autocast(sim.device.type, dtype=torch.bfloat16, enabled=sim.device.type=="cuda"):
                    logits, _ = policy.act(obs, cache)
                probs = (logits.float()/meta["temperature"][:,None,None]).softmax(-1)
                u = draws[:, tick].repeat_interleave(k, dim=0)
                a = (u[..., None] >= probs.cumsum(-1)).sum(-1).clamp_max(tobs.ACTIONS-1)
                advance(a)
                obs = feat.observe(sim)
            else:
                raise RuntimeError("Matrix continuation exceeded settlement bound")
            # Capped lanes keep stepping for batching. Discard any later death.
            d = death.masked_fill(death > end[:, None], -1).cpu().numpy()
            trajectory = row["round"]
            row["round"] = np.arange(sim.n)
            settled(row, end.cpu().numpy(), d, winner.cpu().numpy(), 0)
            row["round"] = trajectory
        else:
            row.update(outcome=np.full((sim.n,2), 255, np.uint8), horizon=np.zeros((sim.n,2,2,4), bool),
                       first_who=np.full((sim.n,2), -1, np.int8), to_first=np.full(sim.n,-1,np.int32),
                       to_end=np.full(sim.n,-1,np.int32))
        self.writer.append(row)


@torch.inference_mode()
def collect(bank, teacher, rival, args, start, rounds, writer, matrix_writer=None):
    device = next(teacher.parameters()).device
    sim = TensorSim(min(rounds, args.envs), bank, device)
    v2 = args.version >= 2
    v3 = args.version == 3
    rng = (HeldStreams(sim, args.cap, args.branch_p, args.cold_share, args.cold_temp, args.single_branch)
           if v2 else Streams(sim, args.cap))
    ids = sim.env_ids
    round_ids = ids.clone()
    active = torch.ones_like(ids, dtype=torch.bool)
    ended = np.full(rounds, -1, np.int32)
    deaths = np.full((rounds, 2), -1, np.int32)
    winners = np.full(rounds, -1, np.int8)
    death_frame = sim.fired.new_full((sim.n, 2), -1)
    last_override = np.full(rounds, -1, np.int32)
    last = torch.full_like(ids, -1)
    rng.reset(sim, ids, range(start, start + sim.n), args.rival_share)
    version = tobs.TOPO_VERSION if v3 else teacher.config.contract_version
    feat = FeatureState(sim, contract_version=version)
    source = ids + start
    is_trap = torch.zeros_like(active)
    matrix_done = torch.zeros_like(active)
    matrix = MatrixFamilies(args, teacher, matrix_writer) if matrix_writer is not None else None
    sampling_phase = torch.zeros_like(ids)
    matrix_draw = sim.tx.new_empty((sim.n, args.cap+1)) if matrix else None
    if args.trap_bank:
        from ttrapbank import TrapBank
        traps = TrapBank.load(args.trap_bank, sha256(args.mazes), (sim, feat))
        if len(traps.records) != traps.size or any("seed" not in r for r in traps.records):
            raise ValueError("Trap starts require the original source seed for every bank snapshot")
        trap_seeds = np.array([r["seed"] for r in traps.records])
        keys = np.unique(trap_seeds)
        cut = min(len(keys)-1, max(1, math.ceil(len(keys)*args.holdout)))
        test = np.isin(trap_seeds, np.random.default_rng(720).permutation(keys)[:cut])
        # A bank source that also occurs in this collection follows its ordinary split.
        overlap = (trap_seeds >= args.seed) & (trap_seeds < args.seed+args.rounds)
        n_test = min(args.rounds-1, math.ceil(args.rounds*args.holdout))
        test[overlap] = trap_seeds[overlap] >= args.seed+args.rounds-n_test
        eligible = np.flatnonzero((test == (writer.split=="holdout")) &
                                  (traps.sim.frame.cpu().numpy() < args.cap) & traps.sim.alive.all(1).cpu().numpy())
        if not len(eligible):
            raise ValueError("No eligible trap sources for this split")

    def reset_tags(lanes, seeds):
        source[lanes] = ids.new_tensor(seeds)
        is_trap[lanes] = matrix_done[lanes] = False
        if args.stratified:
            period = math.lcm(args.combat_stride, args.quiet_stride)
            sampling_phase[lanes] = ids.new_tensor([np.random.default_rng([s, 724]).integers(period) for s in seeds])
        if matrix:
            uniforms = [np.random.default_rng([s, 725]).random(args.cap+1, dtype=np.float32) for s in seeds]
            matrix_draw[lanes] = torch.as_tensor(np.stack(uniforms), device=device)
        if not args.trap_bank:
            return
        dst, src, flips = [], [], []
        for lane, seed in zip(lanes.tolist(), seeds):
            rand = np.random.default_rng([seed, 721])
            if rand.random() < args.trap_share:
                dst.append(lane)
                src.append(rand.choice(eligible))
                flips.append(rand.random() < .5)
        if dst:
            dst = ids.new_tensor(dst)
            traps.restore(sim, feat, ids.new_tensor(src), dst, active.new_tensor(flips))
            source[dst] = ids.new_tensor(trap_seeds[src])
            is_trap[dst] = True
    reset_tags(ids, range(start, start+sim.n))
    cache = MazeCache(capacity=2 * sim.n)
    rival_cache = MazeCache(capacity=2 * sim.n)
    next_id = sim.n
    done_count = 0
    pending = deque()
    while done_count < rounds:
        ghosts = None
        branch_end = torch.zeros_like(active)
        if v2:
            from tfeat2 import ghost_rollouts
            ghosts = ghost_rollouts(sim, feat.scratch(sim))
            branch_end = rng.ended.any(1)
        obs = feat.observe(sim, ghosts=ghosts)
        stride = torch.full_like(ids, args.stride)
        phase = 0
        if args.stratified:
            combat = ((obs.bullets[..., 18] > .25).any((1, 2)) | (obs.rel[:, 0, 2]*12 < 3.5)
                      | obs.rel[:, 0, 11].bool() | (obs.rel[..., 18] < .5).any(1) | (sim.frame >= args.cap-250))
            stride = torch.where(combat, args.combat_stride, args.quiet_stride)
            # A fixed independent uniform phase per trajectory, separate from policy and branch draws.
            phase = sampling_phase
        sampled = (sim.frame + phase) % stride == 0
        take = (active & sim.alive.all(1) & (sampled | branch_end)).nonzero().flatten()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            cells = teacher.maze_cells(obs, cache)
            h, z, shared = teacher.features(obs, maze_cells=cells)
            logits = teacher.actor(h)
            if take.numel():
                public = teacher.public_trunk(z[take], shared[take])
                heads = teacher.heads(h[take], public)
            if rival is not None:
                rival_logits, _ = rival.act(obs, rival_cache)
                seats = torch.arange(2, device=device)
                logits = torch.where(rng.rival[:, None, None] == seats[None, :, None], rival_logits, logits)
        terminal_row = branch_end & (sim.frame >= args.cap) & active & sim.alive.all(1)
        action, exploring = rng.actions(sim, logits, args.explore)
        if v2:
            exploring &= ~terminal_row[:, None]
        if matrix and len(take):
            pick = (~matrix_done[take] & (sim.frame[take]+8 <= args.cap)
                    & (matrix_draw[sim.env_ids[take], sim.frame[take]] < args.matrix_p))
            lanes = take[pick]
            if len(lanes):
                # C's controlled actor sees its latch; the peer actor uses its public trunk.
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
                    priors = logits[lanes].clone()
                    priors[:, 1] = teacher.actor(public[pick, 1])
                pairs = matrix_actions(priors.float()/rng.temperature[lanes, None, None],
                                       obs.pub[lanes], feat.action[lanes],
                                       sim.trigger_released[lanes] & (obs.pub[lanes, :, 5] > 0), args.matrix_side)
                matrix.add(sim, feat, lanes, pairs, round_ids+start, source, is_trap, rng.temperature, obs.cell)
                matrix_done[lanes] = True
        if take.numel():
            if v2:
                part = public_rows(sim, feat, ghosts, obs, take, cells, heads, public, args.cap, v3)
            else:
                part = {k: (v[take] if k == "bullet_mask" else v[take].half()).cpu().numpy()
                        for k, v in leaf_input(obs, cells).items()}
            def host(x):
                return x[take].cpu().numpy()
            part.update(round=host(round_ids) + start,
                        seat=np.broadcast_to(np.arange(2, dtype="uint8"), (len(take), 2)),
                        maze=host(sim.maze_id.int()), frame=host(sim.frame.int()),
                        exploration=host(exploring), perturbed=host(rng.perturbed),
                        rival_seat=host(rng.rival.to(torch.int8)))
            if v2:
                part.update(branch_end=host(branch_end), temperature=host(rng.temperature.half()))
                if v3:
                    part.update(source_round=host(source), is_trap=host(is_trap),
                                sampling_weight=host(torch.where(branch_end, 1, stride)))
            else:
                part.update(embedding=public.bfloat16().contiguous().view(torch.uint16).cpu().numpy(),
                            v=heads["v"].float().cpu().numpy())
                part["teacher"] = heads["outcome"].float().softmax(-1).cpu().numpy()
            pending.append(part)
        # The decision at state t advances the game to boundary t+1.
        moving = active & ~sim.frozen & (sim.end_count != FRAMES_FROZEN+1)
        last = override_boundary(last, sim.frame, exploring, moving)
        rng.perturbed |= exploring.any(1)
        scored = sim.step(action)
        feat.after_step(sim, action)
        death_frame = torch.where((death_frame < 0) & ~sim.alive & ~terminal_row[:, None], sim.frame[:, None], death_frame)
        capped = sim.alive.all(1) & (sim.frame >= args.cap)
        if v2:
            # Sample an exactly-at-cap branch end on the following observation.
            # The batched extra step is discarded for those terminal rows.
            capped &= ~rng.ended.any(1)
        finished = (active & (scored | capped | terminal_row)).nonzero().flatten()
        if finished.numel():
            idx = round_ids[finished].cpu().numpy()
            ended[idx] = (sim.frame[finished] - terminal_row[finished].long()).cpu().numpy()
            deaths[idx] = death_frame[finished].cpu().numpy()
            last_override[idx] = last[finished].int().cpu().numpy()
            winners[idx] = torch.where((scored & ~terminal_row)[finished], sim.winner[finished], 3).cpu().numpy()
            done_count += len(idx)
            while pending and (ended[pending[0]["round"] - start] >= 0).all():
                writer.append(settled(pending.popleft(), ended, deaths, winners, start, last_override))
            reuse = finished[:rounds-next_id]
            active[finished] = False
            if reuse.numel():
                stop = next_id + len(reuse)
                rng.reset(sim, reuse, range(start + next_id, start + stop), args.rival_share)
                feat.reset(reuse)
                reset_tags(reuse, range(start+next_id, start+stop))
                death_frame[reuse] = -1
                last[reuse] = -1
                round_ids[reuse] = torch.arange(next_id, stop, device=device)
                active[reuse] = True
                next_id = stop
    if matrix:
        matrix.flush(bank)
        matrix_writer.flush()
    writer.flush()


def generate(args):
    if args.seed is None:
        args.seed = {1:4100000, 2:5100000, 3:6100000}[args.version]
    if args.explore is None:
        args.explore = 0. if args.version >= 2 else .01
    if args.version != 3 and (args.stratified or args.trap_bank or args.matrix_p or args.single_branch):
        raise ValueError("Optional collection modes require --version 3")
    if (not all(0 <= p <= 1 for p in (args.trap_share, args.matrix_p, args.settle_share))
            or not 2 <= args.matrix_side <= 5 or args.matrix_batch < 1):
        raise ValueError("Invalid matrix dimensions or sampling probabilities")
    if args.single_branch and args.explore:
        raise ValueError("Single held branch requires --explore 0")
    if args.rival and args.matrix_p:
        raise ValueError("Matrix continuations use the teacher for both seats")
    if not (0 <= args.branch_p <= 1 and 0 <= args.cold_share <= 1 and 0 < args.cold_temp < 1):
        raise ValueError("Invalid exploration or cold sampling configuration")
    if args.rival_share is None:
        args.rival_share = .25 if args.rival else 0.
    if min(args.rounds, args.envs, args.cap, args.stride, args.shard_pairs, args.chunk_rounds) < 1 or args.seed < 0:
        raise ValueError("Need positive sizes and a nonnegative seed")
    if not all(0 <= p <= 1 for p in (args.explore, args.rival_share)) or not 0 < args.holdout < 1 or args.rounds < 2:
        raise ValueError("Check probabilities and allow at least two rounds for the split")
    if args.rival_share and not args.rival:
        raise ValueError("--rival-share needs --rival")
    if args.device.startswith("cuda"):
        os.environ.setdefault("KF_FRAME", "kernel")
    device = torch.device(args.device)
    teacher = load_policy(args.policy, device)
    if teacher.config.outcome_head != "public" or teacher.maze_encoder is None:
        raise ValueError("Teacher needs the T0.5 public outcome head and maze encoder")
    rival = load_policy(args.rival, device) if args.rival else None
    bank = MazeBank.from_jsonl(args.mazes, device=device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and not (args.version >= 2 and (out/"collection-progress.json").exists()):
        raise ValueError(f"Need an empty dataset directory: {out}")
    test = min(args.rounds-1, math.ceil(args.rounds * args.holdout))
    train = args.rounds - test
    source = Path(__file__).parent
    revision = args.git_commit or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    manifest = dict(format=f"killfield-leaf-v{args.version}", config=vars(args).copy(), horizons=HORIZONS,
                    teacher_width=teacher.config.width, maze_width=teacher.config.maze_width,
                    checkpoint_sha256=sha256(args.policy), mazes_sha256=sha256(args.mazes),
                    rival_sha256=sha256(args.rival) if rival is not None else None,
                    maze_count=len(bank), git=revision, generator_sha256=sha256(__file__),
                    seed_ranges={}, shards=[])
    if args.version >= 2:
        # Hot maze, public outcome only: remove private MLP and policy/critic
        # from act(), then add the four-logit public readout.
        width = teacher.config.width
        act_macs = decision_macs(teacher.config)[0]
        public_macs = act_macs - 2*(tobs.PRIV*32 + 32*width + width*(tobs.ACTIONS+1-4))
        manifest["teacher_cost"] = dict(parameters=sum(p.numel() for p in teacher.parameters()), macs=public_macs)
        manifest["source_sha256"] = {name: sha256(source/name) for name in
                                     ("tleafdata.py", "tfeat2.py", "ttopo.py", "ttrapbank.py", "tkern.py", "kphys.h",
                                      "tsim.py", "tobs.py", "tnet.py")}
        manifest["trap_sha256"] = sha256(args.trap_bank) if args.trap_bank else None
    progress_path = out/"collection-progress.json"
    identity = json.loads(json.dumps(manifest))
    progress = dict(identity=identity, chunks={})
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["identity"] != identity:
            raise ValueError("Partial collection has a different checkpoint, source or configuration")
    def checkpoint_progress():
        temp = progress_path.with_suffix(".tmp")
        temp.write_text(json.dumps(progress))
        temp.replace(progress_path)
    if args.version >= 2:
        checkpoint_progress()
    elapsed = 0.
    for split, offset, n in (("train", 0, train), ("holdout", train, test)):
        start = args.seed + offset
        manifest["seed_ranges"][split] = [start, start + n]  # half-open
        chunk_size = min(n, args.chunk_rounds) if args.version >= 2 else n
        for offset in range(0, n, chunk_size):
            prefix = f"{split}-{start+offset}" if args.version >= 2 else split
            if prefix not in progress["chunks"]:
                writer = Shards(out, split, args.shard_pairs)
                writer.prefix = prefix
                started = time.monotonic()
                matrix = Shards(out, split, args.shard_pairs) if args.matrix_p else None
                if matrix:
                    matrix.prefix = prefix+"-matrix"
                collect(bank, teacher, rival, args, start+offset, min(n-offset, chunk_size), writer, matrix)
                records = writer.records + ([dict(kind="matrix", **s) for s in matrix.records] if matrix else [])
                progress["chunks"][prefix] = dict(shards=records, seconds=time.monotonic()-started)
                if args.version >= 2:
                    checkpoint_progress()
            chunk = progress["chunks"][prefix]
            manifest["shards"].extend(chunk["shards"])
            elapsed += chunk["seconds"]
    counts = np.sum([s["counts"] for s in manifest["shards"]], axis=0)
    total_rows = sum(s["rows"] for s in manifest["shards"])
    manifest.update(rows=total_rows, shares=(counts / counts.sum()).tolist(), rows_per_second=total_rows/elapsed)
    for field, key in (("disk_bytes_per_row", "bytes"), ("payload_bytes_per_row", "raw_bytes")):
        manifest[field] = sum(s[key] for s in manifest["shards"]) / manifest["rows"]
    print({k: manifest[k] for k in ("disk_bytes_per_row", "payload_bytes_per_row", "rows_per_second")}, flush=True)
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(out / "manifest.json")
    return manifest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "mazes", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--git-commit", help="source revision for deployments copied without .git")
    p.add_argument("--rounds", type=int, default=40000)
    p.add_argument("--version", choices=(1, 2, 3), type=int, default=1)
    p.add_argument("--single-branch", action="store_true")
    p.add_argument("--stratified", action="store_true")
    p.add_argument("--combat-stride", choices=(2, 3, 4), type=int, default=4)
    p.add_argument("--quiet-stride", choices=range(12, 17), type=int, default=16)
    p.add_argument("--trap-bank")
    p.add_argument("--trap-share", type=float, default=.12)
    p.add_argument("--matrix-p", type=float, default=0., help="first eligible sampled root accepted with this probability")
    p.add_argument("--matrix-side", type=int, default=3, help="buttons per side, K = side squared")
    p.add_argument("--matrix-batch", type=int, default=32, help="queue this many parents before forking")
    p.add_argument("--settle-share", type=float, default=.25, help="probability of settling the entire family")
    p.add_argument("--seed", type=int)
    p.add_argument("--branch-p", type=float, default=.002)  # about one held-move branch per seat per round
    p.add_argument("--cold-share", type=float, default=.15)
    p.add_argument("--cold-temp", type=float, default=.5)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--cap", type=int, default=900)
    p.add_argument("--chunk-rounds", type=int, default=5000, help="v2 progress checkpoint interval")
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--shard-pairs", type=int, default=24576)
    p.add_argument("--holdout", type=float, default=.05)
    p.add_argument("--explore", type=float)
    p.add_argument("--rival")
    p.add_argument("--rival-share", type=float, default=None)
    return p


if __name__ == "__main__":
    generate(parser().parse_args())
