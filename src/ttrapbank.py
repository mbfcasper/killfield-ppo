"""Harvest and restore Killfield frame boundaries from frozen self-play or live PPO rollouts."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import torch

from tfeat2 import FeatureState
from tleafdata import Streams, sha256
from tnet import MazeCache
from tsim import MazeBank, TensorSim, MAX_H


HISTORY_FIELDS = ("previous", "motion", "ema", "age", "fired", "action")
TANK_FIELDS = ("tx", "ty", "trot", "alive", "trigger_released", "fired", "hit_something", "wall_sliding")


def lane_fields(sim, feat):
    return dict(sim=sim.lane_tensors(), history={k: getattr(feat, k) for k in HISTORY_FIELDS},
                forecast={k: v for k, v in vars(feat.forecast).items() if k != "t"})


def capture(sim, feat, ids):
    return {group: {k: v[ids].clone() for k, v in tensors.items()}
            for group, tensors in lane_fields(sim, feat).items()}


class TrapBank:
    def __init__(self, states):
        self.states = states
        self.sim = SimpleNamespace(**states["sim"])
        if not hasattr(self.sim, "_continuous_turn"):
            self.sim._continuous_turn = None
        self.history = SimpleNamespace(**states["history"], forecast=SimpleNamespace(**states["forecast"]))
        self.size = len(self.sim.frame)

    @classmethod
    def load(cls, path, digest, world, expected_sha=None):
        sim, feat = world
        with open(path, "rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected_sha and checksum != expected_sha:
                raise ValueError("Resume requires the original trap bank")
            stream.seek(0)
            data = torch.load(stream, map_location="cpu", weights_only=True)
        manifest = data["manifest"]
        if manifest["format"] != 1 or manifest["maze_sha256"] != digest:
            raise ValueError("Trap bank requires the original maze bank in the same order")
        ids = data["states"]["sim"]["maze_id"]
        if not len(ids) or int(ids.min()) < 0 or int(ids.max()) >= len(sim.bank):
            raise ValueError("Trap bank contains no states or uses a maze outside --maze-limit")
        for group, fields in capture(sim, feat, slice(0, 0)).items():
            for name, field in fields.items():
                saved = data["states"][group][name]
                if saved.shape != (len(ids), *field.shape[1:]) or saved.dtype != field.dtype:
                    raise ValueError(f"Incompatible trap bank field {group}.{name}")
        bank = cls({g: {k: v.to(sim.device) for k, v in tensors.items()} for g, tensors in data["states"].items()})
        bank.sha256 = checksum
        bank.records = manifest.get("records", [])
        bank.created = manifest.get("harvested_at", os.path.getmtime(path))
        bank.age_basis = "harvest_completed" if "harvested_at" in manifest else "file_mtime"
        bank.detection_rate = manifest.get("detections_per_1000_scanned_frames")
        bank.rollout_rate = manifest.get("detections_per_1000_rollout_frames")
        return bank

    def restore(self, sim, feat, src, dst, swap):
        sim.copy_envs(src, dst, source=self.sim)
        feat.copy_envs(src, dst, source=self.history)
        flipped = dst[swap]
        for field in [*(getattr(sim, k) for k in TANK_FIELDS), *(getattr(feat, k) for k in HISTORY_FIELDS)]:
            field[flipped] = field[flipped].flip((1,))
        if sim._continuous_turn is not None:
            sim._continuous_turn[flipped] = sim._continuous_turn[flipped].flip((1,))
        # Slots and forecast trajectories keep their creation order. Only ownership changes.
        sim.b_owner[flipped] = 1 - sim.b_owner[flipped]
        winner = sim.winner[flipped]
        sim.winner[flipped] = torch.where((winner == 0) | (winner == 1), 1 - winner, winner)

    def reset(self, sim, feat, done, share, tags):
        """Install selected trap starts and return the remaining ordinary reset mask."""
        tags.masked_fill_(done, False)
        if share:
            chosen = done & (torch.rand(sim.n, device=sim.device, generator=sim.gen) < share)
            dst = chosen.nonzero().flatten()
            if len(dst):
                src = torch.randint(self.size, dst.shape, device=sim.device, generator=sim.gen)
                swap = torch.rand(dst.shape, device=sim.device, generator=sim.gen) < .5
                self.restore(sim, feat, src, dst, swap)
                tags[dst] = True
            return done & ~chosen
        return done


KINDS = ("pre-entry", "inside")


class TrapRing:
    """One kind's fixed-size FIFO. GPU copies go straight into contiguous pinned slices."""

    def __init__(self, capacity, sim, feat):
        self.capacity = capacity
        host = dict(device="cpu", pin_memory=sim.device.type == "cuda")
        self.states = {g: {k: torch.empty((capacity, *v.shape[1:]), dtype=v.dtype, **host)
                           for k, v in fields.items()} for g, fields in lane_fields(sim, feat).items()}
        self.seats = torch.empty(capacity, dtype=torch.uint8, **host)
        self.born = torch.empty(capacity, dtype=torch.float64, **host)
        self.size = self.next = 0
        self.row_bytes = 9 + sum(v[0].numel() * v.element_size()
                                 for fields in self.states.values() for v in fields.values())

    def append(self, sim, feat, lanes, seats):
        lanes, seats = lanes[-self.capacity:], seats[-self.capacity:]
        fields = lane_fields(sim, feat)
        pos = 0
        while pos < len(lanes):
            count = min(len(lanes) - pos, self.capacity - self.next)
            dst = slice(self.next, self.next + count)
            batch = lanes[pos:pos + count]
            for group, tensors in fields.items():
                for name, v in tensors.items():
                    self.states[group][name][dst].copy_(v[batch], non_blocking=True)
            self.seats[dst].copy_(seats[pos:pos + count].byte(), non_blocking=True)
            self.born[dst] = time.time()
            self.next = (self.next + count) % self.capacity
            self.size = min(self.capacity, self.size + count)
            pos += count

    def snapshot(self):
        # Clone the occupied prefix. Serializing a view would write its entire storage.
        return dict(size=self.size, next=self.next, capacity=self.capacity,
                    states={g: {k: v[:self.size].clone() for k, v in fields.items()}
                            for g, fields in self.states.items()},
                    seats=self.seats[:self.size].clone(), born=self.born[:self.size].clone())

    def load(self, saved):
        if self.capacity != saved["capacity"]:
            raise ValueError("Resume requires the same online trap bank size")
        self.size, self.next = saved["size"], saved["next"]
        for g, fields in self.states.items():
            for k, v in fields.items():
                v[:self.size].copy_(saved["states"][g][k])
        self.seats[:self.size].copy_(saved["seats"])
        self.born[:self.size].copy_(saved["born"])

    def restore(self, sim, feat, indices, dst, swap):
        states = {g: {k: v[indices].to(sim.device, non_blocking=True) for k, v in fields.items()}
                  for g, fields in self.states.items()}
        TrapBank(states).restore(sim, feat, sim.env_ids[:len(dst)], dst, swap)
        return self.seats[indices].to(sim.device), self.born[indices]


class TrapCurriculum:
    """Rank-local sampler and harvester. One clock tick is a full rollout frame across all shards."""

    def __init__(self, args, world, file_bank, saved=None):
        self.args = args
        sim, feat = world[0]
        self.file = file_bank
        self.file_counts = {}
        self.file_births = None
        if self.file is not None:
            records = self.file.records
            if not records:
                records = [{}] * self.file.size  # legacy tensor-only banks have no role annotations
            if len(records) != self.file.size:
                raise ValueError("File bank records and states have different lengths")
            self.file_seats = torch.tensor([r.get("seat", 2) for r in records], dtype=torch.uint8, device=sim.device)
            self.file_counts = {k: sum(r.get("kind") == k for r in records) for k in KINDS}
            missing = self.file.size - sum(self.file_counts.values())
            if missing:
                self.file_counts["unknown"] = missing
            if all("captured_at" in r for r in records):
                self.file_births = torch.tensor([r["captured_at"] for r in records], dtype=torch.float64)
                self.file.age_basis = "capture"
        self.rings = []
        self.role = torch.zeros(args.envs, device=sim.device, dtype=torch.uint8)
        self.taken = torch.zeros_like(self.role, dtype=torch.int32)
        self.tick = self.update = self.cursor = 0
        self.ready_update = None
        self.every = args.trap_scan_every
        self.lanes = min(args.trap_scan_lanes or args.envs, args.envs)
        self.base_every, self.base_lanes = self.every, self.lanes  # the configured scan, which a throttle returns to
        if args.trap_source != "file":
            import ttopo
            ttopo.tables(sim)  # prepare geometry before the first timed rollout
            self.rings = [TrapRing(n, sim, feat) for n in
                          ((args.trap_bank_size + 1) // 2, args.trap_bank_size // 2)]
        if not saved and self.rings and self.file is not None and getattr(args, "trap_preload", False):
            self.preload()
        if saved:
            if saved["source"] != args.trap_source:
                raise ValueError("Resume requires the same trap source")
            for name in ("tick", "update", "cursor", "ready_update", "every", "lanes"):
                setattr(self, name, saved[name])
            self.role.copy_(saved["role"])
            self.taken.copy_(saved["taken"])
            for ring, image in zip(self.rings, saved["rings"], strict=True):
                ring.load(image)
        self.begin_report()

    def preload(self):
        """Fill each kind's ring with the file bank's states of that kind (the user, 2026-11-27: put the
        harvested 20k into the online bank, mixed mode). Online harvests then replace them first in, first out."""
        records = self.file.records or [{}] * self.file.size
        for ring, kind in zip(self.rings, KINDS, strict=True):
            idx = torch.tensor([i for i, r in enumerate(records) if r.get("kind") == kind], dtype=torch.long)
            idx = idx[-ring.capacity:]
            n = len(idx)
            if not n:
                continue
            for g, fields in ring.states.items():
                for k, v in fields.items():
                    v[:n].copy_(self.file.states[g][k][idx.to(self.file.states[g][k].device)].cpu())
            ring.seats[:n].copy_(self.file_seats[idx.to(self.file_seats.device)].cpu())
            ring.born[:n] = (self.file_births[idx] if self.file_births is not None
                             else torch.full((n,), float(self.file.created), dtype=torch.float64))
            ring.size, ring.next = n, n % ring.capacity
        if sum(r.size for r in self.rings) >= self.args.trap_online_min:
            self.ready_update = 0

    def state(self):
        return dict(source=self.args.trap_source, tick=self.tick, update=self.update, cursor=self.cursor,
                    ready_update=self.ready_update, every=self.every, lanes=self.lanes, role=self.role,
                    taken=self.taken, rings=[r.snapshot() for r in self.rings])

    def begin_report(self):
        self.seconds = 0.
        self.wait_seconds = 0.
        self.scanned = self.detected = 0
        self.samples = [0, 0]
        self.age_seconds = [0., 0.]

    def scan(self, world, cells, tags):
        if self.tick % self.every == 0:
            if cells.is_cuda:
                # The previous observe can still be queued. Measure its drain
                # separately from this scan's kernels, packing, and D2H transfers.
                waiting = time.perf_counter()
                torch.cuda.current_stream(cells.device).synchronize()
                self.wait_seconds += time.perf_counter() - waiting
            started = time.perf_counter()
            # Rotate over the lanes actually present (the shards' sum), not the configured --envs.
            total = sum(sim.n for sim, _ in world)
            start = self.cursor % total
            stop = start + min(self.lanes, total)
            spans = [(start, min(stop, total))]
            if stop > total:
                spans.append((0, stop - total))
            # Spans outermost, so a wrapped budget visits the tail before restarting at lane 0.
            for start_lane, stop_lane in spans:
                offset = 0
                for sim, feat in world:
                    lo, hi = max(start_lane, offset), min(stop_lane, offset + sim.n)
                    if lo < hi:
                        self.scan_shard(sim, feat, sim.env_ids[lo-offset:hi-offset],
                                        cells[lo:hi], tags[lo:hi], offset)
                    offset += sim.n
            if cells.is_cuda:
                torch.cuda.current_stream(cells.device).synchronize()  # publish all pinned writes before sampling
            self.seconds += time.perf_counter() - started
            self.cursor = stop % total
        self.tick += 1

    def scan_shard(self, sim, feat, lanes, cells, tags, offset):
        import ttopo
        live = sim.alive[lanes].all(1) & ~sim.frozen[lanes] & (sim.end_count[lanes] < 0)
        if not self.args.trap_scan_starts:
            live &= ~tags
        rows = (live & (self.taken[offset + lanes] < self.args.trap_per_round)).nonzero().flatten()
        if not len(rows):
            return
        lanes = lanes[rows]
        mouth, inside = ttopo.trap_flags(sim, lanes, cells[rows])
        self.scanned += len(lanes)
        hit = (mouth | inside).any(1)
        self.detected += int(hit.sum())
        # At most one state per boundary. Prefer the rarer mouth if both predicates hold.
        pre = mouth.any(1)
        for ring, matches, mask in zip(self.rings, (mouth, inside), (pre, ~pre), strict=True):
            rows = (hit & mask).nonzero().flatten()
            if len(rows):
                ids = lanes[rows]
                tie_seat = (ids + offset + self.tick // self.every) % 2
                seats = torch.where(matches[rows, tie_seat], tie_seat, 1 - tie_seat)
                ring.append(sim, feat, ids, seats)
                self.taken[offset + ids] += 1
        if self.ready_update is None and sum(r.size for r in self.rings) >= self.args.trap_online_min:
            self.ready_update = self.update

    def online_share(self):
        if not any(r.size for r in self.rings):
            return 0.
        if self.file is None:
            return 1.
        if self.ready_update is None:
            return 0.
        ramp = self.args.trap_online_ramp
        progress = min(1., (self.update - self.ready_update) / ramp) if ramp else 1.
        return progress * self.args.trap_online_share

    def reset(self, sim, feat, done, share, tags, offset):
        section = slice(offset, offset + sim.n)
        tags.masked_fill_(done, False)
        self.role[section].masked_fill_(done, 0)
        self.taken[section].masked_fill_(done, 0)
        weight = self.online_share()
        if not share or (self.file is None and not weight):
            return done
        chosen = done & (torch.rand(sim.n, device=sim.device, generator=sim.gen) < share)
        dst = chosen.nonzero().flatten()
        if not len(dst):
            return done
        # Preserve the file trainer's index-then-swap RNG sequence throughout warm-up.
        online = None
        if 0 < weight < 1:
            online = torch.rand(len(dst), device=sim.device, generator=sim.gen) < weight
        if self.file is not None and weight < 1:
            ids = dst if online is None else dst[~online]
            if len(ids):
                src = torch.randint(self.file.size, ids.shape, device=sim.device, generator=sim.gen)
                flips = torch.rand(ids.shape, device=sim.device, generator=sim.gen) < .5
                self.file.restore(sim, feat, src, ids, flips)
                seats = self.file_seats[src]
                self.role[offset + ids] = torch.where(seats < 2, 1 + (seats ^ flips.byte()), 5)
                self.samples[0] += len(ids)
                now = time.time()
                if self.file_births is None:
                    self.age_seconds[0] += len(ids) * max(0., now - self.file.created)
                else:
                    self.age_seconds[0] += float((now - self.file_births[src.cpu()]).clamp_min(0).sum())
        if self.rings and weight:
            ids = dst if online is None else dst[online]
            flips = torch.rand(ids.shape, device=sim.device, generator=sim.gen) < .5
            # Sample uniformly across occupied slots (capacity is split equally by kind).
            sizes = [r.size for r in self.rings]
            src = torch.randint(sum(sizes), ids.shape, device=sim.device, generator=sim.gen)
            for j, (ring, mask) in enumerate(zip(self.rings, (src < sizes[0], src >= sizes[0]), strict=True)):
                targets, turn = ids[mask], flips[mask]
                if len(targets):
                    indices = (src[mask] - (sizes[0] if j else 0)).cpu()
                    seats, born = ring.restore(sim, feat, indices, targets, turn)
                    self.role[offset + targets] = 3 + (seats ^ turn.byte())
                    self.samples[1] += len(targets)
                    self.age_seconds[1] += float((time.time() - born).clamp_min(0).sum())
        tags[dst] = True
        return done & ~chosen

    def report(self, buf, rollout_seconds):
        # 1/2 = file seat 0/1, 3/4 = online seat 0/1, 5 = file with unknown seat.
        role = buf.trap_role.long()
        result = buf.result.gather(-1, ((role - 1) % 2).unsqueeze(-1)).squeeze(-1)
        scored = (role > 0) & buf.done & (result >= 0)
        keys = (role - 1).clamp_min(0) // 2 * 4 + result.clamp_min(0)
        totals = role.new_zeros(12)
        totals.scatter_add_(0, keys.flatten(), scored.long().flatten())
        fraction = self.seconds / max(rollout_seconds, 1e-9)
        row = dict(local_update=self.update + 1, scan_seconds=self.seconds, pre_scan_wait_seconds=self.wait_seconds,
                   scan_fraction=fraction, scanned_lane_frames=self.scanned,
                   scan_every=self.every, scan_lanes=self.lanes, online_share=self.online_share())
        file_scores, online_scores, unknown = totals.view(3, 4).tolist()
        for i, (source, scores) in enumerate(zip(("file", "online"), (file_scores, online_scores), strict=True)):
            kinds = self.file_counts if i == 0 else {k: r.size for k, r in zip(KINDS, self.rings)}
            win, loss, dko, undecided = scores
            row[source] = dict(fill=sum(kinds.values()), kinds=kinds, samples=self.samples[i],
                               mean_sample_age_seconds=self.age_seconds[i]/self.samples[i] if self.samples[i] else None,
                               trapped=dict(win=win, loss=loss, double_ko=dko, undecided=undecided),
                               pressing=dict(win=loss, loss=win, double_ko=dko, undecided=undecided))
        row["file"].update(age_basis=self.file.age_basis if self.file else None, unknown_role_rounds=sum(unknown),
                           detections_per_1000_rollout_frames=self.file.rollout_rate if self.file else None,
                           detections_per_1000_scanned_frames=self.file.detection_rate if self.file else None)
        row["online"].update(age_basis="capture", bytes_per_state=self.rings[0].row_bytes if self.rings else 0,
                             allocated_bytes=sum(r.row_bytes*r.capacity for r in self.rings),
                             detections_per_1000_scanned_frames=1000*self.detected/self.scanned if self.scanned else None,
                             detections_per_1000_rollout_frames=1000*self.detected / buf.done.numel())
        if fraction > .03:
            if self.lanes > 1:
                self.lanes = max(1, int(self.lanes * .024 / fraction))
            else:
                self.every *= 2
            row["throttled"] = dict(next_scan_every=self.every, next_scan_lanes=self.lanes)
        elif fraction < .01 and (self.every > self.base_every or self.lanes < self.base_lanes):
            # Step back toward the configured scan once it is cheap again (the user, 2026-11-27): the reverse order of
            # the throttle, one step per update, so a cost that returns is caught between 1 % and 3 %. On the shared
            # 4090 box the slow GPU 0 throttled rank 0 to 1 lane every 32 frames in its first updates and, without
            # this, never scanned more.
            if self.every > self.base_every:
                self.every = max(self.base_every, self.every // 2)
            else:
                self.lanes = min(self.base_lanes, 2 * self.lanes)
            row["recovered"] = dict(next_scan_every=self.every, next_scan_lanes=self.lanes)
        self.update += 1
        self.begin_report()
        return row


def criteria(maze, focal, other):
    best, *_, pocket = maze.relation(focal, other)
    mouth = (focal in maze.junction and maze.distances(focal).get(other, 999) <= 4
             and any(len(part) >= 3 and maze.mouths[part] == (focal,)
                     for c in maze.adj[focal] if (part := maze.passage.get(c)) is not None))
    return mouth, pocket < .5 or (focal in maze.passage and best <= 0), pocket < .5


def reference_mazes(path):
    # Keep the task's reference definition as the oracle, including its peeled 2-core junctions.
    import importlib.util
    tasks = Path(__file__).resolve().parents[1] / "tasks"
    module_path, = tasks.glob("**/005-search-plan-2026-11-24/leaf-v2/topology.py")
    spec = importlib.util.spec_from_file_location("trap_reference_topology", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with open(path) as stream:
        records = list(stream)

    @lru_cache(maxsize=512)
    def maze(index):
        return module.Maze(json.loads(records[index]))
    return maze


@torch.inference_mode()
def harvest(args):
    from tppo2 import checkpoint_ema
    if args.out.exists():
        raise FileExistsError(args.out)
    policy = checkpoint_ema(args.checkpoint, args.device).eval()
    bank = MazeBank.from_jsonl(args.mazes).to(args.device)
    maze = reference_mazes(args.mazes)
    sim = TensorSim(min(args.envs, args.rounds), bank, args.device)
    rng = Streams(sim, args.cap)
    seeds = list(range(args.seed, args.seed + sim.n))
    rng.reset(sim, sim.env_ids, seeds, 0.)
    feat = FeatureState(sim)
    cache = MazeCache(capacity=2 * sim.n)
    next_seed = seeds[-1] + 1
    stop = args.seed + args.rounds
    quota = {"pre-entry": (args.states + 1) // 2, "inside": args.states // 2}
    counts = dict.fromkeys(quota, 0)
    records, samples, history = [], [], []
    taken = [set() for _ in seeds]
    previous = {}
    tick = 0
    scanned = detections = rollout_frames = 0
    while any(s < stop for s in seeds) and counts != quota:
        rollout_frames += sum(s < stop for s in seeds)
        obs = feat.observe(sim)
        if tick % 8 == 0:
            scan_time = time.time()
            current = capture(sim, feat, slice(None))
            rows = torch.column_stack((sim.maze_id, sim.frame, sim.alive.all(1), obs.cell)).tolist()
            old = history.pop(0) if len(history) == 3 else None
            pockets = {}
            for lane, (mid, frame, alive, a, b) in enumerate(rows):
                seed = seeds[lane]
                used = taken[lane]
                if seed >= stop or not alive or len(used) >= args.per_round:
                    continue
                scanned += 1
                detected = False
                cells = (divmod(a, MAX_H), divmod(b, MAX_H))
                for side in (seed % 2, 1 - seed % 2):
                    mouth, inside, pocket = criteria(maze(mid), cells[side], cells[1 - side])
                    detected |= mouth or inside
                    key = (seed, side)
                    pockets[key] = pocket
                    # The onset since the previous negative is 17–24 frames after the saved boundary.
                    candidates = []
                    if pocket and previous.get(key) is False and old and old[1].get(key) is False:
                        candidates.append(("pre-entry", frame - 24, old[0], "before-pocket"))
                    if mouth:
                        candidates.append(("pre-entry", frame, current, "mouth"))
                    if inside:
                        candidates.append(("inside", frame, current, "inside"))
                    for kind, at, source, reason in candidates:
                        if len(used) >= args.per_round or at in used or counts[kind] >= quota[kind]:
                            continue
                        samples.append({g: {k: v[lane].to("cpu", copy=True) for k, v in fields.items()}
                                        for g, fields in source.items()})
                        records.append(dict(seed=seed, maze=mid, frame=at, seat=side, kind=kind, reason=reason,
                                            captured_at=old[2] if reason == "before-pocket" else scan_time))
                        counts[kind] += 1
                        used.add(at)
                detections += int(detected)
            history.append((current, pockets, scan_time))
            previous = pockets
        with torch.autocast(sim.device.type, dtype=torch.bfloat16, enabled=sim.device.type == "cuda"):
            logits, _ = policy.act(obs, cache)
        action, _ = rng.actions(sim, logits, 0.)
        scored = sim.step(action)
        feat.after_step(sim, action)
        ended = (scored | (sim.frame >= args.cap) | ~sim.alive.all(1)).nonzero().flatten()
        if len(ended):
            fresh = []
            for lane in ended.tolist():
                seeds[lane] = next_seed
                next_seed += int(next_seed < stop)
                fresh.append(seeds[lane])
                taken[lane].clear()
            rng.reset(sim, ended, fresh, 0.)
            feat.reset(ended)
        tick += 1
    if counts != quota:
        raise ValueError(f"Seed budget exhausted: found {counts}, requested {quota}")
    manifest = dict(format=1, counts=counts, records=records, checkpoint_sha256=sha256(args.checkpoint),
                    maze_sha256=sha256(args.mazes), seed_first=args.seed, seed_stop=next_seed,
                    stride=8, cap=args.cap, per_round=args.per_round, harvested_at=time.time(),
                    detections_per_1000_rollout_frames=1000 * detections / rollout_frames,
                    detections_per_1000_scanned_frames=1000 * detections / scanned)
    states = {g: {k: torch.stack([s[g][k] for s in samples]) for k in fields}
              for g, fields in samples[0].items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent) as tmp:
        torch.save(dict(states=states, manifest=manifest), tmp)
        tmp.flush()
        os.link(tmp.name, args.out)
    print(json.dumps({k: v for k, v in manifest.items() if k != "records"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Frozen policy export with EMA")
    parser.add_argument("--mazes", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--states", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=20000)
    parser.add_argument("--per-round", type=int, default=2)
    parser.add_argument("--cap", type=int, default=900)
    args = parser.parse_args()
    if min(args.envs, args.rounds, args.per_round, args.cap) < 1 or args.states < 2:
        parser.error("Positive sizes and at least two states are required")
    harvest(args)
