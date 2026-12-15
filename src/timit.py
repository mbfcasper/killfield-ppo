"""R1.0 supervised root training from settled teacher games.

Rows retain both public seat views, ordered (observer, opponent), and only the
observer's private history. Dynamic inputs retain the simulator's float32 units.
Static maze planes are stored as uint8 fifths and decoded at minibatch time.
"""
import argparse
from bisect import bisect_left
from collections import Counter, deque
from dataclasses import fields
import fcntl
import hashlib
import json
import io
import os
import math
import multiprocessing as mp
import shutil
import threading
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from pathlib import Path
import time
import tempfile
import zipfile
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

import tobs
from tfeat2 import FeatureState
from tnet import Network, PRESETS, update_ema
import tppo2 as ppo
from tsim import FRAMES_BEFORE_END, FRAMES_FROZEN, MAX_H, MAX_W, MazeBank, TensorSim, maze_scale

GPU = ("fable", "astra", "gemini")
DEFAULT_TEACHERS = (*GPU, "neon3", "hybrid")
# IDs are persisted in cached rows and validation reservoirs. Append new names.
TEACHERS = (*DEFAULT_TEACHERS, "neon3_agg", "v6n", "v6s")
DYNAMIC = ("pub", "priv", "rel", "glob", "bullets", "bullet_mask", "cell", "maze_id")
REWARD = SimpleNamespace(win_seconds=10., win=1., late_win=.5, loss=-1., double_ko=-.1, undecided=-.5)


def select(rows, idx):
    return {k: v[idx] for k, v in rows.items()}


def combine(parts):
    return {k: torch.cat([part[k] for part in parts]) for k in parts[0]}


def observation(rows):
    data = {f.name: rows[f.name] for f in fields(tobs.Obs)}
    for k in ("pub", "priv", "rel", "glob", "bullets"):
        data[k] = data[k].float()
    data["maze"] = data["maze"].float() / 5
    return tobs.Obs(**data)


GIB = 1 << 30


class MemoryLimit(RuntimeError):
    pass


def gpu_room(device, gib, extra, phase):
    if device.type != "cuda":
        return
    live = torch.cuda.memory_allocated(device)
    free, _ = torch.cuda.mem_get_info(device)
    cached = torch.cuda.memory_reserved(device) - live
    if extra > min(gib*GIB-live, free+cached):
        raise MemoryLimit(f"{phase}: {live/GIB:.2f} GiB allocated, {extra/GIB:.2f} GiB estimated "
                          f"additional, budget {gib:g} GiB. Reduce --envs, --block, --record-batch "
                          "or --batch-size before restarting.")


class Budget:
    """Check predictable allocations and reuse measured incremental workspace on later blocks."""
    def __init__(self, device, gib):
        self.device, self.gib = torch.device(device), gib
        self.workspace = {}
        self.peak = 0

    def begin(self):
        self.peak = 0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    @contextmanager
    def phase(self, name, minimum=0):
        if self.device.type != "cuda":
            yield
            return
        d = self.device
        gpu_room(d, self.gib, max(minimum, self.workspace.get(name, 0)), name)
        self.peak = max(self.peak, torch.cuda.max_memory_allocated(d))
        before = torch.cuda.memory_allocated(d)
        torch.cuda.reset_peak_memory_stats(d)
        try:
            yield
        finally:
            peak = torch.cuda.max_memory_allocated(d)
            self.peak = max(self.peak, peak)
            transient = peak-max(before,torch.cuda.memory_allocated(d))
            self.workspace[name] = max(self.workspace.get(name, 0), transient)


def move_rows(rows, device):
    return {k:v.to(device, non_blocking=v.is_pinned() if v.device.type == "cpu" else False)
            for k,v in rows.items()}


def minibatch(rows, idx, device):
    return move_rows(select(rows, idx.to(rows["action"].device)), device)


class Block:
    """Pre-action observations and post-action events; all arrays are time-major."""
    def __init__(self, steps, obs, *, host=False, envs=None, source_device=None, buffer=None):
        self.steps = steps
        n = len(obs.cell) if envs is None else envs
        source = source_device or obs.cell.device
        device = torch.device("cpu") if host else source
        self.pinned = host and source.type == "cuda"
        self.ready = None
        offset = 0
        def alloc(shape, dtype):
            nonlocal offset
            if buffer is None:
                return torch.empty(shape, device=device, dtype=dtype, pin_memory=self.pinned)
            size = math.prod(shape)*dtype.itemsize
            start = offset
            offset += (size+7)//8*8
            return buffer.narrow(0,start,size).view(dtype).view(shape)
        self.inputs = {}
        for k in DYNAMIC:
            x = getattr(obs, k)
            dtype = torch.float32 if x.is_floating_point() else x.dtype
            self.inputs[k] = alloc((steps,n,*x.shape[1:]), dtype)
        self.action, self.live, self.died, self.result, self.reward = (
            alloc((steps,n,2), dtype) for dtype in
            (torch.uint8, torch.bool, torch.bool, torch.int8, torch.float32))
        self.summary = None

    def store(self, t, obs, action):
        for k, x in self.inputs.items():
            x[t].copy_(getattr(obs, k), non_blocking=self.pinned)
        self.action[t].copy_(action, non_blocking=self.pinned)

    def events(self, t, alive, sim, result, reward):
        self.live[t].copy_(alive & ~sim.frozen[:, None], non_blocking=self.pinned)
        self.died[t].copy_(alive & ~sim.alive, non_blocking=self.pinned)
        self.result[t].copy_(result, non_blocking=self.pinned)
        self.reward[t].copy_(reward, non_blocking=self.pinned)

    def seal(self):
        if self.pinned:
            self.ready = torch.cuda.Event()
            self.ready.record()

    def wait(self):
        if self.ready is not None:
            self.ready.synchronize()
            self.ready = None

    def first_events(self):
        self.wait()
        if self.summary is None:
            ticks = torch.arange(self.steps, device=self.live.device)[:,None]
            terminal = torch.where(self.result[...,0] >= 0, ticks, self.steps).amin(0)
            death = torch.where(self.died, ticks[...,None], self.steps).amin(0)
            env = torch.arange(len(terminal), device=self.live.device)
            i = terminal.clamp_max(self.steps-1)
            self.summary = terminal, death, self.result[i,env], self.reward[i,env]
        return self.summary


def settled_targets(blocks):
    """Resolve the front block using O(block x envs) temporary space, independent of cap."""
    first = blocks[0]
    first.wait()
    tmax, n, _ = first.live.shape
    length = sum(b.steps for b in blocks)
    env = torch.arange(n, device=first.live.device)
    terminal = torch.full_like(env, length)
    death = terminal[:,None].expand(-1,2)
    result = first.result.new_full((n,2), -1)
    reward = torch.zeros_like(first.reward[0])
    offset = length
    for b in reversed(blocks[1:]):
        offset -= b.steps
        ft, fd, cls, r = b.first_events()
        terminal = torch.where(ft < b.steps, ft+offset, terminal)
        death = torch.where(fd < b.steps, fd+offset, death)
        result = torch.where((ft < b.steps)[:,None], cls, result)
        reward = torch.where((ft < b.steps)[:,None], r, reward)
    ticks = torch.arange(tmax, device=env.device)[:,None]
    def next_in_block(hit, clock, continuation):
        return torch.where(hit, clock, continuation).flip((0,)).cummin(0).values.flip((0,))
    last = next_in_block(first.result[...,0] >= 0, ticks, terminal)
    deaths = next_in_block(first.died, ticks[...,None], death)
    i = last.clamp_max(tmax-1)
    return (last, deaths, torch.where((last<tmax)[...,None], first.result[i,env], result),
            torch.where((last<tmax)[...,None], first.reward[i,env], reward), length)

def seat_rows(blocks, planes, teacher, known, heldout, valid, *, record_offset=None, gamma=.999, arithmetic_device=None):
    """Resolve terminal and death labels for the first block against settled future events."""
    first = blocks[0]
    finish, death, results, rewards, length = settled_targets(blocks)
    eligible = first.live & known & (teacher >= 0) & valid[None, :, None]
    t, env, seat = eligible.nonzero(as_tuple=True)
    if not len(t):
        return None
    last = finish[t, env]
    if bool((last == length).any()):
        raise ValueError("A training row crossed the available settlement history")
    other = 1-seat
    order = torch.stack((seat, other), 1)
    out = {}
    for k in DYNAMIC:
        x = first.inputs[k]
        out[k] = x[t, env] if k in ("glob", "maze_id") else x[t[:, None], env[:, None], order]
    out["priv"][:, 1] = 0
    maze = out["maze_id"]
    out["maze"] = planes[maze]
    if record_offset is not None:
        out["maze_id"] = -(maze+record_offset+1)
    next_death = death[t[:, None], env[:, None], order]
    # Preserve CUDA's float32 discount rounding when pending storage is on CPU.
    arithmetic_device = arithmetic_device or first.reward.device
    critic = rewards[t, env, seat].to(arithmetic_device) * gamma**(last-t).to(arithmetic_device, torch.float32)
    out.update(action=first.action[t, env, seat], teacher=teacher[env, seat],
               result=results[t, env, seat], critic=critic.to(first.reward.device),
               other_action=first.action[t, env, other],
               other_known=known[env, other] & first.live[t, env, other],
               death=(next_death <= last[:, None]) & (next_death < t[:, None]+24),
               death_known=first.live[t[:, None], env[:, None], order],
               heldout=heldout[env], seat=seat.byte(), frame=t.int())
    return out


def record_split(r, fraction):
    identity = [r.get("seed"), r.get("round"), r["left"], r["right"], r["hw"], r["vw"], r["tanks"]]
    digest = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


def pack_rounds(records, teachers, holdout):
    """CPU-only. NumPy buffers use the normal process pipe, not CUDA IPC or /dev/shm."""
    n = len(records)
    lengths = np.array([len(r["frames"]) for r in records], dtype=np.int64)
    if lengths.min() < 1 or any(r["winner"] not in (0, 1, 2) for r in records):
        raise ValueError("Expected a nonempty, scored round")
    w = np.array([r["w"] for r in records], dtype=np.int64)
    h = np.array([r["h"] for r in records], dtype=np.int64)
    hw = np.zeros((n, MAX_H+1, MAX_W), dtype=np.bool_)
    vw = np.zeros((n, MAX_W+1, MAX_H), dtype=np.bool_)
    spawn = np.empty(n, dtype=np.int64)
    T = int(lengths.max())
    poses = np.zeros((T,n,2,4), dtype=np.float32)
    buttons = np.full((T,n,2), 8, dtype=np.int64)
    flags = np.zeros((T,n), dtype=np.int64)
    for i,r in enumerate(records):
        mw, mh = r["w"], r["h"]
        if not (1 <= mw <= MAX_W and 1 <= mh <= MAX_H):
            raise ValueError(f"Unsupported maze dimensions {mw} x {mh}")
        hw[i,:mh+1,:mw] = (np.frombuffer(r["hw"].encode("ascii"), np.uint8) == ord("1")).reshape(mh+1,mw)
        vw[i,:mw+1,:mh] = (np.frombuffer(r["vw"].encode("ascii"), np.uint8) == ord("1")).reshape(mw+1,mh)
        scale = maze_scale(mw,mh)
        x,y = r["tanks"][0][:2]
        cx,cy = int(x//scale),int(y//scale)
        if not (0 <= cx < mw and 0 <= cy < mh):
            raise ValueError(f"First spawn cell {(cx,cy)} outside maze")
        spawn[i] = cx*MAX_H+cy
        f = r["frames"]
        poses[:len(f),i] = [v["t"] for v in f]
        buttons[:len(f),i] = [v["a"] for v in f]
        flags[:len(f),i] = [v["fl"] for v in f]
    names = [(r["left"],r["right"]) for r in records]
    return dict(w=w,h=h,hw=hw,vw=vw,spawn=spawn,lengths=lengths,
                start=np.array([r["tanks"] for r in records],dtype=np.float64),
                known=np.array([r["known"] for r in records],dtype=np.bool_),
                teacher=np.array([[TEACHERS.index(s) if s in teachers else -1 for s in pair]
                                  for pair in names],dtype=np.int64),
                heldout=np.array([record_split(r,holdout) for r in records]),
                winners=np.array([r["winner"] for r in records],dtype=np.int64),
                poses=poses,buttons=buttons,flags=flags)


@torch.no_grad()
def replay(records, teachers, device, *, offset=0, holdout=.1, gamma=.999):
    """Serial entry point shares the packed replay kernel with the worker pipeline."""
    return replay_packed([pack_rounds(records, teachers, holdout)], device, offset=offset, gamma=gamma)


@torch.no_grad()
def replay_packed(groups, device, *, offset=0, gamma=.999):
    """Join already-packed CPU tiles on the simulation device, padding only time."""
    def join(key):
        tensors = [torch.from_numpy(g[key]).to(device,non_blocking=True) for g in groups]
        return tensors[0] if len(tensors)==1 else torch.cat(tensors)
    lengths = join("lengths")
    n = len(lengths)
    T = max(g["poses"].shape[0] for g in groups)
    def time_major(key, fill):
        if len(groups)==1:
            return torch.from_numpy(groups[0][key]).to(device,non_blocking=True)
        first = torch.from_numpy(groups[0][key])
        result = torch.full((T,n,*first.shape[2:]),fill,dtype=first.dtype,device=device)
        at = 0
        for g in groups:
            x = torch.from_numpy(g[key])
            size = x.shape[1]
            result[:len(x),at:at+size].copy_(x,non_blocking=True)
            at += size
        return result
    bank = MazeBank(join("w"),join("h"),join("hw"),join("vw"),start=join("spawn"))
    dtype = torch.float64 if torch.device(device).type == "cpu" else torch.float32
    sim = TensorSim(n, bank, device=device, dtype=dtype)
    env = sim.env_ids
    sim.set_maze(env, env)
    start = join("start")
    cells = (start[..., :2] / sim.scale[:, None, None]).floor().long()
    sim.set_round(env, cells, start[..., 2])
    feat = FeatureState(sim)
    feat.reset(env)
    known, teacher, heldout, winners = (join(k) for k in ("known","teacher","heldout","winners"))
    poses, buttons, flags = time_major("poses",0),time_major("buttons",8),time_major("flags",0)
    caps = torch.full_like(lengths, 900)
    bad = torch.full_like(lengths, -1)
    block = None
    for t in range(T):
        obs = feat.observe(sim)
        if block is None:
            block = Block(T, obs)
        action = buttons[t]
        block.store(t, obs, action)
        alive = sim.alive.clone()
        scored = sim.step(action)
        feat.after_step(sim, action)
        expected = poses[t]
        pos = torch.hypot(sim.tx-expected[..., 0], sim.ty-expected[..., 1])
        rot = (sim.trot-expected[..., 2]+180).remainder(360)-180
        match = ((pos <= .5) & (rot.abs() <= .5) & (sim.alive == expected[..., 3].bool())).all(1)
        match &= (scored == ((flags[t] & 64) != 0)) & (scored == (lengths == t+1))
        match &= ~scored | (sim.winner == winners)
        bad = torch.where((t < lengths) & ~match & (bad < 0), t, bad)
        _, result, reward = ppo.terminal(sim, caps, scored, REWARD)
        # Recorded engine games can exceed 900. Only the recorded settlement terminates them.
        result = torch.where(scored[:, None], result, -1)
        block.events(t, alive, sim, result, reward)
        block.live[t] &= (t < lengths)[:, None]
    rows = seat_rows([block], (bank.planes*5).round().byte(), teacher, known, heldout, bad < 0,
                     record_offset=offset, gamma=gamma)
    return rows, bad.tolist()


class Reservoir:
    """Fixed-size uniform sample without replacement via independent random priorities."""
    def __init__(self, capacity, device=None, *, host_rows=False):
        self.device = device
        self.host_rows = host_rows
        self.capacity = capacity
        self.rows = {}
        self.size = self.seen = 0

    def add(self, rows):
        n = len(rows["action"])
        if not n:
            return
        if not self.rows:
            d = getattr(self, "device", None) or rows["action"].device
            storage = "cpu" if getattr(self, "host_rows", False) else d
            self.rows = {k: x.new_empty((self.capacity, *x.shape[1:]), device=storage) for k, x in rows.items()}
            self.keys = torch.empty(self.capacity, device=d, dtype=torch.float64)
        keys = torch.rand(n, device=self.keys.device, dtype=self.keys.dtype)
        self.seen += n
        space = min(n, self.capacity-self.size)
        if space:
            dst = slice(self.size, self.size+space)
            self.keys[dst] = keys[:space]
            for k in rows:
                self.rows[k][dst] = rows[k][:space]
            self.size += space
        if space == n:
            return
        union = torch.cat((self.keys, keys[space:]))
        keep = union.topk(self.capacity, sorted=False).indices
        incoming = keep[keep >= self.capacity] - self.capacity + space
        used = torch.zeros_like(self.keys, dtype=torch.bool)
        used[keep[keep < self.capacity]] = True
        dst = (~used).nonzero().flatten()
        self.keys[dst] = keys[incoming]
        # Retain the original device RNG/topk order, even for host-backed input.
        source = incoming.to(rows["action"].device)
        dest = dst.to(self.rows["action"].device)
        for index, slot in zip(source.split(8192), dest.split(8192), strict=True):
            for k in rows:
                self.rows[k][slot] = rows[k][index].to(slot.device)

    def available(self):
        return {k: v[:self.size] for k, v in self.rows.items()}


def partitions(rows):
    if rows is None:
        return
    for i, name in enumerate(TEACHERS):
        for validation in (False, True):
            idx = ((rows["teacher"] == i) & (rows["heldout"] == validation)).nonzero().flatten()
            if len(idx):
                yield (name, validation), select(rows, idx)


def record_lines(paths):
    """Partition the concatenated files by byte position of the first byte of each line."""
    sizes = [path.stat().st_size for path in paths]
    total = sum(sizes)
    lo = total*ppo.rank()//ppo.world_size()
    hi = total*(ppo.rank()+1)//ppo.world_size()
    offset = 0
    for path, size in zip(paths, sizes):
        start, end = max(0, lo-offset), min(size, hi-offset)
        offset += size
        if start >= end:
            continue
        with path.open("rb") as stream:
            if start:
                stream.seek(start-1)
                if stream.read(1) != b"\n":
                    stream.readline()
            while stream.tell() < end:
                yield stream.readline()


# Bump when replay physics, feature construction, rejection rules or labels change.
REPLAY_VERSION = "r1-obs%d-v1" % tobs.VERSION
CACHE_LINES = 256


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def file_index(path):
    """Hash a snapshot of complete lines. Stable chunks survive append-only recording."""
    root = path.parent/".timit-cache"/path.name
    root.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as stream, (root/"index.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        st = os.fstat(stream.fileno())
        stamp = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, CACHE_LINES]
        memo = root/"current.json"
        if memo.exists():
            cached = json.loads(memo.read_text())
            if cached["stamp"] == stamp:
                return dict(cached,path=str(path))
        whole, chunk = hashlib.sha256(), hashlib.sha256()
        chunks = []
        start = end = lines = 0
        while end < st.st_size:
            line = stream.readline(st.st_size-end)
            if not line:
                raise ValueError(f"Record file truncated while hashing: {path}")
            if not line.endswith(b"\n") and stream.tell() == st.st_size:
                try:
                    json.loads(line)
                except (ValueError, UnicodeError):
                    break  # the recorder has not finished writing this round
            whole.update(line)
            chunk.update(line)
            end += len(line)
            lines += 1
            if lines == CACHE_LINES:
                chunks.append([start,end,chunk.hexdigest()])
                start, lines, chunk = end, 0, hashlib.sha256()
        if start < end:
            chunks.append([start,end,chunk.hexdigest()])
        index = dict(path=str(path), size=end, sha256=whole.hexdigest(), chunks=chunks, stamp=stamp)
        atomic_json(memo,index)
        return index


def write_columns(path, rows):
    # Store each maze once per replay batch. Deflate numeric arrays losslessly
    # at level one; no pickle or float quantization in the persistent cache.
    cpu = {k:x.cpu() for k,x in rows.items()}
    _, first, inverse = np.unique(cpu["maze_id"].numpy(), return_index=True, return_inverse=True)
    cpu["maze"] = cpu["maze"][torch.from_numpy(first)]
    cpu["maze_lookup"] = torch.from_numpy(inverse.astype(np.int32))
    # The two observers of a frame share every public tensor, in opposite
    # orders. Store the pair once, and keep each row's own private inputs.
    frame_key = (-cpu["maze_id"]-1)*(1+int(cpu["frame"].max()))+cpu["frame"].long()
    _,first,inv = np.unique(frame_key.numpy(),return_index=True,return_inverse=True)
    idx = torch.from_numpy(first)
    seat = cpu["seat"][idx].long()
    order = torch.stack((seat,1-seat),1)
    for k in ("pub","rel","cell","bullets","bullet_mask"):
        cpu[k] = cpu[k][idx[:,None],order]
    cpu["glob"] = cpu["glob"][idx]
    cpu["priv"] = cpu["priv"][:,0]
    cpu["frame_lookup"] = torch.from_numpy(inv.astype(np.int32))
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for k,x in cpu.items():
            with archive.open(k+".npy","w",force_zip64=True) as stream:
                np.lib.format.write_array(stream,x.contiguous().numpy(),allow_pickle=False)


def read_columns(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {k:torch.from_numpy(arrays[k]) for k in arrays.files}


def expand_columns(data, sel):
    if "frame_lookup" not in data:
        # Early v1 chunks deduplicated maze planes only.
        row = {k:v[sel] for k,v in data.items() if k not in ("maze", "maze_lookup")}
        row["maze"] = data["maze"][data["maze_lookup"][sel].long()]
        return row
    ids = data["frame_lookup"][sel].long()
    seat = data["seat"][sel].long()
    order = torch.stack((seat,1-seat),1)
    row = {k:data[k][ids[:,None],order] for k in ("pub","rel","cell","bullets","bullet_mask")}
    row["glob"] = data["glob"][ids]
    priv = data["priv"][sel]
    row["priv"] = torch.stack((priv,torch.zeros_like(priv)),1)
    row["maze"] = data["maze"][data["maze_lookup"][sel].long()]
    row.update({k:v[sel] for k,v in data.items() if k not in row and k not in ("frame_lookup","maze_lookup")})
    return row


def replay_piece(path, span, pieces, names, args, device):
    """Publish one immutable chunk by directory rename; racing ranks share a lock."""
    begin,end,key = span
    dest = pieces/key
    manifest = dest/"report.json"
    if manifest.is_file():
        return dest, json.loads(manifest.read_text()), True
    pieces.mkdir(parents=True,exist_ok=True)
    with (pieces/(key+".lock")).open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if manifest.is_file():
            return dest,json.loads(manifest.read_text()),True
        for stale in pieces.glob(key+".tmp-*"):
            shutil.rmtree(stale)
        tmp = Path(tempfile.mkdtemp(prefix=key+".tmp-", dir=pieces))
        batches, read_offsets, records, offsets = [], [], [], []
        checksum = hashlib.sha256()

        def flush():
            # Staging bound for pre-action tensors, expanded two-seat rows and
            # pose/event workspaces. The allocator enforces the cap on first use.
            estimate = len(records)*max(len(r["frames"]) for r in records)*15000
            gpu_room(device,getattr(args,"gpu_memory_gib",28.),estimate,"record replay")
            rows,bad = replay(records,names,device,holdout=args.holdout,gamma=args.gamma)
            filename = None
            if rows is not None:
                filename = f"{len(batches)}.npz"
                write_columns(tmp/filename,rows)
            batches.append(dict(offsets=offsets.copy(), bad=bad, data=filename,
                                rows=0 if rows is None else len(rows["action"]),
                                drops=[[i,r.get("seed"),r.get("round"),t] for i,(r,t)
                                       in enumerate(zip(records,bad,strict=True)) if t >= 0]))
            records.clear()
            offsets.clear()
        try:
            with path.open("rb") as stream:
                stream.seek(begin)
                while stream.tell() < end:
                    pos = stream.tell()-begin
                    line = stream.readline(end-stream.tell())
                    if not line:
                        raise ValueError(f"Record file changed during replay: {path}")
                    checksum.update(line)
                    r = json.loads(line)
                    if not isinstance(r.get("frames"),list) or "known" not in r:
                        continue
                    read_offsets.append(pos)
                    if any(on and name in names for on,name in zip(r["known"],(r["left"],r["right"]),strict=True)):
                        offsets.append(pos)
                        records.append(r)
                        if len(records) == args.record_batch:
                            flush()
            if checksum.hexdigest() != key:
                raise ValueError(f"Record file changed during replay: {path}")
            if records:
                flush()
            report = dict(version=REPLAY_VERSION,sha256=key,read=read_offsets,batches=batches,
                          accepted_rows=sum(b["rows"] for b in batches), dropped=sum(len(b["drops"]) for b in batches))
            atomic_json(tmp/"report.json",report)
            tmp.rename(dest)
            return dest,report,False
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)


class ReplayProgress:
    """Local heartbeat; no collectives while ranks work through unequal shards."""
    def __init__(self):
        self.rank = ppo.rank()
        self.files = self.total = self.accepted = self.drops = self.hits = self.misses = 0
        self.simulated = self.calls = 0
        self.phase = "index" if self.rank == 0 else "awaiting-index"
        self.started = time.monotonic()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)

    def heartbeat(self):
        while not self.stop.wait(30):
            self.emit()

    def emit(self):
        rate = self.accepted/max(time.monotonic()-self.started,1e-6)
        print(f"replay rank={self.rank} phase={self.phase} files={self.files}/{self.total} "
              f"accepted_rows={self.accepted} drops={self.drops} rows/s={rate:.0f} "
              f"cache_hits={self.hits} replayed_pieces={self.misses} "
              f"simulated_rounds={self.simulated} sim_batches={self.calls}",flush=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def init_replay_worker():
    # Spawn after CUDA/NCCL initialization. Only the parent enters the simulator.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def ordered_jobs(pool, function, tasks, *, capacity, slots):
    """Read-ahead in input order. Each task carries a memory/row charge.
    A single oversized batch can run alone, as on the serial path.
    """
    todo = iter(tasks)
    waiting = deque()
    charge = 0
    item = next(todo,None)
    while item is not None or waiting:
        while item is not None and len(waiting)<slots:
            weight, args = item
            if waiting and charge+weight > capacity:
                break
            waiting.append((weight,pool.submit(function,*args)))
            charge += weight
            item = next(todo,None)
        weight,future = waiting.popleft()
        charge -= weight
        yield future.result()


def inspect_piece(job, grain):
    """Cheap hit check or verified line ranges. Never return JSON frame graphs over IPC."""
    src,span,pieces,_,_ = job
    begin,end,key = span
    manifest = pieces/key/"report.json"
    if manifest.is_file():
        return json.loads(manifest.read_text()), []
    ranges = []
    checksum = hashlib.sha256()
    with src.open("rb") as stream:
        stream.seek(begin)
        while stream.tell()<end:
            start = stream.tell()
            part = hashlib.sha256()
            count = 0
            while count<grain and stream.tell()<end:
                line = stream.readline(end-stream.tell())
                if not line:
                    raise ValueError(f"Record file truncated: {src}")
                part.update(line)
                checksum.update(line)
                count += 1
            ranges.append((start,stream.tell(),part.hexdigest(),count))
    if checksum.hexdigest()!=key:
        raise ValueError(f"Record file changed during replay: {src}")
    return None,ranges


def prepare_range(piece_id, src, begin, span, names, holdout):
    start,end,sha,_ = span
    records,positions,read = [],[],[]
    digest = hashlib.sha256()
    with src.open("rb") as stream:
        stream.seek(start)
        while stream.tell()<end:
            position = stream.tell()-begin
            line = stream.readline(end-stream.tell())
            if not line:
                raise ValueError(f"Record file truncated: {src}")
            digest.update(line)
            r = json.loads(line)
            if not isinstance(r.get("frames"),list) or "known" not in r:
                continue
            read.append(position)
            if any(on and name in names for on,name in zip(r["known"],(r["left"],r["right"]),strict=True)):
                records.append(r)
                positions.append(position)
    if digest.hexdigest()!=sha:
        raise ValueError(f"Record file changed during replay: {src}")
    tags = [(r.get("seed"),r.get("round")) for r in records]
    packed = pack_rounds(records,names,holdout) if records else None
    return piece_id, read, positions, tags, packed


def packed_slice(group, start, end):
    T = int(group["lengths"][start:end].max())
    return {k:(v[:T,start:end] if k in ("poses","buttons","flags") else v[start:end])
            for k,v in group.items()}


def compress_batch(path, arrays):
    write_columns(path,{k:torch.from_numpy(v) for k,v in arrays.items()})


def staging_piece(pieces, key):
    # The serial publisher cleans key.tmp-* while holding key.lock. Parallel
    # publishers must release that lock during GPU work, so use a separate
    # staging namespace and a lease that the OS releases on process death.
    pieces.mkdir(parents=True,exist_ok=True)
    prefix = f".parallel-{key}-"
    with (pieces/(key+".lock")).open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for old in pieces.glob(prefix+"*"):
            try:
                with (old/".lease").open("a+b") as lease:
                    fcntl.flock(lease,fcntl.LOCK_EX | fcntl.LOCK_NB)
                    shutil.rmtree(old)
            except (BlockingIOError,FileNotFoundError):
                continue
        tmp = Path(tempfile.mkdtemp(prefix=prefix,dir=pieces))
        lease = (tmp/".lease").open("ab")
        fcntl.flock(lease,fcntl.LOCK_EX)
    return tmp,lease


def build_window(window, pool, workers, names, args, device, progress):
    """Pack small CPU tiles ahead of replay. Combine complete cache batches on
    the GPU, then return each piece its own IDs and time-major row ordering.
    """
    builds = {}
    writes = deque()
    write_bytes = 0
    pending = []
    pending_n = 0

    def enqueue_write(path, rows):
        nonlocal write_bytes
        size = sum(x.nbytes for x in rows.values())
        while writes and (write_bytes+size > 512<<20 or len(writes)>=workers):
            used,f = writes.popleft()
            f.result()
            write_bytes -= used
        # Complete all D2H transfers before the executor feeder reads the
        # arrays. NumPy payloads keep CUDA storage out of spawned workers.
        host = {k:v.to("cpu",non_blocking=True) for k,v in rows.items()}
        if device.type=="cuda":
            torch.cuda.current_stream(device).synchronize()
        arrays = {k:v.numpy() for k,v in host.items()}
        writes.append((size,pool.submit(compress_batch,path,arrays)))
        write_bytes += size

    def simulate():
        nonlocal pending_n
        groups = [tile for _,tiles,_,_ in pending for tile in tiles]
        T = max(len(tile["poses"]) for tile in groups)
        gpu_room(device,getattr(args,"gpu_memory_gib",28.),pending_n*T*15000,"record replay")
        rows,bad = replay_packed(groups,device,gamma=args.gamma)
        progress.simulated += pending_n
        progress.calls += 1
        ids = -rows["maze_id"]-1 if rows is not None else None
        at = 0
        for piece_id,_,positions,tags in pending:
            state = builds[piece_id]
            count = len(positions)
            rejected = bad[at:at+count]
            filename = None
            size = 0
            if rows is not None:
                if len(pending)==1:
                    part = rows
                else:
                    sel = ((ids>=at)&(ids<at+count)).nonzero().flatten()
                    part = select(rows,sel)
                    part["maze_id"] += at
                size = len(part["action"])
                if size:
                    filename = f"{len(state['batches'])}.npz"
                    enqueue_write(state["tmp"]/filename,part)
                del part
            state["batches"].append(dict(offsets=positions,bad=rejected,data=filename,rows=size,
                                drops=[[i,*tags[i],t] for i,t in enumerate(rejected) if t>=0]))
            at += count
        pending.clear()
        pending_n = 0

    def add_batch(piece_id,tiles,positions,tags):
        nonlocal pending_n
        # Never make an otherwise feasible cache batch fail because a different
        # file has an unusually long round.
        if pending:
            longest = max(len(t["poses"]) for _,gs,_,_ in pending for t in gs)
            T = max(len(t["poses"]) for t in tiles)
            combined = pending_n+len(positions)
            if combined>args.record_batch or combined*max(T,longest)>1.5*(pending_n*longest+len(positions)*T):
                simulate()
            elif device.type=="cuda":
                try:
                    gpu_room(device,getattr(args,"gpu_memory_gib",28.),combined*max(T,longest)*15000,"record replay")
                except MemoryLimit:
                    simulate()
        pending.append((piece_id,tiles,positions,tags))
        pending_n += len(positions)
        if pending_n==args.record_batch:
            simulate()

    def tasks():
        for i,(job,meta,ranges) in enumerate(window):
            if meta is None:
                src,span,_,_,_ = job
                for r in ranges:
                    yield r[3],(i,src,span[0],r,names,args.holdout)

    try:
        for i,(job,meta,ranges) in enumerate(window):
            if meta is None:
                tmp,lease = staging_piece(job[2],job[1][2])
                builds[i] = dict(read=[],batches=[],tmp=tmp,lease=lease)
        current = None
        tiles,positions,tags = [],[],[]
        for i,read,offsets,info,packed in ordered_jobs(pool,prepare_range,tasks(),
                                        capacity=2*args.record_batch,slots=2*workers):
            if i!=current and positions:
                add_batch(current,tiles,positions,tags)
                tiles,positions,tags = [],[],[]
            current = i
            builds[i]["read"].extend(read)
            start = 0
            while start<len(offsets):
                end = min(len(offsets),start+args.record_batch-len(positions))
                tiles.append(packed_slice(packed,start,end))
                positions.extend(offsets[start:end])
                tags.extend(info[start:end])
                start = end
                if len(positions)==args.record_batch:
                    add_batch(i,tiles,positions,tags)
                    tiles,positions,tags = [],[],[]
        if positions:
            add_batch(current,tiles,positions,tags)
        if pending:
            simulate()
        while writes:
            writes.popleft()[1].result()
        for i,state in builds.items():
            job = window[i][0]
            pieces,key = job[2],job[1][2]
            batches = state["batches"]
            report = dict(version=REPLAY_VERSION,sha256=key,read=state["read"],batches=batches,
                          accepted_rows=sum(b["rows"] for b in batches),dropped=sum(len(b["drops"]) for b in batches))
            atomic_json(state["tmp"]/"report.json",report)
            # Two ranks may straddle a shard boundary. Only publish a complete
            # directory. Never hold a publisher lock while waiting for GPU work.
            with (pieces/(key+".lock")).open("a+b") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                manifest = pieces/key/"report.json"
                if manifest.is_file():
                    report = json.loads(manifest.read_text())
                else:
                    (state["tmp"]/".lease").unlink()
                    state["tmp"].rename(pieces/key)
            window[i] = (job,report,None)
    finally:
        # Writers can still own paths if replay itself failed.
        wait([f for _,f in writes])
        for state in builds.values():
            shutil.rmtree(state["tmp"],ignore_errors=True)
            state["lease"].close()


def parallel_pieces(jobs,pool,workers,names,args,device,progress):
    grain = max(1,(args.record_batch+workers-1)//workers)
    tasks = ((1,(job,grain)) for job in jobs)
    inspections = ordered_jobs(pool,inspect_piece,tasks,capacity=2*workers,slots=2*workers)
    window = []
    cost = 0
    def flush():
        # A cache hit has a report; a newly constructed piece also has one
        # after build_window, so keep its original hit flag separately.
        hits = [meta is not None for _,meta,_ in window]
        if not all(hits):
            build_window(window,pool,workers,names,args,device,progress)
        for (job,meta,_),hit in zip(window,hits,strict=True):
            yield job,job[2]/job[1][2],meta,hit
        window.clear()

    for job,(meta,ranges) in zip(jobs,inspections,strict=True):
        size = sum(r[3] for r in ranges)
        if window and (cost+size>3*args.record_batch or len(window)>=2*workers):
            yield from flush()
            cost = 0
        window.append((job,meta,ranges))
        cost += size
    if window:
        yield from flush()


def numpy_columns(path):
    if path is None:
        return None
    with np.load(path,allow_pickle=False) as arrays:
        return {k:arrays[k] for k in arrays.files}


def ensure_manifest(entry, signature, index):
    if not entry.exists():
        entry.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(entry,dict(signature=signature,sha256=index["sha256"],chunks=index["chunks"]))


def shard_digest(path, token, spans):
    # Preserve the pre-cache SHA of this rank's original raw lines, including
    # non-teacher records. Memoize it by immutable content and ownership range.
    directory = (path if path.is_dir() else path.parent)/".timit-cache"/"shard-digests"
    directory.mkdir(parents=True,exist_ok=True)
    memo = directory/(token+".json")
    if memo.exists():
        return json.loads(memo.read_text())
    else:
        raw = hashlib.sha256()
        for src,a,b,size in spans:
            with src.open("rb") as stream:
                def boundary(pos):
                    if pos == 0 or pos == size:
                        return pos
                    stream.seek(pos-1)
                    if stream.read(1) != b"\n":
                        stream.readline(size-pos)
                    return stream.tell()
                start,stop = boundary(a),boundary(b)
                stream.seek(start)
                while stream.tell()<stop:
                    buf = stream.read(min(4<<20,stop-stream.tell()))
                    if not buf:
                        raise ValueError(f"Record file truncated while hashing shard: {src}")
                    raw.update(buf)
        result = raw.hexdigest()
        atomic_json(memo,result)
        return result


def cached_records(args, names, device, stores):
    workers = getattr(args,"replay_workers",0)
    context = ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
                                  initializer=init_replay_worker) if workers else nullcontext(None)
    with context as pool, ReplayProgress() as progress:
        return merge_records(args,names,device,stores,pool,workers,progress)


def merge_records(args, names, device, stores, pool, workers, progress):
    path = Path(args.records)
    indices = None
    if ppo.rank() == 0:
        # Enumerate once. Files created after this list is captured belong to the next start.
        paths = sorted(f for f in path.rglob("*.jsonl") if f.is_file()) if path.is_dir() else [path]
        progress.total = len(paths)
        indexed = (ordered_jobs(pool,file_index,((1,(f,)) for f in paths),capacity=2*workers,slots=2*workers)
                   if pool else map(file_index,paths))
        indices = []
        for entry in indexed:
            indices.append(entry)
            progress.files += 1
        print(f"Record snapshot: {len(paths)} files, {sum(i['size'] for i in indices)/GIB:.2f} GiB", flush=True)
    if ppo.world_size() > 1:
        objects = [indices]
        ppo.dist.broadcast_object_list(objects,0,device=device)
        indices = objects[0]
    physics = hashlib.sha256()
    for filename in ("tobs.py","tsim.py","tfeat2.py","tkern.py","kphys.h"):
        physics.update(Path(__file__).with_name(filename).read_bytes())
    signature = dict(version=REPLAY_VERSION, physics=physics.hexdigest(), torch=str(torch.__version__),
                     teachers=sorted(names), batch=args.record_batch,
                     gamma=args.gamma, holdout=args.holdout, device=device.type,
                     kernels=[os.getenv("KF_FRAME"),os.getenv("KF_GHOSTS")])
    variant = REPLAY_VERSION+"-"+hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20]
    args.record_corpus = {os.path.relpath(i["path"],path if path.is_dir() else path.parent):
                          [i["size"],i["sha256"]] for i in indices}
    total = sum(i["size"] for i in indices)
    lo,hi = total*ppo.rank()//ppo.world_size(),total*(ppo.rank()+1)//ppo.world_size()
    digest = hashlib.sha256()
    spans = []
    offset = pending = base = 0
    jobs, manifests = [], []
    parts = []
    report = Counter()
    examples = []

    def release():
        nonlocal pending,base
        if parts:
            rows = combine(parts) if len(parts)>1 else parts[0]
            if len(parts)>1:
                # Reconstitute the original cross-file/cross-chunk replay
                # minibatch ordering (frame, round, seat) before drawing keys.
                order = ((rows["frame"].long()*args.record_batch-rows["maze_id"]-1-base)*2+rows["seat"]).argsort()
                rows = select(rows,order)
            for k,part in partitions(rows):
                stores[k].add(part)
            report["accepted_rows"] += len(rows["action"])
            progress.accepted = report["accepted_rows"]
        parts.clear()
        base += pending
        pending = 0

    for index in indices:
        src = Path(index["path"])
        a,b = max(0,lo-offset),min(index["size"],hi-offset)
        offset += index["size"]
        if a>=b:
            continue
        spans.append((src,a,b,index["size"]))
        digest.update(json.dumps([index["sha256"],a,b]).encode())
        root = src.parent/".timit-cache"/src.name/variant
        # The file SHA identifies a full manifest, while unchanged chunks of a
        # growing file can reuse accepted rows from the previous manifest.
        entry = root/(index["sha256"]+".json")
        manifests.append((entry,signature,index))
        for span in index["chunks"]:
            begin,end,key = span
            if end<=a or begin>=b:
                continue
            jobs.append((src,span,root/"pieces",a-begin,b-begin))

    if pool:
        digest_job = pool.submit(shard_digest,path,digest.hexdigest(),spans)
        for _ in ordered_jobs(pool,ensure_manifest,((1,m) for m in manifests),capacity=2*workers,slots=2*workers):
            pass
    else:
        for m in manifests:
            ensure_manifest(*m)
    progress.phase = "cache"
    progress.files = 0
    progress.total = len(spans)
    if pool:
        pieces = parallel_pieces(jobs,pool,workers,names,args,device,progress)
    else:
        pieces = ((job,*replay_piece(*job[:3],names,args,device)) for job in jobs)

    def entries():
        for number,(job,folder,meta,hit) in enumerate(pieces):
            left,right = job[3:]
            report["cache_hits" if hit else "cache_misses"] += 1
            progress.hits,progress.misses = report["cache_hits"],report["cache_misses"]
            if not pool and not hit:
                progress.calls += len(meta["batches"])
                progress.simulated += sum(len(b["offsets"]) for b in meta["batches"])
            report["read"] += bisect_left(meta["read"],right)-bisect_left(meta["read"],left)
            for batch in meta["batches"]:
                positions = batch["offsets"]
                i,j = bisect_left(positions,left),bisect_left(positions,right)
                if i==j:
                    continue
                report["replayed"] += j-i
                for k,seed,rnd,frame in batch["drops"]:
                    if i<=k<j:
                        report["dropped"] += 1
                        if len(examples)<5:
                            examples.append(dict(seed=seed,round=rnd,first_bad_frame=frame))
                progress.drops = report["dropped"]
                path = folder/batch["data"] if batch["data"] else None
                yield i,j,path,batch["rows"]
            if number+1==len(jobs) or job[0]!=jobs[number+1][0]:
                yield 0,0,None,0

    def batches():
        if not pool:
            for i,j,path,_ in entries():
                yield i,j,read_columns(path) if path else None
            return
        tags = deque()
        def reads():
            for i,j,path,count in entries():
                tags.append((i,j))
                yield max(1,count*3600),(path,)
        for arrays in ordered_jobs(pool,numpy_columns,reads(),capacity=512<<20,slots=2*workers):
            i,j = tags.popleft()
            yield i,j,({k:torch.from_numpy(v) for k,v in arrays.items()} if arrays is not None else None)

    for i,j,data in batches():
        if i==j:
            progress.files += 1
            continue
        ids = -data["maze_id"]-1 if data is not None else None
        while i<j:
            stop = min(j,i+args.record_batch-pending)
            if data is not None:
                sel = ((ids>=i) & (ids<stop)).nonzero().flatten()
                if len(sel):
                    row = expand_columns(data,sel)
                    row["maze_id"] = -(base+pending+ids[sel]-i+1)
                    parts.append(row)
            pending += stop-i
            i = stop
            if pending == args.record_batch:
                release()
    if pending:
        release()
    progress.phase = "digest"
    args.record_digest = digest_job.result() if pool else shard_digest(path,digest.hexdigest(),spans)
    progress.emit()
    return report,examples


def load_records(args, names, device):
    # Keep the original two record teachers' storage layout. Additional
    # teachers use host rows with the same device-side priorities and draws.
    def reservoir(name, val):
        return Reservoir(args.val_rows if val else args.record_rows, device,
                         host_rows=name not in DEFAULT_TEACHERS or getattr(args, "host_records", False))

    stores = {(name, val): reservoir(name, val)
              for name in names for val in (False, True)}
    if not names:
        return stores
    if not args.records:
        raise ValueError("Selected CPU teachers require --records")
    started = time.monotonic()
    report, examples = cached_records(args,names,device,stores)
    ppo.sync(device)
    report["rows_per_s"] = report["accepted_rows"] / max(1e-6, time.monotonic()-started)
    counts = ppo.reduced(torch.tensor([[stores[name,v].size for v in (False, True)] for name in names],
                                      device=device)).tolist()
    if ppo.world_size() > 1:
        keys = ("read", "replayed", "dropped", "accepted_rows", "cache_hits", "cache_misses")
        values = ppo.reduced(torch.tensor([report[key] for key in keys], device=device)).tolist()
        for key, value in zip(keys, values):
            report[key] = value
        report["rows_per_s"] = report["accepted_rows"]/max(time.monotonic()-started, 1e-6)
    if ppo.rank() == 0:
        print("records", json.dumps(dict(report, first_drops=examples)), flush=True)
    for name, sizes in zip(names, counts):
        if not any(sizes):
            raise ValueError(f"No verified known live rows for {name}. Its recorded seat needs known=true "
                             "and the round must pass replay validation.")
    if any(min(pair) == 0 for pair in counts):
        # Small samples may have only one round. Keep both seat views of a
        # frame together, and use the same fallback split across all teachers.
        if ppo.rank() == 0:
            print("Record holdout uses frames within rounds (insufficient whole-round coverage)", flush=True)
        split = {}
        period = max(2, round(1/args.holdout))
        for name in names:
            for val in (False, True):
                split[name, val] = reservoir(name, val)
            for old_val in (False, True):
                store = stores.pop((name, old_val))
                if store.size:
                    rows = move_rows(store.available(), torch.device("cpu"))
                    del store
                    rows["heldout"] = rows["frame"].remainder(period) == 0
                    for key, part in partitions(rows):
                        split[key].add(part)
            if not ppo.reduced(torch.tensor([split[name,v].size for v in (False, True)], device=device)).all():
                raise ValueError(f"Too few distinct live frames to train and evaluate {name}")
        stores = split
    return stores


class HostBlocks:
    """Pack aligned columns into reusable power-of-two slabs. Count padding
    and free slots against the limit, including the caching host allocator's bins.
    """
    def __init__(self,args,device):
        self.envs,self.steps,self.device = args.envs,args.block,device
        self.layout = tobs.empty_obs(1)
        unit = Block(1,self.layout)
        fields = (*unit.inputs.values(),unit.action,unit.live,unit.died,unit.result,unit.reward)
        self.frame_bytes = sum(x.nbytes for x in fields)*args.envs
        self.pitch = sum((x.nbytes*args.envs*args.block+7)//8*8 for x in fields)
        self.summary_bytes = args.envs*(3*8+2+2*4)
        limit = int(getattr(args,"host_memory_gib",64.)*GIB)
        lag = args.cap+2*(FRAMES_BEFORE_END-FRAMES_FROZEN)+1
        remaining = 2+math.ceil(lag/args.block)
        self.slabs = deque()
        while remaining:
            size = 1 << (min(4,remaining)*self.pitch-1).bit_length()
            count = min(remaining,size//self.pitch)
            self.slabs.append((size,count))
            remaining -= count
        self.maximum = sum(s+k*self.summary_bytes for s,k in self.slabs)
        if self.maximum > limit:
            raise MemoryLimit(f"Settlement can require {self.maximum/GIB:.2f} GiB of host queue per rank "
                              f"at cap {args.cap}; limit {limit/GIB:g} GiB. Lower --envs or raise --host-memory-gib.")
        self.free = []
        self.reserved = 0

    def acquire(self):
        if not self.free:
            if not self.slabs:
                raise MemoryLimit("Settlement exceeded the reserved host queue")
            size,count = self.slabs.popleft()
            try:
                slab = torch.empty(size,dtype=torch.uint8,pin_memory=self.device.type=="cuda")
            except (RuntimeError,MemoryError) as exc:
                raise MemoryLimit(f"Cannot allocate {size/GIB:.2f} GiB host slab; check free RAM "
                                  f"and pinned-memory limits. {exc}") from None
            self.reserved += size
            for i in range(count):
                self.free.append(Block(self.steps,self.layout,host=True,envs=self.envs,source_device=self.device,
                                       buffer=slab.narrow(0,i*self.pitch,self.pitch)))
        return self.free.pop()

    def recycle(self, block):
        block.wait()
        block.summary = None
        self.free.append(block)


class GeneratedGames:
    """Continuous ordered pairings. Queue blocks until every episode in the front block has settled."""
    def __init__(self, args, names, device, saved=None, *, host_queue=True, memory=None):
        self.args = args
        self.host_queue = host_queue  # False is the on-device parity reference.
        self.memory = memory or Budget(device, getattr(args, "gpu_memory_gib", 28.))
        self.layout = tobs.empty_obs(1)
        self.pool = HostBlocks(args,device) if host_queue else None
        unit = Block(1,self.layout)
        self.bytes_per_frame = sum(x.nbytes for x in (*unit.inputs.values(),unit.action,unit.live,
                                                       unit.died,unit.result,unit.reward))*args.envs
        self.block_bytes = self.bytes_per_frame*args.block
        self.summary_bytes = args.envs*34
        self.queue_peak = 0
        k = len(names)
        if args.envs < 2*k*k:
            raise ValueError(f"Use at least {2*k*k} environments for train and held-out lanes of every pairing")
        bank = MazeBank.from_jsonl(args.mazes, args.maze_limit or None, device=device)
        self.planes = (bank.planes*5).round().byte()
        if host_queue:
            self.planes = self.planes.cpu()
        self.anchors = deque(maxlen=3)
        anchor = None if saved is None else torch.load(io.BytesIO(saved["anchor"]), weights_only=False)
        if anchor is None:
            sim = TensorSim(args.envs, bank, device=device, seed=ppo.rank_seed(args.seed))
            sim.reset()
            self.feat = FeatureState(sim)
            self.feat.reset(sim.env_ids)
        else:
            sim, self.feat = anchor["world"][0]
            sim.bank = bank
        self.sim = sim
        self.controllers = [ppo.HeuristicRival(name, [(sim, self.feat)],
                            None if anchor is None else anchor["bots"][name]) for name in names]
        # Adjacent lanes run the same ordered pairing, reducing masked-off
        # threads in each controller's CUDA warps.
        pair = sim.env_ids * (k*k) // args.envs
        indices = torch.tensor([TEACHERS.index(name) for name in names], device=device)
        self.teacher = indices[torch.stack((pair//k, pair%k), 1)]
        self.masks = [self.teacher == TEACHERS.index(name) for name in names]
        lane = sim.env_ids - (pair*args.envs+k*k-1)//(k*k)
        self.heldout = lane % max(2, round(1/args.holdout)) == 0
        self.known = torch.ones_like(sim.alive)
        self.valid = torch.ones_like(sim.frozen)
        self.caps = torch.randint(1, args.cap+1, (sim.n,), device=device)
        self.row_metadata = tuple(x.cpu() if host_queue else x for x in
                                  (self.teacher, self.known, self.heldout, self.valid))
        self.queue = deque()
        self.clock = 0
        self.last_end = torch.full_like(sim.frame, -1)
        self.emitted = 0
        self.seconds = 0.
        if device.type == "cuda" and host_queue:
            # Detect an unavailable pinned allocator before spending a cap
            # window in burn-in. Retain the slab for the actual queue.
            self.pool.recycle(self.pool.acquire())
            self.probe()
        if anchor is None:
            for _ in range(args.cap):
                self.frame(None, 0)
            self.caps.fill_(args.cap)
            self.last_end.fill_(-1)
        else:
            self.caps, self.clock, self.last_end = anchor["caps"], anchor["clock"], anchor["last_end"]
            self.anchors.append((self.clock, saved["anchor"]))
            while self.clock < saved["clock"]:
                self.produce()
                if self.clock <= saved["front"]:
                    self.release()
            self.emitted, self.seconds = saved["emitted"], saved["seconds"]

    def probe(self):
        """Measure a real observation and a full training step before the long burn-in."""
        from copy import deepcopy
        d = self.sim.tx.device
        args = self.args
        with torch.random.fork_rng(devices=[d]):
            persistent_before = torch.cuda.memory_allocated(d)
            with self.memory.phase("generating a block",self.bytes_per_frame):
                obs = self.feat.observe(self.sim)
            observation_peak = torch.cuda.max_memory_allocated(d)
            with self.memory.phase("pre-burn training probe"):
                idx = torch.arange(args.batch_size,device=d) % self.sim.n
                rows = {f.name:getattr(obs,f.name)[idx] for f in fields(obs)}
                del obs
                rows["maze"] = (rows["maze"]*5).round().byte()
                # Bound maze activation storage by making every input ID distinct.
                rows["maze_id"] = torch.arange(len(idx),device=d)
                zeros = torch.zeros_like(idx)
                rows.update(result=zeros,teacher=zeros,action=zeros,other_action=zeros,
                            other_known=torch.ones_like(idx,dtype=torch.bool),critic=zeros.float(),
                            death=rows["cell"].bool(),death_known=torch.ones_like(rows["cell"],dtype=torch.bool))
                net = Network(PRESETS["root"]).to(d)
                ema = deepcopy(net).requires_grad_(False)
                opt = ppo.make_optimizer(net,args.lr)
                # Construction on resume can happen inside no_grad in a caller.
                with torch.enable_grad():
                    train_batch(net,opt,rows,torch.ones(len(TEACHERS),device=d),args)
                update_ema(ema,net,args.ema)
                ppo.sync(d)
                measured = torch.cuda.max_memory_allocated(d)
                # Later observations coexist with model, EMA, gradients and Adam.
                persistent_delta = torch.cuda.memory_allocated(d) - persistent_before
                extra = sum(v[0].nbytes for v in rows.values() if len(v)) * args.val_rows * len(self.controllers)
                projected = max(measured, observation_peak + persistent_delta) + extra
                if projected > self.memory.gib*GIB:
                    raise MemoryLimit(f"Pre-burn probe projects {projected/GIB:.2f} GiB with training "
                                      f"state and validation rows; budget {self.memory.gib:g} GiB. "
                                      "Reduce --envs or --batch-size.")
        print(f"rank {ppo.rank()}: pre-burn training peak {measured/GIB:.2f} GiB, "
              f"projected peak {projected/GIB:.2f} GiB, "
              f"GPU budget {self.memory.gib:g} GiB, host queue bound {self.pool.maximum/GIB:.2f} GiB", flush=True)

    def produce(self):
        lag = self.args.cap+2*(FRAMES_BEFORE_END-FRAMES_FROZEN)+3*self.args.block
        if getattr(self.args, "resumable", False) and (not self.anchors or self.clock-self.anchors[-1][0] >= lag):
            state = dict(world=ppo.world_without_bank([(self.sim,self.feat)]), caps=self.caps,
                         last_end=self.last_end, clock=self.clock,
                         bots={c.name: c.state()["shards"] for c in self.controllers})
            self.anchors.append((self.clock, bytes(ppo.ram_image(state))))
        with self.memory.phase("generating a block", self.bytes_per_frame):
            block = self.pool.acquire() if self.pool else Block(
                self.args.block,self.layout,envs=self.sim.n,source_device=self.sim.device)
            for t in range(self.args.block):
                self.frame(block, t)
            block.seal()
        self.queue.append((self.clock-1, block))
        self.queue_peak = max(self.queue_peak, sum(self.queue_bytes()))

    def queue_bytes(self):
        summary = sum(self.summary_bytes for _,b in self.queue if b.summary is not None)
        if self.pool:
            return self.pool.reserved+summary,0
        active = len(self.queue)*self.block_bytes+summary
        return (0,active) if self.sim.device.type=="cuda" else (active,0)

    def release(self):
        _,block = self.queue.popleft()
        if self.pool:
            self.pool.recycle(block)

    def state(self):
        # Persist a recent exact simulation state. The multi-GiB feature queue
        # is regenerated from it on resume, bounded by two settlement windows.
        front = self.queue[0][0]+1-self.args.block if self.queue else self.clock
        anchor = next(image for tick,image in reversed(self.anchors) if tick <= front)
        return dict(anchor=anchor, front=front, clock=self.clock, emitted=self.emitted, seconds=self.seconds)

    @torch.no_grad()
    def frame(self, block, t):
        sim = self.sim
        alive = sim.alive.clone()
        action = torch.full_like(sim.fired, 8)
        for controller, mask in zip(self.controllers, self.masks, strict=True):
            buttons = controller.bots[0].act(mask & alive & ~sim.frozen[:, None])
            action = torch.where(mask, buttons, action)
        if block is not None:
            block.store(t, self.feat.observe(sim), action)
        scored = sim.step(action)
        self.feat.after_step(sim, action)
        done, result, reward = ppo.terminal(sim, self.caps, scored, REWARD)
        if block is not None:
            block.events(t, alive, sim, result, reward)
        self.last_end = torch.where(done, self.clock, self.last_end)
        ids = done.nonzero().flatten()
        for controller in self.controllers:
            controller.after_step(0, action, ids)
        if len(ids):
            sim.reset(ids)
            self.feat.reset(ids)
            self.caps[ids] = self.args.cap
        self.clock += 1

    @torch.no_grad()
    def next_rows(self):
        started = time.monotonic()
        nsteps = self.args.block
        # Layout only. Avoid allocating a full observation for every future frame.
        while not self.queue or int(self.last_end.min()) < self.queue[0][0]:
            self.produce()
            max_lag = self.args.cap + 2*(FRAMES_BEFORE_END-FRAMES_FROZEN) + 1
            if len(self.queue) > 2+math.ceil(max_lag/nsteps):
                raise RuntimeError("A generated round exceeded its cap plus settlement bound")
        rows = seat_rows([b for _, b in self.queue], self.planes, *self.row_metadata,
                         gamma=self.args.gamma, arithmetic_device=self.sim.device)
        self.queue_peak = max(self.queue_peak,sum(self.queue_bytes()))
        self.release()
        ppo.sync(self.sim.device)
        self.seconds += time.monotonic()-started
        self.emitted += len(rows["action"]) if rows is not None else 0
        return rows


def sample(rows, n):
    idx = torch.randint(len(rows["action"]), (n,), device=rows["action"].device)
    return select(rows, idx)


def sample_records(stores, names, n, device, *, host=False):
    # Each accepted training row gets equal expected exposure even when one
    # teacher filled its reservoir earlier. Sampling is independent of CE weights.
    counts = torch.tensor([stores[name, False].seen for name in names], dtype=torch.float64, device=device)
    draws = torch.multinomial(counts, n, replacement=True).bincount(minlength=len(names)).tolist()
    parts = []
    for name,count in zip(names, draws, strict=True):
        if not count:
            continue
        rows = stores[name,False].available()
        # Same draw as sample(), gathered in bounded pieces. A whole mixed
        # training block can be much larger than the actual optimizer minibatch.
        idx = torch.randint(len(rows["action"]), (count,), device=device).to(rows["action"].device)
        if not host:
            parts.append(move_rows(select(rows, idx), device))
            continue
        result = {k:torch.empty((count,*v.shape[1:]),dtype=v.dtype) for k,v in rows.items()}
        for start in range(0,count,8192):
            part = idx[start:start+8192]
            for k,v in rows.items():
                result[k][start:start+len(part)].copy_(v[part])
        parts.append(result)
    return combine(parts) if len(parts)>1 else parts[0]


def imitation_loss(pred, rows, weights, *, real=True):
    result = rows["result"].long()
    logits = pred["logits"][:, 0].float()
    ce = F.cross_entropy(logits, rows["action"].long(), reduction="none")
    weight = weights[rows["teacher"]]
    denom = weight.sum()
    if ppo.world_size() > 1:
        counts = torch.stack((denom, denom.new_tensor(len(ce)), rows["other_known"].sum(),
                              rows["death_known"].sum()))
        global_counts = ppo.reduced(counts*int(real))
        scales = ppo.world_size()/torch.where(global_counts > 0, global_counts, 1.) * int(real)
        policy = (ce*weight).sum()*scales[0]
    else:
        policy = (ce*weight).sum()/torch.where(denom > 0, denom, 1.)
    critic = F.mse_loss(pred["critic"][:, 0].float(), rows["critic"])
    signed = (result == 0).float() - (result == 1).float()
    search = F.mse_loss(pred["v"][:, 0].float(), signed)
    outcome = F.cross_entropy(pred["outcome"][:, 0].float(), result)
    # Unknown opponent actions (other_known false; V6 records store 255 there) are masked below, but an out-of-range
    # class index aborts the CUDA cross-entropy before the mask applies.
    other = torch.where(rows["other_known"], rows["other_action"].long(), 0)
    move = F.cross_entropy(pred["move"][:, 0].float(), other//2, reduction="none")
    fire = F.binary_cross_entropy_with_logits(pred["fire"][:, 0].float(), (other%2).float(), reduction="none")
    death = F.binary_cross_entropy_with_logits(pred["death"][:, 0].float(), rows["death"].float(),
                                               reduction="none")
    aux_action = ppo.masked_mean(move+fire, rows["other_known"])
    aux_death = ppo.masked_mean(death, rows["death_known"])
    if ppo.world_size() > 1:
        factor = len(ce)*scales[1]
        critic, search, outcome = critic*factor, search*factor, outcome*factor
        aux_action = torch.where(rows["other_known"], move+fire, 0.).sum()*scales[2]
        aux_death = torch.where(rows["death_known"], death, 0.).sum()*scales[3]
    return policy + .5*critic + .1*search + .2*outcome + .1*(aux_action+aux_death)


def train_batch(model, optimizer, rows, weights, args, *, real=True):
    optimizer.zero_grad(set_to_none=True)
    obs = observation(rows)
    with ppo.autocast(args, obs.cell.device):
        cells = None
        if obs.cell.is_cuda and args.amp:
            _, first, inv = ppo.unique_rows(obs.maze_id)
            cells = model.maze_encoder.training_cells(obs.maze, first, inv, obs.cell)
        pred = model(obs, maze_cells=cells)
    loss = imitation_loss(pred, rows, weights, real=real)
    loss.backward()
    ppo.mean_gradients(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


@torch.no_grad()
def evaluate(model, stores, names, args, device):
    model.eval()
    report = {}
    for name in names:
        store = stores[name, True]
        n = min(store.size, args.eval_rows)
        ids = torch.randperm(store.size, device=device)[:n]
        totals = torch.tensor([0., 0., n], device=device)
        for part in (ids.split(args.batch_size) if n else ()):
            r = minibatch(store.available(), part, device)
            with ppo.autocast(args, device):
                logits = model.act(observation(r))[0][:, 0].float()
            target = r["action"].long()
            totals[:2] += torch.stack((F.cross_entropy(logits, target, reduction="sum"),
                                   (logits.argmax(-1) == target).sum()))
        ce, correct, n = ppo.reduced(totals).tolist()
        report[name] = dict(rows=int(n), cross_entropy=ce/n if n else None, accuracy=correct/n if n else None)
    return report


def checkpoint(path, model, ema, trained, *, teacher_weights=None, lineage="R1.0"):
    ppo.save(path, dict(**ppo.payload(model), ema=ema.state_dict(), decisions=0,
                        imitation_rows=trained, lineage=lineage, teacher_weights=teacher_weights))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--mazes")
    affinity = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    p.add_argument("--replay-workers",type=int,default=min(16,affinity),
                   help="CPU replay preparation and cache workers per rank; zero selects serial replay")
    p.add_argument("--records", help="An arena JSONL or a directory of JSONL record files")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--teachers", default=",".join(DEFAULT_TEACHERS),
                   help="Comma-separated teacher names. Available: "+",".join(TEACHERS))
    p.add_argument("--weights", help="Comma-separated policy CE weights in --teachers order")
    p.add_argument("--device", default="cuda")
    p.add_argument("--name", default="R1.0", help="Model version: policy-<name>.pt files and the lineage field")
    p.add_argument("--host-records", action="store_true",
                   help="Keep every record teacher's reservoir in host memory (large --record-rows)")
    for name, default in dict(steps=10_000_000, envs=16384, block=16, cap=900, record_batch=128,
                              record_rows=524288, val_rows=4096, eval_rows=1024, batch_size=1024,
                              stats_rows=65536, save_every=None, maze_limit=0, seed=1).items():
        p.add_argument("--"+name.replace("_", "-"), type=int, default=default)
    p.add_argument("--host-memory-gib", type=float, default=64., help="Maximum pending host queue per rank")
    p.add_argument("--gpu-memory-gib", type=float, default=28., help="PyTorch CUDA allocation budget per rank")
    p.add_argument("--gamma", type=float, default=.999)
    p.add_argument("--holdout", type=float, default=.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ema", type=float, default=.95)
    args = p.parse_args()
    saved = ppo.load_shared(args.out) if args.resume else None
    auto_save = args.save_every is None
    if saved is not None:
        defaults = dict(saved["args"])
        defaults["teachers"] = ",".join(defaults["teachers"])
        defaults["weights"] = ",".join(str(saved["args"]["weights"][n]) for n in saved["args"]["teachers"])
        p.set_defaults(**{k:v for k,v in defaults.items() if k not in ("resume","record_digest","replay_workers")})
        args = p.parse_args()
    args.resumable = "LOCAL_RANK" in os.environ or args.resume
    args.disk_budget = args.resumable and auto_save and (saved is None or saved["args"]["disk_budget"])
    if args.save_every is None:
        args.save_every = 128 if args.resumable else 16
    args.teachers = [s.strip().lower() for s in args.teachers.split(",")]
    if len(set(args.teachers)) != len(args.teachers) or set(args.teachers)-set(TEACHERS):
        p.error("--teachers must be distinct teacher names")
    weights = [float(v) for v in args.weights.split(",")] if args.weights else [1.]*len(args.teachers)
    if (len(weights) != len(args.teachers) or any(not math.isfinite(v) or v < 0 for v in weights)
            or not any(weights)):
        p.error("Supply nonnegative finite weights in teacher order, with at least one positive weight")
    args.weights = dict(zip(args.teachers, weights, strict=True))
    if any(not math.isfinite(v) or v<=0 for v in (args.gpu_memory_gib,args.host_memory_gib)):
        p.error("Memory limits must be positive and finite")
    if args.replay_workers < 0:
        p.error("--replay-workers must be nonnegative")
    if not 0 < args.holdout <= .5 or not 0 < args.gamma <= 1 or not 0 <= args.ema < 1:
        p.error("Invalid holdout, discount or EMA")
    if min(args.steps, args.envs, args.block, args.cap, args.record_batch, args.record_rows, args.val_rows,
           args.eval_rows, args.batch_size, args.stats_rows, args.save_every, args.lr) <= 0:
        p.error("Counts, sizes and learning rate must be positive")
    if not args.mazes and any(s in GPU for s in args.teachers):
        p.error("Generated games require --mazes")
    if saved:
        for k in ("envs","block","cap","teachers","weights","holdout","record_rows","val_rows",
                  "record_batch","stats_rows","maze_limit","seed","batch_size","device"):
            if getattr(args,k) != saved["args"][k]:
                p.error(f"Resume requires the saved {k}")
    return args, saved


def quota(n, remaining, device):
    """Exact global row budget, apportioned across uneven local shards."""
    if ppo.world_size() == 1:
        return min(n, remaining)
    counts = torch.zeros(ppo.world_size(), device=device, dtype=torch.long)
    counts[ppo.rank()] = n
    counts = ppo.reduced(counts).tolist()
    total = sum(counts)
    if not total:
        raise ValueError("No training rows on any rank")
    limit = min(total, remaining)
    start = sum(counts[:ppo.rank()])
    return ((start+n)*limit)//total - (start*limit)//total


def dummy_rows(device):
    obs = tobs.empty_obs(1, device)
    rows = {f.name:getattr(obs,f.name) for f in fields(tobs.Obs)}
    z = obs.cell[:,0]
    rows.update(result=z, action=z, other_action=z, teacher=z, critic=z.float(),
                other_known=z.bool(), death=obs.cell.bool(), death_known=obs.cell.bool())
    return rows


def main():
    from copy import deepcopy

    args, state = arguments()
    device = ppo.launch(args.device)
    memory = Budget(device,args.gpu_memory_gib)
    if device.type == "cuda":
        total_mem = torch.cuda.get_device_properties(device).total_memory
        index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(min(1.,args.gpu_memory_gib*GIB/total_mem), index)
    args.amp = device.type == "cuda" and ppo.amp_dtype(device) == torch.bfloat16
    torch.manual_seed(ppo.rank_seed(args.seed))
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.resume and (args.out/"log.jsonl").exists():
        raise FileExistsError(f"Use a fresh imitation output directory: {args.out}")
    gpu = [n for n in args.teachers if n in GPU]
    cpu = [n for n in args.teachers if n not in GPU]
    if gpu:
        HostBlocks(args,device)  # check the host bound before any record replay or burn-in
    with memory.phase("record reservoirs"):
        stores = load_records(args, cpu, device)
    if state and ppo.rank() == 0:
        ppo.prune_generations(args.out, state["generation"], state["policy_file"])
    local = ppo.local_checkpoint(args.out, state) if state else None
    digest = ppo.bank_digest(args) if gpu and args.resumable else None
    if local and state["bank_sha256"] != digest:
        raise ValueError("Imitation resume requires the original maze bank")
    if local and local["record_digest"] != getattr(args,"record_digest",None):
        previous = state["args"].get("record_corpus")
        if previous is None:
            # Older checkpoints record only a shard hash. New input is explicitly
            # part of this run; provenance of the old individual files is unknown.
            previous = {}
            print(f"rank {ppo.rank()}: legacy record shard changed; loading the current union. "
                  "The checkpoint has no per-file hashes to verify old prefixes.",flush=True)
        base = Path(args.records)
        base = base if base.is_dir() else base.parent
        for name,(size,sha) in previous.items():
            current = args.record_corpus.get(name)
            if current == [size,sha]:
                continue
            if current is None or current[0] <= size:
                raise ValueError(f"Record removed or replaced on resume: {name}")
            prefix = hashlib.sha256()
            with (base/name).open("rb") as stream:
                while stream.tell()<size:
                    data = stream.read(min(4<<20,size-stream.tell()))
                    if not data:
                        raise ValueError(f"Record truncated: {name}")
                    prefix.update(data)
            if prefix.hexdigest() != sha:
                raise ValueError(f"Recorded prefix changed: {name}")
        if ppo.rank() == 0:
            print("Resuming with the expanded record corpus",flush=True)
    generator = GeneratedGames(args, gpu, device, saved=local["generator"] if local else None, memory=memory) if gpu else None
    for name in gpu:
        stores[name, True] = local["validation"][name] if local else Reservoir(args.val_rows, device)
        stores[name, True].device = device
    model = ppo.model_from(state, device) if state else Network(PRESETS["root"]).to(device)
    ppo.broadcast_model(model)
    optimizer = ppo.make_optimizer(model, args.lr, state["optimizer"] if state else None)
    weights = torch.tensor([args.weights.get(n, 1.) for n in TEACHERS], device=device)
    generated_rows = generated_frames = 0
    local_records = sum(stores[n,False].seen for n in cpu)
    record_counts = torch.zeros(ppo.world_size(), device=device, dtype=torch.long)
    record_counts[ppo.rank()] = local_records
    record_counts = ppo.reduced(record_counts).tolist()

    def training_block():
        nonlocal generated_rows, generated_frames
        parts = []
        if generator:
            while not parts:
                clock = generator.clock
                rows = generator.next_rows()
                generated_frames += (generator.clock-clock)*args.envs
                for (name, val), part in partitions(rows):
                    generated_rows += len(part["action"])
                    if val:
                        stores[name, True].add(part)
                    else:
                        parts.append(part)
                del rows
        if cpu:
            count = sum(len(p["action"]) for p in parts)
            # Allocate source rows in proportion to the number of enabled
            # teachers in each source. Within each source keep natural row rates.
            n = max(1, round(count*len(cpu)/len(gpu))) if gpu else args.envs*args.block*2
            if ppo.world_size() > 1:
                requested = int(ppo.reduced(torch.tensor(n, device=device)))
                offset = sum(record_counts[:ppo.rank()])
                count_total = sum(record_counts)
                n = (offset+local_records)*requested//count_total - offset*requested//count_total
            if n:
                parts.append(sample_records(stores, cpu, n, device, host=True))
        if not parts:
            return select(dummy_rows(device), slice(0,0))
        return combine(parts) if len(parts) > 1 else parts[0]

    # Only training rows set the normalization. Freeze it for all subsequent
    # updates and for the exported root. Avoid repeatedly fitting a small block.
    count = 0
    while state is None and count < args.stats_rows:
        rows = training_block()
        take = quota(len(rows["action"]), args.stats_rows-count, device)
        ids = torch.randperm(len(rows["action"]), device=device)[:take]
        for chunk in ids.split(args.batch_size):
            obs = observation(minibatch(rows, chunk, device))
            active = torch.zeros_like(obs.cell, dtype=torch.bool)
            active[:, 0] = True
            model.update_stats(obs, active)
        count += int(ppo.reduced(torch.tensor(len(ids), device=device)))
        del rows
    if state is None and ppo.world_size() > 1:
        additions = deepcopy(model.norms)
        model.norms.load_state_dict(ppo.fresh_moments(model.norms).state_dict())
        ppo.merge_moments(model.norms, additions)
    if not state and ppo.rank() == 0:
        print(f"Initialized input statistics on {count:,} training rows", flush=True)
    ema = deepcopy(model).eval().requires_grad_(False)
    trained = blocks = 0
    if state:
        ema.load_state_dict(state["ema"])
        trained, blocks = state["imitation_rows"], state["blocks"]
        generated_rows, generated_frames = local["generated_rows"], local["generated_frames"]
        torch.set_rng_state(local["cpu_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(local["cuda_rng"].cpu(), device=device)
        del state, local
    writer = ppo.DistributedSave(args.out, device) if args.resumable else None
    with ((args.out/"log.jsonl").open("a" if args.resume else "x") if ppo.rank() == 0 else nullcontext(None)) as log:
        while trained < args.steps:
            memory.begin()
            started = time.monotonic()
            old_rows, old_frames = generated_rows, generated_frames
            rows = training_block()
            ppo.sync(device)
            source_seconds = time.monotonic()-started
            take = quota(len(rows["action"]), args.steps-trained, device)
            ids = torch.randperm(len(rows["action"]), device=device)[:take]
            longest = int(ppo.reduced(torch.tensor(take, device=device), ppo.dist.ReduceOp.MAX))
            model.train()
            total = torch.zeros((), device=device)
            with memory.phase("training minibatch"):
                for start in range(0, longest, args.batch_size):
                    chunk = ids[start:start+args.batch_size]
                    part = minibatch(rows, chunk, device) if len(chunk) else dummy_rows(device)
                    loss = train_batch(model, optimizer, part, weights, args, real=bool(len(chunk)))
                    size = ppo.reduced(torch.tensor(len(chunk), device=device))
                    total += size*loss
            del rows
            update_ema(ema, model, args.ema)
            added = int(ppo.reduced(torch.tensor(take, device=device)))
            trained += added
            blocks += 1
            metrics = evaluate(model, stores, args.teachers, args, device)
            counts = ppo.reduced(torch.tensor([generated_rows-old_rows, generated_frames-old_frames,
                                               generator.emitted if generator else 0], device=device)).tolist()
            times = ppo.reduced(torch.tensor([source_seconds, generator.seconds if generator else 0,
                        max(memory.peak,torch.cuda.max_memory_allocated(device))/GIB if device.type=="cuda" else 0], device=device),
                        ppo.dist.ReduceOp.MAX).tolist()
            elapsed = float(ppo.reduced(torch.tensor(time.monotonic()-started, device=device), ppo.dist.ReduceOp.MAX))
            host_bytes,gpu_bytes = generator.queue_bytes() if generator else (0,0)
            sizes = ppo.reduced(torch.tensor([host_bytes,gpu_bytes,generator.queue_peak if generator else 0],
                                dtype=torch.long,device=device),ppo.dist.ReduceOp.MAX).tolist()
            row = dict(queue_host_gib=sizes[0]/GIB, queue_gpu_gib=sizes[1]/GIB, queue_peak_host_gib=sizes[2]/GIB,
                       block=blocks, imitation_rows=trained, loss=float(ppo.reduced(total)/(added*ppo.world_size())),
                       world_size=ppo.world_size(), total_envs=args.envs*ppo.world_size(), heldout=metrics,
                       source_seconds=times[0], generated_rows=counts[0], generated_env_frames=counts[1],
                       generated_rows_s=counts[2]/max(times[1],1e-9) if generator else None,
                       rows_per_second=added/elapsed, peak_allocated_gib=times[2] if device.type=="cuda" else None)
            if log:
                print(json.dumps(row), file=log, flush=True)
                print(json.dumps(row), flush=True)
            final = trained >= args.steps
            if writer:
                writer.check()
                if blocks % args.save_every == 0 or final:
                    weights_file = dict(**ppo.payload(model), ema=ema.state_dict(), decisions=0,
                                    imitation_rows=trained, lineage=args.name, teacher_weights=args.weights)
                    shared = dict(**weights_file, optimizer=optimizer.state_dict(), blocks=blocks,
                                  bank_sha256=digest, args=vars(args))
                    shard = dict(generator=generator.state() if generator else None,
                                 validation={n:stores[n,True] for n in gpu}, generated_rows=generated_rows,
                                 generated_frames=generated_frames, record_digest=getattr(args,"record_digest",None),
                                 cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device)
                                 if device.type == "cuda" else None)
                    name = f"policy-{args.name}.pt" if final else f"policy-{args.name}-{trained}.pt"
                    writer.write(shared, shard, weights_file, name, final=final, budget=args.disk_budget)
            elif blocks % args.save_every == 0:
                checkpoint(args.out/f"policy-{args.name}-{trained}.pt", model, ema, trained,
                           teacher_weights=args.weights, lineage=args.name)
        if writer:
            writer.close()
            if ppo.world_size() > 1:
                ppo.dist.barrier()
        else:
            checkpoint(args.out/f"policy-{args.name}.pt", model, ema, trained, teacher_weights=args.weights,
                       lineage=args.name)


if __name__ == "__main__":
    try:
        main()
    except MemoryLimit as exc:
        raise SystemExit(f"Imitation memory limit: {exc}") from None
    except (RuntimeError, MemoryError) as exc:
        if isinstance(exc, (torch.OutOfMemoryError, MemoryError)) or any(
                token in str(exc).lower() for token in ("out of memory","out_of_memory","memoryallocation","alloc_failed")):
            raise SystemExit("Imitation allocation stopped at the device or host limit. "
                             "Reduce --envs, --block, --record-batch or --batch-size. "
                             f"Published record cache pieces are reusable. Detail: {exc}") from None
        raise
    finally:
        if ppo.dist.is_initialized():
            ppo.dist.destroy_process_group()
