"""Root-network PPO on the batched Killfield simulator.

python src/tppo2.py --mazes mazes.jsonl --out runs/NAME --device cuda --envs 16384 --steps 2e9
python src/tppo2.py --smoke --out runs/smoke
--resume reads the trusted last.pt from --out (including the live simulation and feature history).
--qat-from starts a new stage from trusted checkpoint weights, preferring the EMA.
--export-int writes the selected EMA without starting a simulation or optimizer.
"""
import argparse
import copy
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, fields, replace
from datetime import timedelta
from fractions import Fraction
import hashlib
import io
import os
import pickle
import shutil
import signal
import uuid
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import tempfile
import threading
import time
from typing import NamedTuple
from weakref import WeakKeyDictionary

if os.environ.get("KF_COMPILE_ROLLOUT") == "1":
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

import tobs
from tsim import FPS, MazeBank, TensorSim, maze_scales
from tnet import (AsyncCounts, BankObservation, MazeCache, NetConfig, Network, PRESETS,
                  encode_maps, maze_rows, symmetric_outcome, unique_rows, update_ema)
from tquant import QNetwork, export_int, prepare_qat


# Rollout and PPO helpers reduce within the active role. Scheduling and
# checkpoint publication run outside this context, on the full world.
_role_group = None
_helper = None  # Standalone process only. Never a distributed rank.
ASYNC_RANKS = os.environ.get("KF_ASYNC_RANKS") == "1"


@contextmanager
def role_collectives(group):
    global _role_group
    previous, _role_group = _role_group, group
    try:
        yield
    finally:
        _role_group = previous


def world_size():
    if ASYNC_RANKS:
        return 1  # PPO and rollout reductions operate on this rank alone.
    return dist.get_world_size(_role_group) if dist.is_initialized() else 1


def worker_world_size():
    if _helper is not None:
        return _helper.n
    return dist.get_world_size() if ASYNC_RANKS and dist.is_initialized() else world_size()


def rival_worker_ranks(args):
    if _helper is not None:
        return _helper.n  # Existing main-rank worker partitions own all CPU opponent lanes.
    if ASYNC_RANKS and hasattr(args, "async_worker_ranks"):
        return args.async_worker_ranks
    return worker_world_size()


class Phases:
    """KF_PHASES=1: CUDA-synchronised wall time per phase, summed per update and logged as `phases` (profiling)."""

    def __init__(self):
        self.enabled = os.environ.get("KF_PHASES") == "1"
        self.totals = {}

    @contextmanager
    def __call__(self, name, *, stream_only=False):
        if not self.enabled:
            yield
            return
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        if stream_only and torch.cuda.is_available():
            sync = torch.cuda.current_stream().synchronize
        sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            sync()
            self.totals[name] = self.totals.get(name, 0.) + time.perf_counter() - start

    def take(self):
        out, self.totals = self.totals, {}
        return out


PHASES = Phases()


def rank():
    if _helper is not None:
        return _helper.slot
    return dist.get_rank() if dist.is_initialized() else 0


MEM_LOG = os.environ.get("KF_MEM_LOG") == "1"
EMPTY_CACHE = os.environ.get("KF_EMPTY_CACHE") == "1"
CENSUS = int(os.environ.get("KF_MEM_CENSUS", "0"))   # every N updates: rank 0 lists live CUDA tensors by shape
_census_prev = {}


def cuda_census(update):
    """Find what holds memory that grows between updates (2026-11-26: ~11 MB per update on T0.4)."""
    import gc
    groups = {}
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj) and obj.is_cuda:
                key = (tuple(obj.shape), str(obj.dtype).replace("torch.", ""))
                n, b = groups.get(key, (0, 0))
                groups[key] = (n + 1, b + obj.untyped_storage().nbytes())
        except Exception:
            pass
    total = sum(b for _, b in groups.values())
    grown = sorted(((b - _census_prev.get(k, (0, 0))[1], n - _census_prev.get(k, (0, 0))[0], k)
                    for k, (n, b) in groups.items()), reverse=True)
    print(f"census update {update}: {len(groups)} shapes, {total/2**30:.3f} GiB in gc-visible CUDA tensors, "
          f"allocated {torch.cuda.memory_allocated()/2**30:.3f} GiB", flush=True)
    if _census_prev:
        for db, dn, k in grown[:8]:
            if db > 0:
                print(f"census update {update}: +{db/2**20:.1f} MiB +{dn} tensors {k}", flush=True)
    else:
        for k, (n, b) in sorted(groups.items(), key=lambda kv: -kv[1][1])[:12]:
            print(f"census update {update}: {b/2**20:.1f} MiB {n} tensors {k}", flush=True)
    _census_prev.clear()
    _census_prev.update(groups)


def set_cuda_cap(device):
    if "KF_CUDA_MEM_GB" in os.environ:  # box patch: absolute cap, the proxy's total changes with other tenants
        total = torch.cuda.get_device_properties(device).total_memory
        fraction = min(1.0, float(os.environ["KF_CUDA_MEM_GB"]) * 2**30 / total)
    else:
        fraction = float(os.environ["KF_CUDA_MEM_FRACTION"])
    if not 0 < fraction <= 1:
        raise ValueError("KF_CUDA_MEM_FRACTION must be in (0, 1]")
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    cap = int(torch.cuda.get_device_properties(device).total_memory * fraction)
    print(f"Rank {os.environ.get('RANK', 0)} {device} allocator cap {cap:,} bytes ({fraction:g})", flush=True)


def launch(device):
    device = torch.device(device)
    # KF_RANK_CPUS="1,5,9;2,6,10": the cores for each local rank (e.g. the NUMA node next to its GPU).
    cpus = os.environ.get("KF_RANK_CPUS")
    if cpus:
        lists = cpus.split(";")
        mine = lists[int(os.environ.get("LOCAL_RANK", 0)) % len(lists)]
        os.sched_setaffinity(0, {int(c) for c in mine.split(",") if c})
    multi = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if multi and device.type == "cuda":
        # KF_RANK_GPUS="0,2,3": the physical card of each local rank. The shared box's GPU proxy ignores
        # CUDA_VISIBLE_DEVICES (2026-11-27), so the watchdog leaves every card visible and names them here.
        local = int(os.environ["LOCAL_RANK"])
        cards = os.environ.get("KF_RANK_GPUS")
        device = torch.device("cuda", int(cards.split(",")[local]) if cards else local)
        torch.cuda.set_device(device)
    elif device.type == "cuda" and os.environ.get("KF_HELPER_GPU"):
        # A helper outside torchrun: its physical card, for the same reason as KF_RANK_GPUS.
        device = torch.device("cuda", int(os.environ["KF_HELPER_GPU"]))
        torch.cuda.set_device(device)
    if device.type == "cuda" and ("KF_CUDA_MEM_FRACTION" in os.environ or "KF_CUDA_MEM_GB" in os.environ):
        set_cuda_cap(device)
    if multi and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" and not ASYNC_RANKS else "gloo",
                                timeout=timedelta(hours=2))
    return device


def rank_seed(seed):
    return seed + rank()*1000003


def reduced(tensor, op=dist.ReduceOp.SUM):
    if world_size() == 1:
        return tensor
    result = tensor.detach().clone()
    dist.all_reduce(result, op=op, group=_role_group)
    return result


@torch.no_grad()
def broadcast_model(model):
    if world_size() > 1:
        for value in model.state_dict().values():
            dist.broadcast(value, 0)


_gradient_buffers = WeakKeyDictionary()


@torch.no_grad()
def mean_gradients(model, dtype=torch.float32):
    if world_size() == 1:
        return
    # Same graph on every rank, including zero-weight samples. Critic warm-up
    # structurally omits the same parameters everywhere. Reduce before clipping.
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if (dtype == torch.bfloat16 and os.environ.get("KF_TRIM_LAUNCHES") == "1"
            and world_size().bit_count() == 1 and grads and all(g.dtype == torch.float32 for g in grads)):
        sizes = [g.numel() for g in grads]
        total = sum(sizes)
        flat = _gradient_buffers.get(model)
        if flat is None or flat.numel() < total or flat.device != grads[0].device:
            flat = grads[0].new_empty((total,), dtype=dtype)
            _gradient_buffers[model] = flat
        used = flat[:total]
        views = [part.view_as(g) for part, g in zip(used.split(sizes), grads, strict=True)]
        torch._foreach_copy_(views, grads)
        dist.all_reduce(used, group=_role_group)
        torch._foreach_copy_(grads, views)
        torch._foreach_div_(grads, world_size())
        return
    flat = torch.cat([g.reshape(-1) for g in grads])
    if dtype != flat.dtype:
        # Compressed all-reduce (as DDP's bf16 hook): half the bytes over a slow interconnect (2 x 4090 on two
        # sockets: 36 -> 16 ms per step), the sum rounded to bfloat16 once.
        low = flat.to(dtype)
        dist.all_reduce(low, group=_role_group)
        flat.copy_(low)
    else:
        dist.all_reduce(flat, group=_role_group)
    flat.div_(world_size())
    torch._foreach_copy_(grads, [part.view_as(g) for part, g in
                                 zip(flat.split([g.numel() for g in grads]), grads, strict=True)])


class BucketedGradients:
    """One reusable communication buffer per bucket, in a common order on all ranks."""

    def __init__(self, model, dtype, bucket_mb):
        if not math.isfinite(bucket_mb) or bucket_mb <= 0:
            raise ValueError("KF_BUCKET_MB must be finite and positive")
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.dtype = dtype
        self.capacity = max(1, int(bucket_mb * 2**20) // dtype.itemsize)
        self.ranks = world_size()
        self.calibrated = False
        self.plan(reversed(range(len(self.params))))

    def plan(self, order):
        self.groups = []
        size = 0
        for index in order:
            n = self.params[index].numel()
            if not self.groups or size + n > self.capacity:
                self.groups.append([])
                size = 0
            self.groups[-1].append(index)
            size += n
        self.buffers, self.views, self.membership = [], [], {}
        for bucket, indices in enumerate(self.groups):
            params = [self.params[i] for i in indices]
            sizes = [p.numel() for p in params]
            flat = params[0].new_empty((sum(sizes),), dtype=self.dtype)
            self.buffers.append(flat)
            self.views.append([part.view_as(p) for part, p in zip(flat.split(sizes), params, strict=True)])
            self.membership.update((i, bucket) for i in indices)

    def backward(self, loss, optimizer, phase=nullcontext, *, accumulate=False):
        pending = [len(indices) for indices in self.groups]
        works = []
        ready_order = []

        def ready(index):
            # AccumulateGrad fires once, including for weights shared by the two pair passes.
            def hook(param):
                if not self.calibrated:
                    ready_order.append(index)
                pending[self.membership[index]] -= 1
                # Independent branches can become ready in a different order on another rank.
                while len(works) < len(pending) and pending[len(works)] == 0:
                    b = len(works)
                    grads = [self.params[i].grad for i in self.groups[b]]
                    torch._foreach_copy_(self.views[b], grads)
                    works.append(dist.all_reduce(self.buffers[b], group=_role_group, async_op=True))
            return hook

        # A device-wide phase fence here would charge the exposed NCCL tail to backward.
        timing = dict(stream_only=True) if isinstance(phase, Phases) else {}
        with phase("backward", **timing), ExitStack() as hooks:
            if not accumulate:
                optimizer.zero_grad(set_to_none=True)
            for i, p in enumerate(self.params):
                hooks.callback(p.register_post_accumulate_grad_hook(ready(i)).remove)
            loss.backward()
        if len(works) != len(self.groups):
            raise RuntimeError("Overlapped PPO requires a gradient for every trainable parameter")
        with phase("allreduce_wait", **timing):
            for work in works:
                work.wait()
        with phase("allreduce_copy"):
            for indices, views in zip(self.groups, self.views, strict=True):
                grads = [self.params[i].grad for i in indices]
                torch._foreach_copy_(grads, views)
                torch._foreach_div_(grads, self.ranks)
        if not self.calibrated:
            # Use the first full backward as the packing order from now on. Rank 0
            # chooses the order so differently scheduled ranks still sum like tensors.
            order = torch.tensor(ready_order, device=self.params[0].device)
            src = dist.get_global_rank(_role_group, 0) if _role_group is not None else 0
            dist.broadcast(order, src, group=_role_group)
            self.plan(order.tolist())
            self.calibrated = True


def fresh_moments(norms):
    result = copy.deepcopy(norms)
    for m in result.values():
        m.count.zero_()
        m.mean.zero_()
        m.var.fill_(1)
    return result


@torch.no_grad()
def merge_moments(norms, additions):
    """Reduce only fresh samples; never count the existing global prior N times."""
    if not additions:
        return
    packed = []
    for m in additions.values():
        mu = m.mean.double()
        packed.extend((m.count.view(1), mu*m.count, (m.var.double()+mu.square())*m.count))
    parts = iter(reduced(torch.cat(packed)).split([t.numel() for t in packed]))
    for target in norms.values():
        count, sx, sx2 = next(parts).squeeze(0), next(parts), next(parts)
        mu = sx/count.clamp_min(1)
        var = (sx2/count.clamp_min(1)-mu.square()).clamp_min(0)
        target.count.add_(count)
        frac = count/target.count.clamp_min(1)
        delta = mu-target.mean.double()
        target.var.copy_(target.var.double()*(1-frac)+frac*var+delta.square()*frac*(1-frac))
        target.mean.add_((delta*frac).to(target.mean.dtype))


def ram_image(obj):
    stream = io.BytesIO()
    torch.save(obj, stream)
    return stream.getbuffer()


def prune_generations(out, keep, current_policy, *, protected=None):
    """Only remove generation directories created by this writer (UUID names)."""
    for path in Path(out).glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if path.name in (keep, protected) or len(suffix) != 32 or any(c not in "0123456789abcdef" for c in suffix):
            continue
        marker = path/"policy-file"
        if marker.exists():
            name = marker.read_text()
            if name != current_policy and Path(name).name == name and name.startswith("policy-"):
                (Path(out)/name).unlink(missing_ok=True)
        shutil.rmtree(path)


def prune_policies(out, keep, current):
    """Single-process runs: keep the newest `keep` policy-*.pt (milestone-*.pt files are never touched)."""
    files = sorted(Path(out).glob("policy-*m.pt"), key=lambda f: f.stat().st_mtime)
    for f in files[:-keep] if keep else []:
        if f.name != current:
            f.unlink(missing_ok=True)


class Uploader:
    """Rank 0: every --upload-every seconds, upload new milestones, the newest policy and log.jsonl to a Hugging
    Face dataset repo, in a background thread. Needs `hf auth login` on the machine; without it, says so once."""

    def __init__(self, args):
        self.args, self.api, self.thread, self.done = args, None, None, set()
        # The first upload comes 10 minutes after a start, then every --upload-every seconds. Counting a full hour
        # from each start, T0.5 uploaded nothing from 02:05 to 05:38 UTC on 2026-11-27: it restarted ten times and
        # no process lived an hour.
        self.last = time.monotonic() - args.upload_every + min(args.upload_every, 600)
        self.login()

    def login(self):
        """Retried at every upload time, so a login after the launch still starts the uploads."""
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.whoami()
            self.api = api
        except Exception as exc:
            print(f"Hugging Face upload waiting for a login: {exc}", flush=True)
            return
        try:
            # Milestones uploaded before a restart are not committed again.
            prefix = self.args.hf_prefix.strip("/")
            self.done |= {Path(f.path).name for f in api.list_repo_tree(self.args.hf_repo, path_in_repo=prefix,
                                                                        repo_type="dataset")
                          if Path(f.path).name.startswith("milestone-")}
        except Exception:  # a new run's folder does not exist yet
            pass

    def maybe(self, out, final=False):
        if self.thread is not None and self.thread.is_alive():
            return
        if not final and time.monotonic() - self.last < self.args.upload_every:
            return
        self.last = time.monotonic()
        if self.api is None:
            self.login()
            if self.api is None:
                return
        out = Path(out)
        files = [f for f in sorted(out.glob("milestone-*m.pt")) if f.name not in self.done]
        policies = sorted(out.glob("policy-*m.pt"), key=lambda f: f.stat().st_mtime)
        files += policies[-1:] + [out/"log.jsonl"]
        prefix = self.args.hf_prefix.strip("/")

        def run():
            for f in files:
                try:
                    self.api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{prefix}/{f.name}".lstrip("/"),
                                         repo_id=self.args.hf_repo, repo_type="dataset")
                    if f.name.startswith("milestone-"):
                        self.done.add(f.name)
                except Exception as exc:
                    print(f"upload of {f.name} failed: {exc}", flush=True)

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        if final:
            self.thread.join()

    def close(self):
        if self.thread is not None:
            self.thread.join()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class DistributedSave:
    """Freeze tensor storage to RAM before returning to training. Disk work is asynchronous.
    A generation becomes current only by atomic rename of its shared last.pt.
    """
    def __init__(self, out, device, primary_rank=0):
        self.out, self.device = Path(out), device
        self.primary_rank = primary_rank
        self.thread = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.started = time.monotonic()
        self.bytes = 0
        self.staging_seconds = 0.

    def check(self):
        if self.job is not None and self.job.done():
            self.job.result()

    def write(self, shared, local, weights, name, *, final=False, budget=False, actor_image=b"", prestage_seconds=0.):
        busy = self.job is not None and not self.job.done()
        if not final and bool(reduced(torch.tensor(int(busy), device=self.device), dist.ReduceOp.MAX)):
            return
        if self.job is not None:
            self.job.result()
        staging_start = time.monotonic()
        primary = rank() == self.primary_rank
        token = [uuid.uuid4().hex if primary else None]
        if world_size() > 1:
            dist.broadcast_object_list(token, src=self.primary_rank, device=self.device)
        folder = self.out/("checkpoint-"+token[0])
        local_image = local if isinstance(local, memoryview) else ram_image(local)
        n, r = world_size(), rank()
        if primary:
            shared_image = ram_image(dict(shared, world_size=n, generation=folder.name, policy_file=name))
            policy_image = ram_image(weights)
        else:
            shared_image = policy_image = b""
        size = int(reduced(torch.tensor(len(local_image)+len(shared_image)+len(policy_image)+len(actor_image),
                                        device=self.device, dtype=torch.long)))
        # 45 MB/s shared by the whole machine. Final and explicitly requested
        # saves are exempt. Measure serialized bytes including the snapshot pool.
        staged = (time.monotonic()-staging_start) + prestage_seconds
        self.staging_seconds += float(reduced(torch.tensor(staged, device=self.device),
                                              dist.ReduceOp.MAX))
        cost = self.staging_seconds + (self.bytes+size)/45e6
        allowed = final or not budget or cost <= .019*(time.monotonic()-self.started)
        if world_size() > 1:
            flag = torch.tensor(int(allowed), device=self.device)
            dist.broadcast(flag, self.primary_rank)
            allowed = bool(flag)
        if not allowed:
            return
        self.bytes += size
        folder.mkdir(exist_ok=True)
        def put(path, data):
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            tmp.replace(path)

        def flush():
            try:
                if actor_image:
                    # The primary waits on this rank's local file below. Publish
                    # shared rivals and the stale behavior policy before that flag.
                    put(folder/"actors.pt", actor_image)
                put(folder/f"rank-{r}.pt", local_image)
                if primary:
                    put(folder/"policy-file", name.encode())
                    put(folder/"shared.pt", shared_image)
                    put(folder/"policy.pt", policy_image)
                    deadline = time.monotonic()+1800
                    while not all((folder/f"rank-{i}.pt").exists() for i in range(n)):
                        if any(folder.glob("*.failed")) or time.monotonic() > deadline:
                            raise IOError("Incomplete distributed checkpoint "+str(folder))
                        time.sleep(.1)
                    sync_directory(folder)
                    (folder/"policy.pt").replace(self.out/name)
                    (folder/"shared.pt").replace(self.out/"last.pt")
                    sync_directory(self.out)
                    prune_generations(self.out, folder.name, name)
            except BaseException:
                (folder/f"rank-{r}.failed").touch()
                raise
        self.job = self.thread.submit(flush)

    def close(self):
        self.thread.shutdown(wait=True)
        if self.job is not None:
            self.job.result()


OVERRIDABLE = ("entropy", "entropy_min", "lr", "lr_floor", "target_kl", "league", "pfsp_floor", "double_ko",
               "undecided", "grad_clip", "trap_share", "trap_online_share")


def read_overrides(out, args, device):
    """Live settings: <out>/overrides.json, e.g. {"entropy": 0.007}, applies from the next update on without a
    restart. Synchronous ranks broadcast rank 0's settings. Async ranks read the file at their own update
    boundaries. The values are saved with the run's arguments. Only keys in OVERRIDABLE are applied."""
    data = [None]
    if rank() == 0 or ASYNC_RANKS:
        path = Path(out) / "overrides.json"
        try:
            data[0] = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError) as exc:
            print(f"overrides.json ignored: {exc}", flush=True)
            data[0] = {}
    if world_size() > 1:
        if os.environ.get("KF_BATCH_DENOMS") == "1":
            # One broadcast for normal overrides, including the empty file.
            # Preserve arbitrary JSON values and the existing conversion below.
            packet = bytearray(1024)
            if rank() == 0:
                raw = json.dumps(data[0]).encode("ascii")
                if len(raw) <= len(packet)-2:
                    packet[:2] = len(raw).to_bytes(2, "little")
                    packet[2:2+len(raw)] = raw
            wire = torch.frombuffer(packet, dtype=torch.uint8).to(device)
            dist.broadcast(wire, 0)
            packet = bytes(wire.cpu().tolist())
            size = int.from_bytes(packet[:2], "little")
            if size:
                data[0] = json.loads(packet[2:2+size])
            else:
                dist.broadcast_object_list(data, src=0, device=device)
        else:
            dist.broadcast_object_list(data, src=0, device=device)
    changed = {}
    for key, value in (data[0] or {}).items():
        if key in ("trap_share", "trap_online_share"):
            source = getattr(args, "trap_source", "file")
            enabled = (source == "mixed" if key == "trap_online_share"
                       else source == "online" or getattr(args, "trap_bank", None))
            if not enabled or type(value) not in (float, int) or not 0 <= value <= 1:
                if rank() == 0:
                    print(f"overrides.json: {key} needs an active source and a probability in [0, 1]", flush=True)
                continue
        if key == "grad_clip" and (type(value) not in (int, float) or not 0 <= value < math.inf):
            if rank() == 0:
                print("overrides.json: grad_clip must be a finite nonnegative number", flush=True)
            continue
        if key in OVERRIDABLE and getattr(args, key) != value:
            setattr(args, key, type(getattr(args, key))(value))
            changed[key] = getattr(args, key)
    if changed and rank() == 0:
        print(f"overrides applied: {changed}", flush=True)
    return changed


def load_shared(out):
    actual = int(os.environ.get("WORLD_SIZE", 1))
    folder = Path(out)
    # A distributed last.pt has no live simulation objects. Map its storages
    # lazily through the shared OS page cache, also for a wrong-N resume.
    managed = _helper is not None or actual > 1 or any(folder.glob("checkpoint-*"))
    location = "cpu" if managed else None
    if not managed and ("KF_CUDA_MEM_FRACTION" in os.environ or "KF_CUDA_MEM_GB" in os.environ):
        # A legacy single-rank resume restores CUDA storages before launch().
        capped = set()

        def cap_before_restore(storage, tag):
            if tag.startswith("cuda") and tag not in capped:
                set_cuda_cap(torch.device(tag))
                capped.add(tag)
            return None  # regular deserialization onto the saved device

        location = cap_before_restore
    state = torch.load(folder/"last.pt", weights_only=False, map_location=location,
                       mmap=True if managed else None)
    expected = state.get("world_size", 1)
    if _helper is not None:
        if expected != _helper.n or "async_history" not in state:
            raise ValueError("Helper needs a checkpoint published by the current asynchronous run")
    elif expected != actual:
        if not ASYNC_RANKS or "async_history" not in state or state["args"].get("actor_learner"):
            raise ValueError(f"Checkpoint world size {expected}; requested {actual}. Resume requires the same N.")
        if int(os.environ.get("RANK", 0)) == 0:
            print(f"resume: {expected} ranks saved, {actual} ranks now", flush=True)
            if expected > actual:
                print("resume: dropped ranks " + ", ".join(map(str, range(actual, expected))), flush=True)
    return state


def take(obs, idx):
    if isinstance(obs, BankObservation):
        return BankObservation(**{f.name: getattr(obs, f.name)[idx] for f in fields(obs) if f.name != "maze"},
                               maze=obs.bank_planes)
    return tobs.Obs(**{f.name: getattr(obs, f.name)[idx] for f in fields(obs)})


def inference_weights(weights):
    if "opponent_critic.offset" in weights:
        return {k: v for k, v in weights.items() if not k.startswith("opponent_critic.")}
    return weights


def payload(net):
    return dict(config=asdict(net.config), policy=inference_weights(net.state_dict()),
                contract_version=getattr(net.config, "contract_version", tobs.VERSION))


def model_from(data, device, *, prefer_ema=False):
    version = data["contract_version"]
    if (version not in (tobs.VERSION, getattr(tobs, "TOPO_VERSION", tobs.VERSION))
            or data["config"].get("contract_version", tobs.VERSION) != version):
        raise ValueError("Observation contract version mismatch")
    weights = data["ema"] if prefer_ema and data.get("ema") is not None else data["policy"]
    model = Network(NetConfig(**data["config"])).to(device)
    # Present in QAT policies, EMAs and queued league snapshots. The strict
    # load restores every calibrated unit and input table along with the weights.
    if "layers.actor.weight" in weights:
        model = prepare_qat(model)
    model.load_state_dict(inference_weights(weights))
    return model


def checkpoint_ema(path, device):
    # last.pt also contains trusted simulator objects. Map its storage to CPU
    # so only the requested model is copied to the training device.
    data = torch.load(path, map_location="cpu", weights_only=False)
    return model_from(data, device, prefer_ema=True)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


class EmptyFeatures:
    """Stand-in for the remote smoke run while feature package A is being written."""

    def __init__(self, sim):
        self.obs = tobs.empty_obs(sim.n, sim.device)

    def reset(self, env_ids):
        pass

    def after_step(self, sim, actions):
        pass

    def observe(self, sim):
        return self.obs


def load_bank(args, device):
    if args.mazes:
        # KF_BANK_CPU=1: build the bank on the CPU; the shared-GPU proxy crashed on the GPU build's start-up burst.
        bank = MazeBank.from_jsonl(args.mazes, args.maze_limit or None,
                                   device="cpu" if os.environ.get("KF_BANK_CPU") == "1" else device)
    elif args.smoke:
        bank = MazeBank.from_records([dict(w=4, h=4, hw="1111"+"0000"*3+"1111",
                                           vw="1111"+"0000"*3+"1111", tanks=[[10, 10]])])
    else:
        raise ValueError("Supply --mazes for training")
    return bank.to(device)


def bank_digest(args):
    if not args.mazes:
        return "builtin-smoke-v1"
    with open(args.mazes, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def world_without_bank(world):
    """Shallow shells preserve the shared live tensor storage during synchronous save."""
    shards = []
    for sim, feat in world:
        shell, history = copy.copy(sim), copy.copy(feat)
        shell.bank = None
        if hasattr(history, "sim"):
            history.sim = shell
        shards.append((shell, history))
    return shards


def new_world(args, device, *, seed=None):
    bank = load_bank(args, device)
    try:
        from tfeat2 import FeatureState
    except ModuleNotFoundError as exc:
        if exc.name != "tfeat2" or not args.smoke:
            raise
        FeatureState = EmptyFeatures
    # Forecast tables temporarily expand by seat x 9 moves x 10 slots x 48
    # frames. Shards share the immutable device bank and bound that working set.
    world = []
    seed = rank_seed(args.seed) if seed is None else seed
    for start in range(0, args.envs, args.sim_batch):
        sim = TensorSim(min(args.sim_batch, args.envs-start), bank, device, seed=seed+start)
        sim.reset()
        feat = FeatureState(sim)
        feat.reset(sim.env_ids)
        world.append((sim, feat))
    return world


def observe(world, league=None):
    parts = []
    for i, (sim, feat) in enumerate(world):
        if league is not None and league.frame_graphs:
            parts.append(league.frame_graphs[i][1]())
        else:
            parts.append(feat.observe(sim))
    if len(parts) == 1:
        return parts[0]
    if isinstance(parts[0], BankObservation) and all(
            isinstance(p, BankObservation) and p.bank_planes is parts[0].bank_planes for p in parts):
        return BankObservation(**{f.name: torch.cat([getattr(p, f.name) for p in parts])
                                  for f in fields(tobs.Obs) if f.name != "maze"}, maze=parts[0].bank_planes)
    return tobs.Obs(**{f.name: torch.cat([getattr(part, f.name) for part in parts])
                       for f in fields(tobs.Obs)})


HEURISTICS = {"fable": ("theur", "FableGPU"), "astra": ("theur_astra", "AstraGPU"),
              "gemini": ("theur_gemini", "GeminiGPU")}


def heuristic_factory(name):
    from importlib import import_module
    module, cls = HEURISTICS[name]
    controller = getattr(import_module(module), cls)

    def create(sim, previous_actions):
        seat = torch.arange(2, device=sim.device)
        seeds = (sim.env_ids[:, None]*2654435761 + (sim.gen.initial_seed() & 0xffffffff) + 97*seat) & 0xffffffff
        return controller(sim, previous_actions=previous_actions, rng_seed=seeds)

    return create


class HeuristicRival:
    """One stateful button controller per simulation shard, fixed across PPO updates."""

    def __init__(self, name, world, saved=None):
        self.name = name
        self.bots = []
        self.previous = []
        if world is None:
            raise ValueError("Heuristic opponents require the live simulation shards")
        factory = heuristic_factory(name)
        for i, (sim, _) in enumerate(world):
            previous = torch.full_like(sim.fired, 8)
            bot = factory(sim, previous_actions=previous)
            if saved is not None:
                state, buttons = saved[i]
                vars(bot).update(state)
                previous.copy_(buttons)
            self.bots.append(bot)
            self.previous.append(previous)

    def state(self):
        # Reconstruct the native workspaces. Save the controller's episode memory,
        # RNG and last executed buttons without following its reference to MazeBank.
        shards = []
        for bot, previous in zip(self.bots, self.previous, strict=True):
            state = {k: v for k, v in vars(bot).items()
                     if k not in ("sim", "scratch", "_dummy_audit") and v is not previous}
            shards.append((state, previous))
        return dict(heuristic=self.name, shards=shards)

    def force_logits(self, logits, assigned, seat, slot):
        start = 0
        for bot in self.bots:
            sim = bot.sim
            shard = slice(start, start+sim.n)
            mask = (assigned[shard, None] == slot) & (seat[shard, None] == torch.arange(2, device=seat.device))
            buttons = bot.act(mask & sim.alive & ~sim.frozen[:, None])
            rows, cols = mask.nonzero(as_tuple=True)
            logits[start+rows, cols] = -1e9
            logits[start+rows, cols, buttons[rows, cols]] = 0.
            start += sim.n

    def after_step(self, shard, actions, reset):
        bot = self.bots[shard]
        bot.record_actions(actions)
        if len(reset):
            bot.reset(reset)
            self.previous[shard][reset] = 8


class Rival:
    def __init__(self, name, model, root=None, cache=1024, *, bf16=False):
        self.name = name
        self.model = model.eval().requires_grad_(False)
        self.root = root
        self.original = {}
        if bf16:
            for net in (model, root):
                if not isinstance(net, Network):
                    continue
                originals = {}
                for path, layer in net.named_modules():
                    # Transformer blocks can dispatch fused operators which read
                    # parameters directly. The utility head explicitly disables AMP.
                    if type(layer) is nn.Linear and path != "utility" and not path.startswith("bullets.blocks."):
                        for key, param in layer.named_parameters(recurse=False):
                            originals[f"{path}.{key}"] = param.detach().cpu()
                        layer.to(torch.bfloat16)
                self.original[net] = originals
        # Hold more than the slot's working set (about 0.45 x envs / slots), or every frame re-encodes mazes.
        self.cache = MazeCache(capacity=cache)
        self.forward_mode = None

    def act(self, obs, seats):
        cells = None if self.root is None else self.root.maze_cells(obs, self.cache)
        logits, _ = self.model.act(obs, cache=self.cache, maze_cells=cells, observer=seats)
        return logits[:, 0]

    def state(self):
        def checkpoint(net):
            data = payload(net)
            data["policy"].update(self.original.get(net, {}))
            return data
        return dict(name=self.name, **checkpoint(self.model),
                    maze_root=None if self.root is None else checkpoint(self.root))


class FrameGraph:
    """Own one fixed-shape capture. The first actual call warms its capture stream."""

    failures = set()

    def __init__(self, fn, label, device):
        self.fn, self.label, self.device = fn, label, device
        self.graph = self.stream = None
        self.inputs = self.outputs = None

    def __call__(self, *args):
        with torch.cuda.device(self.device):
            return self.run(args)

    def run(self, args):
        if self.graph is None and self.label in self.failures:
            return self.fn(*args)
        main = torch.cuda.current_stream()
        if self.stream is None:
            self.stream = torch.cuda.Stream()
            self.inputs = tuple(torch.empty_like(x) for x in args)
            warm = True
        else:
            warm = False
        for static, x in zip(self.inputs, args, strict=True):
            static.copy_(x)
        if self.graph is None:
            self.stream.wait_stream(main)
            if warm:
                with torch.cuda.stream(self.stream):
                    result = self.fn(*self.inputs)
                main.wait_stream(self.stream)
                tensors = (vars(result).values() if isinstance(result, tobs.Obs) else
                           result if isinstance(result, tuple) else (result,))
                for tensor in tensors:
                    tensor.record_stream(main)
                return result
            try:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.stream, capture_error_mode="thread_local"):
                    outputs = self.fn(*self.inputs)
                self.graph, self.outputs = graph, outputs
            except Exception as exc:
                torch.cuda.set_stream(main)
                self.disable(exc)
                return self.fn(*args)
        try:
            self.graph.replay()
        except RuntimeError as exc:
            # An unsupported launch has submitted no work. Never retry an
            # asynchronous execution error against mutable simulation state.
            if not any(s in str(exc).lower() for s in ("not supported", "unsupported", "not implemented")):
                raise
            self.disable(exc)
            return self.fn(*args)
        return self.outputs

    def disable(self, exc):
        if self.label not in self.failures:
            print(f"Rollout graph {self.label} fell back to uncaptured execution: {exc}", flush=True)
            self.failures.add(self.label)
        self.graph = self.outputs = self.inputs = self.stream = None


class ForwardMode:
    """Maze lookup stays outside the fixed-shape two-seat or observer forward."""

    def __init__(self, model, compile_forward, graph):
        self.act = model.act
        self.device = next(model.parameters()).device
        self.graph = graph
        self.calls = {}
        if compile_forward:
            self.act = torch.compile(model.act, dynamic=False, options={"triton.cudagraphs": False})

    def __call__(self, obs, cells, seats=None):
        act = self.act
        has_observer = seats is not None

        def forward(*args):
            inputs = SeatInputs(*args[:len(SeatInputs._fields)])
            observer = args[-1] if has_observer else None
            # Capture casts as graph nodes so in-place optimizer updates stay visible.
            with torch.autocast("cuda", enabled=torch.is_autocast_enabled(),
                                dtype=torch.get_autocast_gpu_dtype(), cache_enabled=False):
                return act(inputs, maze_cells=args[len(SeatInputs._fields)], observer=observer)

        args = (*(getattr(obs, k) for k in SeatInputs._fields), cells)
        if seats is not None:
            args += (seats,)
        if not self.graph:
            return forward(*args)
        size = len(cells)
        if size not in self.calls:
            self.calls[size] = FrameGraph(forward, "rival" if seats is not None else "learner", self.device)
        # The next equal-size chunk reuses the same graph outputs.
        return tuple(x.clone() for x in self.calls[size](*args))


class NeonRival:
    """Dedicated lanes in shard zero. Recreate opaque WASM state by replaying
    the current episodes' executed buttons before the first resumed request.
    """
    name = "neon3"

    def __init__(self, args, world, saved=None):
        from tcpurival import NeonPool, worker_share
        self.sim, self.feat = world[0]
        partition = rival_worker_ranks(args)
        workers = worker_share(args.neon_workers, partition, rank()) if rank() < partition else 0
        self.n = min(self.sim.n, workers*args.neon_envs_per_worker)
        self.pool = None
        self.desyncs = 0
        self.waiting = False
        if not self.n:
            return
        self.pool = NeonPool(args.neon_dir, workers, args.neon_envs_per_worker, mazes=args.mazes)
        self.seed_bank = [s for s, i in self.pool.maze_ids.items() if i < len(self.sim.bank)]
        # Neon 3 keeps its own exact (float64) copy of the match and drops out when the observed state leaves its
        # tolerance; the float32 training simulation drifts away from it (about a third of Neon rounds were lost
        # in R1.1). Simulate the Neon lanes once more in float64 on the CPU (host C physics, equal to the engine),
        # show Neon that state, and overwrite the training lanes with it after every step. KF_NEON_EXACT=0: off.
        self.exact = None
        if os.environ.get("KF_NEON_EXACT", "1") != "0":
            self.exact = TensorSim(self.n, self.sim.bank, device="cpu", dtype=torch.float64)
            self.exact.reset()
        size = (args.cap_range or (args.cap, args.cap))[1] + 152
        if saved is not None:
            size = max(size, len(saved["tape"]))
        self.tape = torch.zeros((size, self.n, 2), dtype=torch.uint8, device=self.sim.device)
        self.seeds = torch.zeros_like(self.sim.frame[:self.n])
        self.seats = torch.zeros_like(self.seeds)
        if saved is not None:
            self.seeds.copy_(saved["seeds"])
            self.seats.copy_(saved["seats"])
            self.tape[:len(saved["tape"])].copy_(saved["tape"])
            self.desyncs = saved["desyncs"]
            self.restore_workers()

    def start(self, ids, seat):
        from tcpurival import apply_starts
        ids = ids[ids < self.n]
        if not len(ids):
            return
        indices = torch.randint(len(self.seed_bank), (len(ids),), device=ids.device).tolist()
        seeds = [self.seed_bank[i] for i in indices]
        records = self.pool.begin(ids.tolist(), seeds, seat[ids].tolist())
        apply_starts(self.sim, ids, records, [self.pool.maze_ids[s] for s in seeds])
        if self.exact is not None:
            apply_starts(self.exact, ids.cpu(), records, [self.pool.maze_ids[s] for s in seeds])
        self.feat.reset(ids)
        self.seats[ids] = seat[ids]
        self.seeds[ids] = ids.new_tensor(seeds)

    def restore_workers(self):
        from tcpurival import apply_starts
        exact = self.exact is not None
        shadow = TensorSim(self.n, self.sim.bank, device="cpu" if exact else self.sim.device,
                           dtype=torch.float64 if exact else self.sim.dtype)
        shadow.reset()
        lengths = self.sim.frame[:self.n]
        # Right-align episodes so every slot finishes at the saved frame.
        for remaining in range(int(lengths.max()), -1, -1):
            ids = (lengths == remaining).nonzero().flatten()
            if len(ids):
                seeds = self.seeds[ids].tolist()
                records = self.pool.begin(ids.tolist(), seeds, self.seats[ids].tolist())
                apply_starts(shadow, ids, records, [self.pool.maze_ids[s] for s in seeds])
            if remaining:
                self.pool.request(shadow)
                buttons = self.pool.collect()
                active = lengths.new_tensor(self.pool.env_ids)
                executed = self.tape[lengths[active]-remaining, active].long()
                if self.pool.desynced_env_ids or not torch.equal(buttons.to(executed.device), executed.gather(
                        1, self.seats[active,None]).flatten()):
                    raise RuntimeError("Neon continuation diverged while restoring its action history")
                action = torch.full_like(shadow.fired, 8)
                action[active.to(shadow.device)] = executed.to(shadow.device)
                shadow.step(action)
        if exact:
            self.exact = shadow

    def request(self):
        if self.pool and not self.waiting:
            self.pool.request(self.sim if self.exact is None else self.exact)
            self.waiting = True

    # Per-maze tables, set identically in both simulations by set_maze.
    STATIC = ("mw", "mh", "scale", "half_t", "gx", "gy", "hw", "vw", "wall_bands", "maze_id", "env_ids")

    def mirror(self, action, scored):
        """Advance the float64 copy with the executed buttons; put its state into the training lanes."""
        if not self.pool or self.exact is None:
            return
        n = self.n
        done = self.exact.step(action[:n].to("cpu"))
        for name, value in vars(self.exact).items():
            if (name in self.STATIC or not torch.is_tensor(value) or value.dim() == 0 or value.shape[0] != n):
                continue
            target = getattr(self.sim, name, None)
            if torch.is_tensor(target) and target.shape[0] == self.sim.n and target.shape[1:] == value.shape[1:]:
                target[:n].copy_(value)
        scored[:n] = done.to(scored.device)

    def force(self, logits):
        if not self.pool:
            return
        buttons = self.pool.collect().to(logits.device)
        self.waiting = False
        ids = self.seats.new_tensor(self.pool.env_ids)
        seats = self.seats[ids]
        logits[ids, seats] = -1e9
        logits[ids, seats, buttons] = 0.

    def state(self):
        return dict(neon=True, **(dict(seeds=self.seeds, seats=self.seats, tape=self.tape,
                                      desyncs=self.desyncs) if self.pool else {}))

    def close(self):
        if self.pool:
            self.pool.close()


class WheelRival:
    """Fixed CPU lanes following the Neon prefix, optionally spanning sim shards."""
    name = "wheel08"

    def __init__(self, args, world, offset, saved=None):
        from tcpurival import worker_share
        from twheel import WheelPool
        self.sims = tuple(sim for sim, _ in world)
        self.offset = offset
        partition = rival_worker_ranks(args)
        workers = worker_share(args.wheel_workers, partition, rank()) if rank() < partition else 0
        self.first_worker = sum(worker_share(args.wheel_workers, partition, r) for r in range(min(rank(), partition)))
        self.n = min(args.envs-offset, workers*args.wheel_envs_per_worker)
        self.pool = None
        self.waiting = False
        self.ids = self.seats = None
        if self.n:
            self.pool = WheelPool(args.wheel_dir, workers, args.wheel_envs_per_worker)
            if saved is not None:
                try:
                    self.pool.restore(saved["pool"], self.sims)
                except BaseException:
                    self.pool.close()
                    raise
                self.waiting = saved["waiting"]
                self.ids, self.seats = saved["ids"], saved["seats"]

    def start(self, ids, seats, assigned, slot):
        ids = ids[(ids >= self.offset) & (ids < self.offset+self.n)]
        if len(ids):
            assigned[ids] = slot
            self.pool.begin(ids.tolist(), seats[ids].tolist())
            self.ids = ids.new_tensor(self.pool.env_ids)
            self.seats = seats[self.ids]

    def request(self):
        if self.ids is not None and not self.waiting:
            self.pool.request(self.sims)
            self.waiting = True

    def force(self, logits):
        if self.waiting:
            actions = self.pool.actuate(self.pool.collect())
            self.waiting = False
            logits[self.ids, self.seats] = -1e9
            logits[self.ids, self.seats, actions] = 0.

    def state(self):
        return dict(wheel=True, pool=self.pool.state() if self.pool else None,
                    waiting=self.waiting, ids=self.ids, seats=self.seats)

    def worker_totals(self, total):
        # CPU counters in machine-wide worker order. Include ranks without lanes
        # in the same reduction when a run has fewer workers than ranks.
        rows = torch.zeros(total, 3, dtype=torch.float64)
        if self.pool:
            group = slice(self.first_worker, self.first_worker + self.pool.workers)
            for col, values in enumerate((self.pool.decisions, self.pool.act_seconds, self.pool.service_seconds)):
                rows[group, col] = torch.from_numpy(values)
        return rows

    def close(self):
        if self.pool:
            self.pool.close()


class League:
    """Stable slots. Eviction only overwrites an unassigned snapshot."""

    def __init__(self, args, model, device, saved=None, *, seed_snapshot=True, world=None, fresh_update=None):
        self.device = device
        self.args = args
        names = getattr(args, "heuristic_rival", [])
        self.neon_slot = args.pool + len(args.rival) + len(names)
        self.neon = self.wheel = None
        self.wheel_slot = self.neon_slot + bool(getattr(args, "neon_workers", 0))
        slots = self.wheel_slot + bool(getattr(args, "wheel_workers", 0))
        self.heuristics = []
        self.rivals = {}
        self.order = []
        self.draining = None
        self.pending = None
        self.assigned = torch.full((args.envs,), -1, device=device, dtype=torch.long)
        self.seat = torch.zeros_like(self.assigned)
        self.trap_bank = None
        self.curriculum = None
        if getattr(args, "trap_bank", None) and getattr(args, "trap_source", "file") != "online":
            from ttrapbank import TrapBank
            self.trap_bank = TrapBank.load(args.trap_bank, bank_digest(args), world[0],
                                           getattr(args, "trap_bank_sha256", None))
            args.trap_bank_sha256 = self.trap_bank.sha256
        if hasattr(args, "trap_source"):
            from ttrapbank import TrapCurriculum
            self.curriculum = TrapCurriculum(args, world, self.trap_bank, (saved or {}).get("curriculum"))
            if fresh_update is not None:
                # A preloaded bank ready at zero joins the ongoing mixing ramp.
                # A bank below the threshold will start its ramp when it fills.
                self.curriculum.update = fresh_update
        if self.trap_bank is not None or self.curriculum is not None:
            self.trap_start = torch.zeros_like(self.assigned, dtype=torch.bool)
            if saved and "trap_start" in saved:
                self.trap_start.copy_(saved["trap_start"])
                if self.curriculum and "curriculum" not in saved:
                    self.curriculum.role.masked_fill_(self.trap_start, 5)
        self.caps = torch.zeros_like(self.assigned)
        self.tally = torch.zeros(slots, 4, dtype=torch.long, device=device)
        self.recent = torch.zeros_like(self.tally, dtype=torch.float32)
        self.slot_bounds = torch.arange(slots+1, device=device)
        self.next_routes = None
        self.stream = (torch.cuda.Stream(device) if getattr(args, "rival_stream", False)
                       and torch.device(device).type == "cuda" else None)
        cuda = torch.device(device).type == "cuda"
        self.bf16_rivals = (os.environ.get("KF_BF16_RIVALS") == "1" and cuda and args.amp
                            and amp_dtype(torch.device(device)) == torch.bfloat16)
        self.graph = cuda and os.environ.get("KF_ROLLOUT_GRAPH") == "1"
        self.compile_forward = cuda and os.environ.get("KF_COMPILE_ROLLOUT") == "1"
        self.nosync = cuda and os.environ.get("KF_ROLLOUT_NOSYNC") == "1"
        self.frame_graphs = []
        self.learner_forward = None
        self.eligible_key = self.eligible_slots = None
        if self.graph or self.nosync:
            from tkern import frame_enabled
            native = world and all(frame_enabled(sim) and not isinstance(feat, EmptyFeatures)
                                   for sim, feat in world)
            workers = names or getattr(args, "neon_workers", 0) or getattr(args, "wheel_workers", 0)
            self.nosync = bool(self.nosync and native and not workers)
            if self.nosync:
                bank = world[0][0].bank
                self.bank_scales = maze_scales(bank.w, bank.h)
            if self.graph and native and not workers and os.environ.get("KF_GHOSTS") in (None, "kernel"):
                for sim, feat in world:
                    def advance(action, sim=sim, feat=feat):
                        scored = sim.step(action)
                        feat.after_step(sim, action)
                        return scored
                    self.frame_graphs.append((FrameGraph(advance, "step and history", sim.tx.device),
                                              FrameGraph(lambda s=sim, f=feat: f.observe(s), "observe", sim.tx.device)))
        # Use the exact slot lengths and cold maze batches for the first draw.
        # Padding either forward can change a BF16 logit enough to select a
        # different action for the same multinomial random draw.
        self.initial_forward = self.nosync
        if self.graph or self.compile_forward:
            self.learner_forward = ForwardMode(model, self.compile_forward, self.graph)
        if saved is not None:
            if fresh_update is None:
                for k in ("assigned", "seat", "caps"):
                    setattr(self, k, saved[k])
            for k in ("tally", "recent", "order", "draining", "pending"):
                setattr(self, k, saved[k])
            if self.tally.size(0) < slots:
                # Enabling Wheel on a running league adds one permanent slot.
                # Existing episodes finish with their original rival.
                self.tally = torch.cat((self.tally, torch.zeros_like(self.tally[:1])))
                self.recent = torch.cat((self.recent, torch.zeros_like(self.recent[:1])))
            for slot, data in saved["rivals"].items():
                if "neon" in data:
                    self.neon = self.rivals[slot] = NeonRival(args, world, data)
                elif "wheel" in data:
                    self.wheel = self.rivals[slot] = WheelRival(args, world, self.neon.n if self.neon else 0, data)
                elif "heuristic" in data:
                    rival = HeuristicRival(data["heuristic"], world, data["shards"])
                    self.rivals[slot] = rival
                    self.heuristics.append(rival)
                else:
                    self.install(slot, data["name"], data)
        if saved is None:
            if seed_snapshot and not getattr(args, "critic_warmup", 0):
                self.snapshot(model, 0)
            for j, path in enumerate(args.rival):
                data = torch.load(path, map_location="cpu", weights_only=True)
                self.install(args.pool+j, f"external-{j}:{path}", data)
        if saved is None or fresh_update is not None:
            for slot, name in enumerate(names, args.pool + len(args.rival)):
                rival = HeuristicRival(name, world)
                self.rivals[slot] = rival
                self.heuristics.append(rival)
            if getattr(args, "neon_workers", 0):
                self.neon = self.rivals[self.neon_slot] = NeonRival(args, world)
        if getattr(args, "wheel_workers", 0) and self.wheel is None:
            self.wheel = self.rivals[self.wheel_slot] = WheelRival(args, world, self.neon.n if self.neon else 0)
        if saved is None or fresh_update is not None:
            self.assign(torch.arange(args.envs, device=device))
            if hasattr(self, "trap_start"):
                offset = 0
                for sim, feat in world:
                    tags = self.trap_start[offset:offset + sim.n]
                    self.reset_traps(sim, feat, torch.ones_like(tags), offset)
                    offset += sim.n

    def install(self, slot, name, data):
        net = model_from(data, self.device)
        root = None
        if net.config.role == "leaf":
            # Leaf exports can embed the matching root as a normal checkpoint.
            if data.get("maze_root") is None:
                raise ValueError("A leaf rival checkpoint must include its matching maze_root")
            root = model_from(data["maze_root"], self.device).eval().requires_grad_(False)
        self.rivals[slot] = Rival(name, net, root, getattr(self.args, "rival_cache", 1024), bf16=self.bf16_rivals)

    def reset_traps(self, sim, feat, done, offset):
        tags = self.trap_start[offset:offset + sim.n]
        if self.curriculum is not None:
            return self.curriculum.reset(sim, feat, done, self.args.trap_share, tags, offset)
        return self.trap_bank.reset(sim, feat, done, self.args.trap_share, tags)

    def state(self, *, include_curriculum=True):
        return dict(order=self.order, draining=self.draining, pending=self.pending, assigned=self.assigned,
                    **({"trap_start": self.trap_start} if hasattr(self, "trap_start") else {}),
                    **({"curriculum": self.curriculum.state()} if include_curriculum and self.curriculum else {}),
                    seat=self.seat, caps=self.caps, tally=self.tally, recent=self.recent,
                    rivals={s: r.state() for s, r in self.rivals.items()})

    def snapshot(self, policy, update, *, scheduled=None, busy=None):
        if scheduled is None:
            scheduled = not self.order or update % self.args.snapshot_every == 0
        if len(self.order) < self.args.pool:
            slot = len(self.order)
        else:
            if busy is None and world_size() == 1:
                busy = set(self.assigned.unique().tolist())
            elif busy is None:
                used = torch.zeros(len(self.tally)+1, dtype=torch.int32, device=self.device)
                used[self.assigned+1] = 1
                busy = set(reduced(used, dist.ReduceOp.MAX)[1:].nonzero().flatten().tolist())
            slot = next((s for s in self.order if s not in busy), None)
            if slot is None:
                self.draining = self.order[0]
                if scheduled:
                    # Capture at K even when every slot is mid-round. Only the
                    # latest waiting generation needs staging off the device.
                    weights = {k: v.detach().to("cpu", copy=True) for k, v in payload(policy)["policy"].items()}
                    self.pending = (update, dict(config=asdict(policy.config), policy=weights,
                                                 contract_version=getattr(policy.config, "contract_version", tobs.VERSION)))
                return False
            self.order.remove(slot)
            del self.rivals[slot]
        self.tally[slot].zero_()
        self.recent[slot].zero_()
        if scheduled:
            snapshot = copy.deepcopy(policy)
            if hasattr(snapshot, "opponent_critic"):
                del snapshot.opponent_critic
            self.rivals[slot] = Rival(f"snapshot-{update}", snapshot, None,
                                      getattr(self.args, "rival_cache", 1024), bf16=self.bf16_rivals)
        else:
            generation, data = self.pending
            self.install(slot, f"snapshot-{generation}", data)
        self.order.append(slot)
        self.draining = None
        self.pending = None
        return True

    def assign(self, ids, *, mask=None, generator=None):
        if not len(ids):
            return
        a = self.args
        eligible = [s for s in self.rivals if s != self.draining and s not in (self.neon_slot, self.wheel_slot)]
        if _helper is not None:
            eligible = [s for s in eligible if s not in _helper.retiring]
        if eligible and a.league:
            if mask is None:
                slots = torch.tensor(eligible, device=self.device)
            else:
                key = tuple(eligible)
                if key != self.eligible_key:
                    self.eligible_slots = torch.cat([self.slot_bounds[s:s+1] for s in key])
                    self.eligible_key = key
                slots = self.eligible_slots
            results = self.recent[slots]
            # One prior win and loss. Compute 1 - win rate directly so a long
            # winning streak cannot round every weight to zero in float32.
            nonwin = (results[:, 1:].sum(1) + 1.) / (results.sum(1) + 2.)
            weights = nonwin.square()
            probs = (1 - a.pfsp_floor) * weights / weights.sum() + a.pfsp_floor / len(slots)
            if mask is None:
                picked = slots[torch.multinomial(probs, len(ids), replacement=True)]
            else:
                draw = torch.rand(len(ids), device=self.device, generator=generator)
                picked = slots[torch.searchsorted(probs.cumsum(0), draw, right=True).clamp_max(len(slots)-1)]
            plays = torch.rand(len(ids), device=self.device, generator=generator) < a.league
            assigned = torch.where(plays, picked, -1)
        else:
            assigned = -1
        seat = torch.randint(2, (len(ids),), device=self.device, generator=generator)
        lo, hi = a.cap_range or (a.cap, a.cap)
        caps = torch.randint(lo, hi+1, (len(ids),), device=self.device, generator=generator)
        if mask is not None:
            self.assigned.copy_(torch.where(mask, assigned, self.assigned))
            self.seat.copy_(torch.where(mask, seat, self.seat))
            self.caps.copy_(torch.where(mask, caps, self.caps))
            # The following observation gives the asynchronous count copy a head start.
            if self.rivals:
                self.next_routes = self.device_routes()
            return
        self.next_routes = None
        self.assigned[ids], self.seat[ids], self.caps[ids] = assigned, seat, caps
        if self.neon:
            self.assigned[ids[ids < self.neon.n]] = self.neon_slot
            self.neon.start(ids, self.seat)
        if self.wheel:
            self.wheel.start(ids, self.seat, self.assigned, self.wheel_slot)

    def learner(self):
        seats = torch.arange(2, device=self.device)
        return (self.assigned[:, None] < 0) | (self.seat[:, None] != seats)

    def critic_context(self):
        # Index zero is self-play. PFSP tracks wins from the learning seat's perspective.
        totals = self.recent
        win_rate = (totals[:, 0] + 1.) / (totals.sum(1) + 2.)
        rates = torch.cat((win_rate.new_full((1,), .5), win_rate))
        slot = self.assigned + 1
        return slot, rates[slot]

    def record(self, ids, outcomes):
        if self.nosync:
            if len(self.tally):
                result = outcomes.gather(1, (1-self.seat)[:, None]).flatten()
                played = ids & (self.assigned >= 0) & (result >= 0)
                key = torch.where(played, self.assigned * 4 + result, 0)
                delta = torch.zeros_like(self.tally)
                delta.view(-1).scatter_add_(0, key, played.long())
                if world_size() > 1:
                    dist.all_reduce(delta, group=_role_group)
                self.tally += delta
                self.recent += delta
            return
        played = ids[self.assigned[ids] >= 0]
        key = self.assigned[played] * 4 + outcomes[played, 1-self.seat[played]]
        if world_size() > 1:
            delta = torch.zeros_like(self.tally)
            delta.view(-1).scatter_add_(0, key, torch.ones_like(key))
            dist.all_reduce(delta, group=_role_group)
            self.tally += delta
            self.recent += delta
        else:
            self.tally.view(-1).scatter_add_(0, key, torch.ones_like(key))
            self.recent.view(-1).scatter_add_(0, key, torch.ones_like(key, dtype=self.recent.dtype))

    def device_routes(self):
        owners, order = self.assigned.sort()
        bounds = torch.searchsorted(owners, self.slot_bounds)
        return order, (bounds, AsyncCounts(bounds.diff()))

    def prepare(self):
        """Group controlled environments and mark the observation ready for the rival stream."""
        if not self.rivals:
            return None
        if self.nosync and not self.initial_forward:
            order, bounds = self.next_routes if self.next_routes is not None else self.device_routes()
            self.next_routes = None
        else:
            owners, order = self.assigned.sort()
            bounds = torch.searchsorted(owners, self.slot_bounds).tolist()
        ready = None
        if self.stream is not None:
            ready = torch.cuda.Event()
            ready.record()
        return order, bounds, ready

    def rival_pages(self, order, bounds, slot, limit):
        """Yield unique device indices per page. Ignore padded rows on writeback."""
        fixed = not self.initial_forward and (self.nosync or self.graph or self.compile_forward)
        if fixed:
            expected = math.ceil(len(order)*self.args.league/max(1, len(self.tally)))
            limit = min(limit, len(order), 1 << (max(32, expected)-1).bit_length())
        if self.nosync and not self.initial_forward:
            edges, hint = bounds
            n = len(order)
            start = 0
            while start < hint.get(slot, n):
                offset = torch.arange(start, start+limit, device=order.device)
                ids = order[(edges[slot] + offset) % n]
                valid = offset < edges[slot+1] - edges[slot]
                # Padded inputs repeat one row, avoiding unrelated maze-cache misses.
                yield ids, valid, torch.where(valid, ids, ids[:1])
                start += limit
        else:
            selected = order[bounds[slot]:bounds[slot+1]]
            for ids in selected.split(limit):
                if len(ids):
                    if fixed and len(ids) < limit:
                        offset = torch.arange(limit, device=ids.device)
                        # The caller discards the repeated tail before writeback.
                        padded = ids[offset.clamp_max(len(ids)-1)]
                        yield padded, len(ids), padded
                    else:
                        yield ids, None, ids

    def play(self, obs, logits, prep=None):
        if not self.rivals:
            return
        order, bounds, ready = prep if prep is not None else self.prepare()
        side = self.stream if ready is not None else None
        # Network rivals: on the second stream they run beside the learner's forward (already queued); their
        # maze-cache reads synchronise only that stream. Each environment has one rival, so writes are disjoint.
        results = []
        if side is not None:
            side.wait_event(ready)
        with torch.cuda.stream(side) if side is not None else nullcontext():
            for slot, rival in self.rivals.items():
                if not isinstance(rival, Rival):
                    continue
                limit = self.args.forward_batch
                if self.nosync and not self.initial_forward:
                    rival.cache.capacity = max(1, rival.cache.capacity)
                    limit = min(limit, rival.cache.capacity, len(order))
                    rival.cache.device_lookup = True
                for ids, valid, inputs in self.rival_pages(order, bounds, slot, limit):
                    seats = self.seat[inputs]
                    part = take(obs, inputs)
                    if not self.initial_forward and (self.graph or self.compile_forward):
                        if rival.forward_mode is None:
                            rival.forward_mode = ForwardMode(rival.model, self.compile_forward, self.graph)
                        encoder = rival.root if rival.root is not None else rival.model
                        cells = encoder.maze_cells(part, rival.cache)
                        out = rival.forward_mode(part, cells, seats)[0][:, 0]
                    else:
                        out = rival.act(part, seats)
                    if isinstance(valid, int):
                        ids, seats, out, valid = ids[:valid], seats[:valid], out[:valid], None
                    results.append((ids, seats, out, valid))
        if side is not None:
            main = torch.cuda.current_stream()
            main.wait_stream(side)
            for result in results:
                for v in result:
                    if v is not None:
                        v.record_stream(main)
        for ids, seats, out, valid in results:
            out = out.to(logits.dtype)
            logits[ids, seats] = out if valid is None else torch.where(valid[:, None], out, logits[ids, seats])
        for slot, rival in self.rivals.items():
            if rival is self.wheel:
                continue
            if isinstance(rival, NeonRival):
                rival.force(logits)
            elif isinstance(rival, HeuristicRival):
                if bounds[slot] != bounds[slot+1]:
                    rival.force_logits(logits, self.assigned, self.seat, slot)
        # All policies observe the same pre-action state. Only now may wheel
        # taps spawn bullets and accepted snaps change the simulator headings.
        if self.wheel:
            self.wheel.force(logits)


class SeatInputs(NamedTuple):
    """Observer inputs when the maze cell vectors are supplied separately."""
    pub: torch.Tensor
    priv: torch.Tensor
    rel: torch.Tensor
    glob: torch.Tensor
    bullets: torch.Tensor
    bullet_mask: torch.Tensor
    cell: torch.Tensor


class Rollout:
    """Owned pre-action inputs. Store a maze plane grid once per bank ID."""

    def __init__(self, obs, steps, maze_count, *, immutable_planes=None):
        self.steps = steps
        self.n = len(obs.cell)
        d = obs.cell.device
        shape = (steps, self.n)
        self.inputs = {f.name: getattr(obs, f.name).new_empty((*shape, *getattr(obs, f.name).shape[1:]))
                       for f in fields(obs) if f.name != "maze"}
        self.immutable_planes = immutable_planes is not None
        self.indexed = self.immutable_planes or isinstance(obs, BankObservation)
        if self.immutable_planes:
            self.planes = immutable_planes
        elif self.indexed:
            self.planes = obs.bank_planes
        else:
            self.planes = obs.maze.new_empty((maze_count, *obs.maze.shape[1:]))
        def slots(dtype, seats=True):
            return torch.empty((*shape, 2) if seats else shape, device=d, dtype=dtype)
        self.action = slots(torch.long)
        self.logp, self.value, self.reward = (slots(torch.float32) for _ in range(3))
        self.learner, self.live, self.died = (slots(torch.bool) for _ in range(3))
        self.done = slots(torch.bool, False)
        self.result = slots(torch.long)
        self.entropy = slots(torch.float32)
        if os.environ.get("KF_DKO_END") == "1":
            self.both_dead = slots(torch.bool, False)
        if os.environ.get("KF_OPP_CRITIC") == "1":
            self.rival_slot = slots(torch.long, False)
            self.win_rate = slots(torch.float32, False)
            self.tail_slot = self.rival_slot.new_empty((self.n,))
            self.tail_rate = self.win_rate.new_empty((self.n,))

    def store(self, t, obs, *, bank_planes=None):
        for k, buf in self.inputs.items():
            buf[t].copy_(getattr(obs, k))
        if self.immutable_planes:
            return
        if isinstance(obs, BankObservation):
            # No-sync rollout storage used the original bank even for native
            # double observations (whose feature kernel narrows to float).
            self.planes = (bank_planes if bank_planes is not None and bank_planes.dtype == obs.bank_planes.dtype
                           else obs.bank_planes)
            self.indexed = True
            return
        if self.indexed:
            self.planes = self.planes.clone()
            self._bank_planes = None
            self.indexed = False
        if bank_planes is None:
            keys, rows, _ = unique_rows(obs.maze_id)
            self.planes[keys] = obs.maze[rows]
        elif getattr(self, "_bank_planes", None) is not bank_planes:
            self.planes.copy_(bank_planes)
            self._bank_planes = bank_planes

    def seat_inputs(self, idx):
        return SeatInputs(*(self.inputs[k].flatten(0, 1).index_select(0, idx) for k in SeatInputs._fields))

    def obs(self, idx):
        data = {k: v.flatten(0, 1)[idx] for k, v in self.inputs.items()}
        if self.indexed:
            return BankObservation(**data, maze=self.planes)
        return tobs.Obs(**data, maze=self.planes[data["maze_id"]])


def terminal(sim, caps, scored, args):
    capped = ~scored & sim.alive.all(1) & (sim.frame >= caps)
    done = scored | capped
    seat = torch.arange(2, device=sim.device)
    winner = sim.winner[:, None]
    result = torch.where(winner == seat, 0, 1)
    result = torch.where(winner == 2, 2, result)
    result = torch.where(capped[:, None], 3, result)
    result = torch.where(done[:, None], result, -1)
    early = FPS * args.win_seconds
    elapsed = torch.log((sim.frame / early).clamp_min(1.))
    span = torch.log((caps / early).clamp_min(1.)).clamp_min(1e-6)
    # When cap <= early the entire eligible window has the early win reward.
    progress = torch.where(caps > early, (elapsed / span).clamp_max(1.), 0.)
    win = args.win + (args.late_win - args.win) * progress
    reward = torch.where(result == 0, win[:, None], args.loss)
    reward = torch.where(result == 2, args.double_ko, reward)
    reward = torch.where(result == 3, args.undecided, reward)
    return done, result, torch.where(done[:, None], reward, 0.)


def joint_act(model, obs, cache, batch, mode=None, nosync=False, *, initial_forward=False):
    chunks = []
    for i in range(0, len(obs.cell), batch):
        part = take(obs, slice(i, i+batch))
        local = cache
        if nosync:
            # The learner's weights are fixed for the lifetime of the rollout cache.
            if not hasattr(cache, "parts"):
                cache.parts = {}
            if i not in cache.parts:
                cache.parts[i] = MazeCache(len(part.cell), device_lookup=True)
            local = cache.parts[i]
            if initial_forward:
                # The dense cache shares misses across chunks. Use its original
                # GEMM sizes for the first action and retain the maps for reuse.
                chunks.append(model.act(part, cache))
                if len(part.cell) == len(obs.cell):
                    local.keys, local.maps = cache.keys, cache.maps
                else:
                    local.keys = part.maze_id.unique(sorted=True)
                    local.maps = cache.maps[torch.searchsorted(cache.keys, local.keys)]
                continue
        if mode is None:
            chunks.append(model.act(part, local))
        else:
            chunks.append(mode(part, model.maze_cells(part, local)))
    if initial_forward:
        cache.keys = cache.maps = None
    return tuple(torch.cat(parts) for parts in zip(*chunks))


def amp_dtype(device):
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.get_device_capability(device)[0] < 8 or not torch.cuda.is_bf16_supported():
                return torch.float16
    return torch.bfloat16


def autocast(args, device):
    return torch.autocast(device.type, enabled=args.amp, dtype=amp_dtype(device))


@torch.no_grad()
def play_frame(world, obs, policy, league, cache, args, buf=None, t=0, *, trace=None):
    """Use the same policy and settlement rules for initialization and training."""
    learner = league.learner()
    if league.neon:
        league.neon.request()
    if league.wheel:
        league.wheel.request()
    if buf is not None:
        with PHASES("store"):
            buf.store(t, obs, bank_planes=world[0][0].bank.planes if league.nosync else None)
            buf.learner[t] = learner
            if hasattr(buf, "trap_start"):
                buf.trap_start[t].copy_(league.trap_start)
                buf.trap_slot[t].copy_(league.assigned)
                if hasattr(buf, "trap_role"):
                    buf.trap_role[t].copy_(league.curriculum.role)
    prep = league.prepare()
    with autocast(args, obs.cell.device):
        with PHASES("act"):
            logits, value = joint_act(policy, obs, cache, args.forward_batch,
                                      league.learner_forward, league.nosync, initial_forward=league.initial_forward)
            logits = logits.float()
        with PHASES("rivals"):
            league.play(obs, logits, prep)
    league.initial_forward = False
    logprobs = logits.log_softmax(-1)
    probs = logprobs.exp()
    action = torch.multinomial(probs.flatten(0, 1), 1).view(-1, 2)
    if trace is not None:
        trace(logits, action)
    if buf is not None:
        if hasattr(buf, "rival_slot"):
            slot, rate = league.critic_context()
            buf.rival_slot[t], buf.win_rate[t] = slot, rate
            if hasattr(policy, "opponent_critic"):
                value = policy.opponent_critic(value, slot, rate)
        buf.value[t] = value
        buf.action[t] = action
        buf.logp[t] = logprobs.gather(-1, action[..., None]).squeeze(-1)
        buf.entropy[t] = -(probs * logprobs).sum(-1)

    neon = league.neon
    bad = action.new_empty(0)
    if neon and neon.pool:
        ids = neon.sim.env_ids[:neon.n]
        neon.tape[neon.sim.frame[ids], ids] = action[ids].byte()
        bad = ids.new_tensor(sorted(neon.pool.desynced_env_ids))
        neon.desyncs += len(bad)
    live = torch.empty_like(learner)
    ended = torch.empty_like(league.caps, dtype=torch.bool)
    start = 0
    for shard_index, (sim, feat) in enumerate(world):
        shard = slice(start, start+sim.n)
        alive = sim.alive.clone()
        with PHASES("step"):
            if league.frame_graphs:
                scored = league.frame_graphs[shard_index][0](action[shard])
            else:
                scored = sim.step(action[shard])
        if shard_index == 0 and neon:
            neon.mirror(action[shard], scored)
        if not league.frame_graphs:
            with PHASES("after_step"):
                feat.after_step(sim, action[shard])
        live[shard] = alive & ~sim.frozen[:, None]
        done, result, reward = terminal(sim, league.caps[shard], scored, args)
        if shard_index == 0 and len(bad):
            done[bad] = True
            result[bad], reward[bad] = -1, 0
            learner[bad] = False
            if buf is not None:
                # Discard this rollout's unfinished episode prefix on observer divergence.
                affected = bad
                buf.learner[t, affected] = False
                for j in reversed(range(t)):
                    affected = affected[~buf.done[j, affected]]
                    buf.learner[j, affected] = False
        ended[shard] = done
        if buf is not None:
            buf.died[t, shard] = alive & ~sim.alive
            if hasattr(buf, "both_dead"):
                buf.both_dead[t, shard] = ~sim.alive.any(1)
            buf.result[t, shard], buf.reward[t, shard] = result, reward
        reset = done
        if hasattr(league, "trap_start"):
            reset = league.reset_traps(sim, feat, done, start)
        if league.nosync:
            from tkern import frame_reset_features, frame_reset_mask
            with PHASES("reset"):
                frame_reset_mask(sim, reset, league.bank_scales)
                frame_reset_features(sim, feat, reset)
        else:
            ids = reset.nonzero().flatten()
            for rival in league.heuristics:
                rival.after_step(shard_index, action[shard], ids)
            if len(ids):
                with PHASES("reset"):
                    sim.reset(ids)
                    feat.reset(ids)
        start += sim.n
    ids = ended if league.nosync else ended.nonzero().flatten()
    if buf is not None:
        buf.live[t], buf.done[t] = live, ended
        league.record(ids if league.nosync else ids[buf.result[t, ids, 0] >= 0], buf.result[t])
    if league.nosync:
        # Use an already checkpointed generator. Padded reset draws must not
        # perturb the categorical actions on frames without any episode ends.
        league.assign(ended, mask=ended, generator=world[0][0].gen)
    else:
        league.assign(ids)
    if league.wheel:
        league.wheel.request()
    if neon:
        neon.request()  # CPU decisions overlap feature construction for the next observation.
    return learner & live


@torch.no_grad()
def burn_in(world, obs, policy, league, args, *, keep_stats):
    """Random first-episode caps stagger the starts of full-length episodes.
    Initial statistics are collected separately with a fixed behavior policy.
    """
    policy.eval()
    # Bounded: unbounded, 900 frames over a 50,000-maze bank grow it to ~1.5 GB (twice that while it reallocates),
    # which put 16,384 environments at the edge of a 24 GB GPU. It always keeps the current frame's mazes.
    cache = MazeCache(capacity=args.envs)
    length = (args.cap_range or (args.cap, args.cap))[1]
    league.caps.copy_(1 + (torch.rand_like(league.caps, dtype=torch.float32) * league.caps).long())
    for _ in range(length):
        play_frame(world, obs, policy, league, cache, args)
        obs = observe(world, league)

    rows = 0
    sampling_frames = 0
    if not keep_stats and policy.norms:
        moments = copy.deepcopy(policy.norms)
        required = set(moments.keys())
        # The empty stand-in and a one-frame cap can produce no observed bullets.
        if isinstance(world[0][1], EmptyFeatures) or length == 1:
            required.discard("bullets")
        while True:
            active = play_frame(world, obs, policy, league, cache, args)
            policy.update_stats(obs, active, moments=moments)
            rows += int(active.sum())
            sampling_frames += 1
            obs = observe(world, league)
            if rows >= args.stats_rows and min(float(moments[k].count) for k in required) >= args.stats_rows:
                break
        if world_size() > 1:
            merge_moments(policy.norms, moments)
        else:
            policy.norms.load_state_dict(moments.state_dict())
    phases = torch.cat([sim.frame for sim, _ in world])
    frames = (length+sampling_frames)*args.envs
    if world_size() > 1:
        largest = int(reduced(phases.bincount(minlength=length+152)).max())
        frames, rows = reduced(torch.tensor([frames, rows], device=phases.device)).tolist()
    else:
        largest = int(phases.unique(return_counts=True)[1].max())
    return obs, dict(frames=frames, live_rows=rows,
                     max_phase_share=largest/(args.envs*world_size()), kept_stats=keep_stats,
                     moment_counts={k: int(m.count) for k, m in getattr(policy, "norms", {}).items()})


@torch.no_grad()
def collect_frames(world, obs, policy, league, buf, args):
    policy.eval()
    cache = MazeCache(capacity=args.envs)   # see burn_in
    curriculum = league.curriculum
    if curriculum:
        curriculum.begin_report()
    for t in range(buf.steps):
        if curriculum and curriculum.rings:
            curriculum.scan(world, obs.cell, league.trap_start)
        play_frame(world, obs, policy, league, cache, args, buf, t)
        with PHASES("observe"):
            obs = observe(world, league)
    if hasattr(buf, "rival_slot"):
        slot, rate = league.critic_context()
        buf.tail_slot.copy_(slot)
        buf.tail_rate.copy_(rate)
    return obs, cache


@torch.no_grad()
def collect(world, obs, policy, league, buf, args, ema=None):
    obs, cache = collect_frames(world, obs, policy, league, buf, args)
    return tail_bootstrap(policy, ema, buf, obs, args, cache, league.nosync), obs


@torch.no_grad()
def tail_bootstrap(policy, ema, buf, obs, args, cache, nosync=False):
    bootstrap = {k: [] for k in ("critic", "v", "outcome")}
    clean = os.environ.get("KF_OUTCOME_CLEAN") == "1"
    if clean and ema is None:
        raise ValueError("KF_OUTCOME_CLEAN requires EMA weights for the rollout bootstrap")
    with PHASES("bootstrap"), autocast(args, obs.cell.device):
        for start in range(0, buf.n, args.forward_batch):
            local = cache.parts[start] if nosync else cache
            rows = slice(start, start+args.forward_batch)
            part = take(obs, rows)
            if clean:
                # The rollout cache contains the online maze encoder's outputs.
                pred = ema(part)
                _, pred["critic"] = policy.act(part, cache=local)
            else:
                pred = policy(part, cache=local)
            if hasattr(policy, "opponent_critic"):
                pred["critic"] = policy.opponent_critic(pred["critic"], buf.tail_slot[rows], buf.tail_rate[rows])
            for k in bootstrap:
                x = pred[k].float()
                bootstrap[k].append(x.softmax(-1) if k == "outcome" else x)
    return {k: torch.cat(parts) for k, parts in bootstrap.items()}

def calibrate_first_rollout(world, policy, args, device):
    league = League(args, policy, device, seed_snapshot=False, world=world)
    obs = observe(world)
    buf = Rollout(obs, args.rollout, len(world[0][0].bank))
    try:
        collect_frames(world, obs, policy, league, buf, args)
    finally:
        if league.neon:
            league.neon.close()
        if league.wheel:
            league.wheel.close()
    # Visit every pre-action observation, including both public/private pair
    # passes. Keep peak storage independent of the length of the rollout.
    rows = buf.n * buf.steps
    batches = (buf.obs(slice(i, i+args.forward_batch)) for i in range(0, rows, args.forward_batch))
    quantized = prepare_qat(policy, calibration=batches)
    # The calibration actions came from the float policy. Begin fresh episodes
    # with fresh rivals before collecting likelihoods for the first PPO update.
    for sim, feat in world:
        sim.reset()
        feat.reset(sim.env_ids)
    print(f"Calibrated QAT on {rows} environment observations", flush=True)
    return quantized


def target_transitions(buf, args):
    if not hasattr(buf, "both_dead"):
        return buf.done, buf.result, buf.reward, buf.learner
    # A kill resets end_count to 125, even if the first kill already started
    # settlement. The sim scores at 50. Preserve its done/result for the league.
    last_death = buf.both_dead & buf.died.any(-1)
    valid_end = last_death & (~buf.done | (buf.result[..., 0] >= 0))
    tail = buf.both_dead & ~last_death
    result = torch.where(valid_end[..., None], 2, buf.result.masked_fill(tail[..., None], -1))
    reward = torch.where(valid_end[..., None], args.double_ko, buf.reward.masked_fill(tail[..., None], 0.))
    return buf.done | valid_end, result, reward, buf.learner & ~tail[..., None]


def targets(buf, bootstrap, args):
    done, result, reward, learner = target_transitions(buf, args)
    advantage = torch.empty_like(buf.value)
    outcome = torch.empty_like(buf.result)
    death = torch.empty_like(buf.died)
    # A critic-only caller can still inspect GAE and the observed terminal classes.
    critic = bootstrap if isinstance(bootstrap, torch.Tensor) else bootstrap["critic"]
    running = torch.zeros_like(critic)
    label = torch.full_like(buf.result[0], -1)
    # Distance to the next alive->dead transition in this episode.
    next_death = torch.full_like(label, 25)
    next_value = critic
    for t in reversed(range(buf.steps)):
        end = done[t, :, None]
        delta = reward[t] + args.gamma * (~end) * next_value - buf.value[t]
        running = delta + args.gamma * args.lam * (~end) * running
        advantage[t] = running
        next_value = buf.value[t]
        label = torch.where(end, result[t], label)
        outcome[t] = label
        next_death = torch.where(end, 25, next_death + 1).clamp_max(25)
        next_death = torch.where(buf.died[t], 1, next_death)
        death[t] = next_death <= 24
    returns = advantage + buf.value
    active = learner & buf.live
    if world_size() > 1:
        count, total = reduced(torch.stack((active.sum(), torch.where(active, advantage, 0.).sum())))
        mean = total/count.clamp_min(1)
        var = reduced(torch.where(active, (advantage-mean).square(), 0.).sum())/count.clamp_min(1)
    else:
        mean = masked_mean(advantage, active)
        var = masked_mean((advantage - mean).square(), active)
    advantage = (advantage - mean) * torch.rsqrt(var + 1e-8)
    horizon = torch.arange(buf.steps, device=critic.device) + 24 <= buf.steps
    data = dict(action=buf.action, logp=buf.logp, learner=learner, live=buf.live,
                advantage=advantage, returns=returns, outcome=outcome, death=death,
                horizon=horizon[:, None].expand_as(buf.done))
    if hasattr(buf, "rival_slot"):
        data.update(rival_slot=buf.rival_slot, win_rate=buf.win_rate)
    if hasattr(buf, "trap_start") and not getattr(args, "trap_outcome", False):
        data["trap_start"] = buf.trap_start
    if isinstance(bootstrap, dict):
        # Undiscounted n-step return (gamma=lambda=1): the nearest terminal in
        # this episode wins, otherwise continue from the final observation.
        known = outcome >= 0
        one_hot = F.one_hot(outcome.clamp_min(0), 4).float()
        data["outcome_target"] = torch.where(known[..., None], one_hot, bootstrap["outcome"])
        signed = (outcome == 0).float() - (outcome == 1).float()
        data["v_target"] = torch.where(known, signed, bootstrap["v"])
    return {k: v.flatten(0, 1) for k, v in data.items()}


def masked_mean(x, mask):
    return torch.where(mask, x, 0.).sum() / mask.sum().clamp_min(1)


def outcome_mask(learner, live):
    if os.environ.get("KF_OUTCOME_CLEAN") == "1":
        # The self-play settlement rows carry terminal labels back to live positions.
        return learner.all(1, keepdim=True).expand_as(learner)
    return learner


def loss_masks(sample):
    learner, live = sample["learner"], sample["live"]
    other = live.flip((1,))
    valid = (learner & sample["horizon"][:, None])[..., None] & torch.stack((live, other), -1)
    return learner & live, learner, learner & other, valid, outcome_mask(learner, live)


def denominator_masks(sample):
    masks = loss_masks(sample)
    # The ordinary public losses share the critic's learner count.
    ordinary = masks if os.environ.get("KF_OUTCOME_CLEAN") == "1" else masks[:4]
    if "trap_start" in sample:
        return (*ordinary, masks[4] & ~sample["trap_start"][:, None])
    return ordinary


def gather_masks(data, indices):
    keys = ("learner", "live", "horizon", "trap_start") if "trap_start" in data else ("learner", "live", "horizon")
    return {k: data[k][indices] for k in keys}


def loss_denominators(sample):
    counts = torch.stack([mask.sum() for mask in denominator_masks(sample)])
    return reduced(counts).clamp_min(1)/world_size()


def epoch_denominators(sample, batch_size):
    """Sum integer masks by minibatch, including a partial final batch."""
    def counts(mask):
        rows = mask.flatten(1)
        tail = -len(rows) % batch_size
        if tail:
            rows = F.pad(rows, (0, 0, 0, tail))
        return rows.reshape(-1, batch_size * rows.size(1)).sum(1)

    packed = torch.stack([counts(mask) for mask in denominator_masks(sample)], 1)
    return reduced(packed).clamp_min(1)/world_size()


def losses(pred, sample, args, entropy_coef, denominators=None, heads_only=False, diagnostic_sums=False):
    def average(x, mask, which):
        if denominators is None:
            return masked_mean(x, mask)
        return torch.where(mask, x, 0.).sum()/denominators[which]
    learner, live = sample["learner"], sample["live"]
    active = learner & live
    logits = torch.where(active[..., None], pred["logits"].float(), 0.)
    logp = logits.log_softmax(-1)
    action = sample["action"]
    diff = logp.gather(-1, action[..., None]).squeeze(-1) - sample["logp"]
    diff = torch.where(active, diff, 0.)
    ratio = diff.exp()
    kl = torch.expm1(diff) - diff
    clipped = ((ratio - 1).abs() > args.clip).float()
    if diagnostic_sums:
        approx_kl = torch.where(active, kl, 0.).sum()
        clip_frac = torch.where(active, clipped, 0.).sum()
    else:
        approx_kl = masked_mean(kl, active)
        clip_frac = masked_mean(clipped, active)
    adv = sample["advantage"]
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1-args.clip, 1+args.clip) * adv)
    policy_loss = -average(surrogate, active, 0)
    entropy = average(-(logp.exp() * logp).sum(-1), active, 0)
    value_loss = average((pred["critic"].float() - sample["returns"]).square(), learner, 1)

    log_outcome = pred["outcome"].float().log_softmax(-1)
    public_rows = outcome_mask(learner, live)
    denom = 4 if os.environ.get("KF_OUTCOME_CLEAN") == "1" else 1
    calibration = public_rows
    calibration_denom = denom
    if "trap_start" in sample:
        calibration = calibration & ~sample["trap_start"][:, None]
        calibration_denom = -1
    outcome_loss = average(-(sample["outcome_target"] * log_outcome).sum(-1), calibration, calibration_denom)
    search_loss = average((pred["v"].float() - sample["v_target"]).square(), public_rows, denom)
    # Other seat's actual held move and fire button, including frozen rival actions.
    other_action = action.flip((1,))
    other_live = live.flip((1,))
    move = F.cross_entropy(pred["move"].float().transpose(1, 2), other_action // 2, reduction="none")
    fire = F.binary_cross_entropy_with_logits(pred["fire"].float(), (other_action % 2).float(),
                                               reduction="none")
    move_loss = average(move, learner & other_live, 2)
    fire_loss = average(fire, learner & other_live, 2)
    death = sample["death"]
    labels = torch.stack((death, death.flip((1,))), -1).float()
    valid = (learner & sample["horizon"][:, None])[..., None] & torch.stack((live, other_live), -1)
    bce = F.binary_cross_entropy_with_logits(pred["death"].float(), labels, reduction="none")
    death_loss = average(bce, valid, 3)
    total = (args.value_coef * value_loss + args.outcome_coef * outcome_loss + args.search_coef * search_loss
             + args.action_coef * (move_loss + fire_loss) + args.death_coef * death_loss)
    if not heads_only:
        total = total + policy_loss - entropy_coef * entropy
    return total, dict(policy=policy_loss, critic=value_loss, entropy=entropy, outcome=outcome_loss,
                       search=search_loss, move=move_loss, fire=fire_loss, death=death_loss,
                       approx_kl=approx_kl, clip_frac=clip_frac)


def variance_moments(returns, residual, live):
    return torch.stack((live.sum(), torch.where(live, returns, 0.).sum(),
                        torch.where(live, residual, 0.).sum()))


def explained_variance(values, returns, live, *, moments=None):
    # Rollout critic predictions, before any optimizer step on their targets.
    residual = returns - values
    if world_size() > 1:
        n, sy, se = reduced(variance_moments(returns, residual, live)) if moments is None else moments
        v, err = reduced(torch.stack([torch.where(live, (x-s/n.clamp_min(1)).square(), 0.).sum()
                                      for x, s in ((returns, sy), (residual, se))]))
        return float(1-err/v) if float(v) else None
    variance = masked_mean((returns - masked_mean(returns, live)).square(), live)
    if float(variance) == 0.:
        return None
    error = masked_mean((residual - masked_mean(residual, live)).square(), live)
    return float(1. - error / variance)


def rollout_diagnostics(buf, data, args, alive_stats):
    # A terminal inside the window gives an exact discounted reward-to-go
    # for its observed prefix, even when that round began before the rollout.
    done, _, rewards, _ = target_transitions(buf, args)
    mc = torch.empty_like(rewards)
    future = torch.zeros_like(rewards[0])
    for t in reversed(range(buf.steps)):
        future = rewards[t] + args.gamma * torch.where(done[t, :, None], 0., future)
        mc[t] = future
    mc = mc.flatten(0, 1)
    values = buf.value.flatten(0, 1)
    known = data["learner"] & (data["outcome"] >= 0)
    both_alive = data["live"].all(1, keepdim=True)
    active, critic, action, death, public = loss_masks(data)
    masks = dict(policy_entropy=active, critic=critic, move_fire=action, death=death,
                 outcome_v=public, outcome_both_alive=public & both_alive, mc=known)
    if "trap_start" in data:
        masks["search_v"] = masks.pop("outcome_v")
        masks["outcome"] = public & ~data["trap_start"][:, None]
        masks["outcome_both_alive"] = masks["outcome"] & both_alive
    masks.update(selfplay=buf.learner.all(-1), both_alive=both_alive)
    if hasattr(buf, "both_dead"):
        masks["dko_keep"] = ~buf.both_dead | buf.died.any(-1)
    kept = reduced(torch.stack([m.sum() for m in masks.values()])).tolist()
    shares = {k: n / (m.numel() * world_size()) for (k, m), n in zip(masks.items(), kept, strict=True)}
    ce, count = reduced(alive_stats).tolist()
    return dict(mask_shares=shares, outcome_loss_both_alive=ce/count if count else None,
                critic_mc_explained_variance=explained_variance(values, mc, known),
                critic_mc_explained_variance_both_alive=explained_variance(values, mc, known & both_alive))


def maze_batches(buf, permutation, batch_size):
    """Deduplicate (minibatch, maze ID) once per epoch, preserving row order.
    Each minibatch still evaluates its mazes with its current Adam weights.
    """
    count = len(buf.planes)
    batch = torch.arange(len(permutation), device=permutation.device) // batch_size
    ids = buf.inputs["maze_id"].flatten().index_select(0, permutation)
    keys, inverse = torch.unique(batch * count + ids, sorted=True, return_inverse=True)
    edges = torch.arange(math.ceil(len(batch)/batch_size)+1, device=batch.device)
    starts = torch.searchsorted(keys, edges * count)
    local = inverse - starts.index_select(0, batch)
    lengths = starts.diff().tolist()
    return zip(keys.remainder(count).split(lengths), local.split(batch_size), strict=True)


class OpponentCritic(nn.Module):
    """Extra columns of a linear critic on [private trunk, one-hot slot, win rate]."""

    def __init__(self, slots, device):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(slots, device=device))
        self.rate_weight = nn.Parameter(torch.zeros((), device=device))

    def forward(self, base, slot, rate):
        residual = self.offset[slot] + self.rate_weight * (rate - .5)
        return base.float() + residual[:, None]


def make_optimizer(policy, lr, saved=None, *, fused=True):
    use_fused = fused and next(policy.parameters()).is_cuda
    base = [p for k, p in policy.named_parameters() if not k.startswith("opponent_critic.")]
    optimizer = torch.optim.Adam(base, lr=lr, eps=1e-5, fused=True if use_fused else None)
    branch = getattr(policy, "opponent_critic", None)
    if branch is not None:
        optimizer.add_param_group(dict(params=branch.parameters()))
    if saved is not None:
        # load_state_dict also loads dispatch flags. Select the current backend
        # before loading so PyTorch places legacy CPU step counters correctly.
        groups = [dict(group, fused=True if use_fused else None, foreach=None)
                  for group in saved["param_groups"][:len(optimizer.param_groups)]]
        if len(groups) < len(optimizer.param_groups):
            groups.append(optimizer.state_dict()["param_groups"][1])
        ids = {i for group in groups for i in group["params"]}
        optimizer.load_state_dict(dict(state={i: v for i, v in saved["state"].items() if i in ids},
                                       param_groups=groups))
    return optimizer


def update_functions(policy, compile_update, *, overlap=False):
    if compile_update:
        if overlap:
            # Eager orchestration leaves a separate AOTAutograd node per residual
            # block. Only the learner uses these callables; all weights are shared.
            def stack(layers):
                blocks = [torch.compile(layer, dynamic=False, fullgraph=True)
                          for layer in (layers[:2], *list(layers)[2:])]

                def run(x):
                    for block in blocks:
                        x = block(x)
                    return x
                return run

            seat, pair = stack(policy.seat), stack(policy.pair)

            def forward(obs, maze_cells):
                h, z, shared = policy.features(obs, maze_cells=maze_cells, seat_stack=seat, pair_stack=pair)
                return policy.heads(h, policy.public_trunk(z, shared, pair_stack=pair))

            return forward, torch.compile(losses, dynamic=False, fullgraph=True)
        return (torch.compile(policy.forward, dynamic=False, fullgraph=True),
                torch.compile(losses, dynamic=False, fullgraph=True))
    return policy.forward, losses


def minibatch_prediction(policy, buf, obs, maze_group, args, warmup, forward, phase, measure_alive=False):
    with autocast(args, obs.cell.device):
        with phase("maze"), torch.set_grad_enabled(not warmup):
            if maze_group is not None:
                keys, inverse = maze_group
                cells = policy.maze_encoder.training_cells(buf.planes, keys, inverse, obs.cell)
            elif isinstance(policy, QNetwork):
                planes, _, first, inv = maze_rows(obs)
                maps = encode_maps(policy._maze, planes, first)
                cells = maps[inv[:, None], obs.cell]
            else:
                cells = policy.maze_cells(obs)
        with phase("trunk"):
            if warmup == "heads":
                with torch.no_grad():
                    h, z, shared = policy.features(obs, maze_cells=cells)
                    public = policy.public_trunk(z, shared)
                return policy.heads(h, public)
            if warmup:
                with torch.no_grad():
                    h, z, shared = policy.features(obs, maze_cells=cells)
                    if measure_alive and isinstance(policy, Network):
                        if policy.config.outcome_head == "public":
                            public = policy.public_trunk(z, shared)
                            outcome = symmetric_outcome(policy.outcome(public))
                        else:
                            outcome = policy.outcome(h)
                    elif measure_alive:
                        outcome = policy(obs, maze_cells=cells)["outcome"]
                if measure_alive:
                    return dict(critic=policy.critic(h).squeeze(-1).float(), outcome=outcome)
                return policy.critic(h).squeeze(-1).float()
            return forward(obs, maze_cells=cells)


def minibatch_loss(pred, sample, counts, weight, args, entropy_coef, warmup, objective, *, chunked=None):
    if chunked is None:
        chunked = counts is not None
    if counts is None and world_size() > 1:
        counts = loss_denominators(sample)
    if warmup and warmup != "heads":
        error = (pred - sample["returns"]).square()
        if counts is None:
            value_loss = masked_mean(error, sample["learner"])
        else:
            value_loss = torch.where(sample["learner"], error, 0.).sum() / counts[1]
        loss, metrics = args.value_coef * value_loss, dict(critic=value_loss)
        kl = clipped = weight.new_zeros((), dtype=torch.float32)
    else:
        options = {"diagnostic_sums": True} if chunked else {}
        if warmup == "heads":
            loss, metrics = losses(pred, sample, args, entropy_coef, counts, heads_only=True, **options)
        else:
            loss, metrics = objective(pred, sample, args, entropy_coef, counts, **options)
        kl = metrics.pop("approx_kl").detach()
        clipped = metrics.pop("clip_frac").detach()
    if not chunked:
        kl, clipped = kl * weight, clipped * weight
    return loss, metrics, torch.stack((kl, clipped, weight))


def check_indices(name, index, size):
    """Synchronize debug checks before dispatching an indexed kernel."""
    assert index.dtype == torch.long, f"{name}: expected long indices, got {index.dtype}"
    assert ((index >= 0) & (index < size)).all().item(), (
        f"{name}: observed [{index.min().item()}, {index.max().item()}], expected [0, {size})"
    )


def backward_minibatch(policy, optimizer, scaler, buf, data, idx, maze_group, args,
                       entropy_coef, warmup, functions, phase, reducer, totals, chunks, *,
                       counts=None, ordered=None, chunk_bank=False, alive_stats=None):
    """Accumulate local gradients and loss sums; decide the global KL guard before communicating gradients."""
    forward, objective = functions
    parts = idx.tensor_split(min(chunks, len(idx))) if chunks > 1 else (idx,)
    accumulating = len(parts) > 1
    chunk_bank = chunk_bank or (accumulating and maze_group is not None)
    check = chunks > 1 and os.environ.get("KF_CHECK_INDEX") == "1"
    if check:
        check_indices("rollout row", idx, buf.steps * buf.n)
        for name, value in data.items():
            assert len(value) == buf.steps * buf.n, f"{name}: wrong rollout length"
        if ordered is not None:
            assert all(len(v) == len(idx) for v in ordered.values()), "wrong ordered minibatch length"
    if accumulating:
        if counts is None:
            with phase("gather"):
                masks = gather_masks(data, idx) if ordered is None else ordered
                counts = loss_denominators(masks)
        if check:
            size = 5 if os.environ.get("KF_OUTCOME_CLEAN") == "1" else 4
            size += int("trap_start" in data)
            assert counts.shape == (size,) and counts.is_floating_point(), "invalid minibatch denominators"
            assert (counts.isfinite() & (counts > 0)).all().item(), "invalid minibatch mask counts"
        optimizer.zero_grad(set_to_none=True)
    start = 0
    for i, part in enumerate(parts):
        with phase("gather"):
            if accumulating:
                # Give indexed kernels a compact row vector even for a tail
                # chunk whose view starts partway through the permutation.
                part = part.clone()
            group = maze_group
            if chunk_bank or check:
                # Use the very same rollout rows as seat_inputs. This also works
                # for uneven chunks of an already shuffled minibatch.
                ids = buf.inputs["maze_id"].flatten().index_select(0, part)
                if check:
                    check_indices("maze bank ID", ids, len(buf.planes))
                if chunk_bank:
                    group = ids.unique(sorted=True, return_inverse=True)
            obs = buf.seat_inputs(part) if group is not None else buf.obs(part)
            sample = ({k: v[part] for k, v in data.items()} if ordered is None else
                      {k: v[start:start+len(part)] for k, v in ordered.items()})
            start += len(part)
            weight = (sample["learner"] & sample["live"]).sum()
            if check:
                assert obs.cell.shape == (len(part), 2)
                assert buf.planes.shape[-2:] == (tobs.MAX_H, tobs.MAX_W)
                check_indices("seat cell", obs.cell, tobs.CELLS)
                if group is not None:
                    keys, inverse = group
                    check_indices("plane key", keys, len(buf.planes))
                    check_indices("cell map", inverse, len(keys))
                    assert inverse.shape == ids.shape and torch.equal(keys[inverse], ids), "wrong maze row"
        pred = minibatch_prediction(policy, buf, obs, group, args, warmup, forward, phase,
                                    measure_alive=alive_stats is not None)
        if alive_stats is not None:
            with torch.no_grad():
                alive = outcome_mask(sample["learner"], sample["live"]) & sample["live"].all(1, keepdim=True)
                if "trap_start" in sample:
                    alive = alive & ~sample["trap_start"][:, None]
                ce = -(sample["outcome_target"] * pred["outcome"].float().log_softmax(-1)).sum(-1)
                alive_stats += torch.stack((torch.where(alive, ce, 0.).sum(), alive.sum()))
            if warmup and warmup != "heads":
                pred = pred["critic"]
        if hasattr(policy, "opponent_critic"):
            base = pred["critic"] if isinstance(pred, dict) else pred
            value = policy.opponent_critic(base, sample["rival_slot"], sample["win_rate"])
            if isinstance(pred, dict):
                pred["critic"] = value
            else:
                pred = value
        with phase("losses"):
            if check and (not warmup or warmup == "heads"):
                action = sample["action"]
                assert action.shape == pred["logits"].shape[:-1]
                check_indices("policy action", action, pred["logits"].size(-1))
                check_indices("opponent move", action // 2, pred["move"].size(-1))
            loss, metrics, current = minibatch_loss(pred, sample, counts, weight, args,
                                                   entropy_coef, warmup, objective, chunked=accumulating)
            if i == 0:
                sums = {k: v.detach() for k, v in metrics.items()} if accumulating else metrics
                diagnostics = current
            else:
                for k, v in metrics.items():
                    sums[k] = sums[k] + v.detach()
                diagnostics += current
            last = i + 1 == len(parts)
            if last:
                current = reduced(diagnostics)
                if args.target_kl and not warmup:
                    candidate = totals + current
                    mean_kl = float(candidate[0] / candidate[2].clamp_min(1))
                    if mean_kl > args.target_kl:
                        if accumulating:
                            optimizer.zero_grad(set_to_none=True)
                        return sums, current, mean_kl
        if not last:
            with phase("backward"):
                scaler.scale(loss).backward()
            del obs, pred, loss, metrics
    if reducer is not None and not warmup:
        reducer.backward(scaler.scale(loss), optimizer, phase, accumulate=accumulating)
    else:
        with phase("backward"):
            if not accumulating:
                optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            mean_gradients(policy, getattr(torch, getattr(args, "allreduce_dtype", "float32")))
    return sums, current, None


def optimise(policy, ema, optimizer, scaler, buf, data, args, coef, warmup, *,
             functions=None, phase=nullcontext, reference=False, reducer=None, async_moments=None):
    policy.train()
    device = buf.action.device
    rows = buf.steps * buf.n
    stats = {}
    batches = skipped = 0
    totals = torch.zeros(3, device=device)  # sum KL, sum clipped, live seat count
    alive_stats = torch.zeros(2, device=device, dtype=torch.float64)
    guard = False
    guard_kl = None
    functions = functions or (policy.forward, losses)
    chunks = int(os.environ.get("KF_GRAD_CHUNKS", 1))
    if chunks < 1:
        raise ValueError("KF_GRAD_CHUNKS must be a positive integer")
    # A tensor coefficient can change between updates without recompiling the loss.
    entropy_coef = torch.as_tensor(coef, device=device, dtype=torch.float32)
    fast = not reference and device.type == "cuda" and args.amp and amp_dtype(device) == torch.bfloat16
    bank_path = (fast and getattr(args, "fast_maze", True) and isinstance(policy, Network)
                 and policy.maze_encoder is not None)
    parameters = list(policy.parameters())
    trim = os.environ.get("KF_TRIM_LAUNCHES") == "1"
    batch_denoms = not ASYNC_RANKS and os.environ.get("KF_BATCH_DENOMS") == "1" and (world_size() > 1 or chunks > 1)
    for _ in range(args.epochs):
        with phase("gather"):
            permutation = torch.randperm(rows, device=device)
            chunk_bank = bank_path and chunks > 1
            groups = maze_batches(buf, permutation, args.minibatch) if bank_path and not chunk_bank else None
            ordered = ({k: v[permutation] for k, v in data.items() if k != "outcome"} if trim else None)
            counts = None
            if batch_denoms:
                masks = ordered if trim else gather_masks(data, permutation)
                counts = epoch_denominators(masks, min(rows, args.minibatch))
        for i, idx in enumerate(permutation.split(args.minibatch)):
            start = i * args.minibatch
            batch = {k: v[start:start+len(idx)] for k, v in ordered.items()} if trim else None
            denom = counts[i] if counts is not None and (world_size() > 1 or len(idx) > 1) else None
            metrics, current, guard_kl = backward_minibatch(
                policy, optimizer, scaler, buf, data, idx, next(groups) if groups is not None else None,
                args, entropy_coef, warmup, functions, phase, reducer, totals, chunks,
                counts=denom, ordered=batch, chunk_bank=chunk_bank, alive_stats=alive_stats)
            if guard_kl is not None:
                guard = True
                candidate = totals + current
                break
            with phase("clip"):
                scaler.unscale_(optimizer)
                norm = nn.utils.clip_grad_norm_(parameters, args.grad_clip,
                                                error_if_nonfinite=not (fast or scaler.is_enabled()))
                if fast:
                    torch._assert_async(norm.isfinite(), "Non-finite PPO gradient norm")
            with phase("optimizer"):
                before = scaler.get_scale() if scaler.is_enabled() else None
                scaler.step(optimizer)
                scaler.update()
                if before is not None and scaler.get_scale() < before:
                    skipped += 1
                    continue
            totals += current
            metrics["grad_norm"] = norm
            for k, v in metrics.items():
                stats[k] = stats.get(k, 0) + v.detach()
            batches += 1
        if guard:
            break
    with phase("statistics"):
        if batches and not isinstance(policy, QNetwork) and policy.norms:
            idx = torch.randperm(rows, device=device)[:min(rows, args.stats_rows)]
            additions = fresh_moments(policy.norms) if world_size() > 1 else async_moments
            for block in idx.split(args.forward_batch):
                obs = buf.seat_inputs(block) if bank_path else buf.obs(block)
                policy.update_stats(obs, data["learner"][block] & data["live"][block], moments=additions)
            if additions is not None and async_moments is None:
                merge_moments(policy.norms, additions)
    with phase("ema"):
        if batches and not ASYNC_RANKS:
            if reference:
                update_ema(ema, policy, args.ema, foreach=False)
            else:
                update_ema(ema, policy, args.ema)
    active = data["learner"] & data["live"]
    moments = None
    if (batches and batch_denoms and world_size() > 1 and dist.get_backend() == "nccl"
            and hasattr(dist, "_coalescing_manager")):
        # Group the two independent SUMs without promoting or concatenating
        # their FP32 inputs. The centered second pass depends on these means.
        sums = torch.stack(list(stats.values()))
        returns = data["returns"]
        moments = variance_moments(returns, returns-buf.value.flatten(0, 1), active)
        with dist._coalescing_manager(group=_role_group):
            dist.all_reduce(sums, group=_role_group)
            dist.all_reduce(moments, group=_role_group)
        values = (sums/(batches*world_size())).tolist()
    else:
        values = (reduced(torch.stack(list(stats.values())))/(batches*world_size())).tolist() if batches else []
    metrics = dict(zip(stats, values, strict=True))
    count = int(totals[2])
    measured = candidate if guard else totals
    kl_sum, clip_sum, measured_count = measured.tolist()
    diagnostics = dict(approx_kl=kl_sum/measured_count if measured_count else None,
                       clip_frac=clip_sum/measured_count if measured_count else None,
                       grad_norm=metrics.pop("grad_norm", None), optimizer_steps=batches,
                       skipped_steps=skipped, kl_stopped=guard, guard_kl=guard_kl,
                       update_live_samples=count, ema_updated=bool(batches),
                       bf16=args.amp and amp_dtype(device) == torch.bfloat16,
                       scaler_enabled=scaler.is_enabled(), scaler_scale=scaler.get_scale(),
                       explained_variance=explained_variance(buf.value.flatten(0, 1), data["returns"], active,
                                                             moments=moments))
    diagnostics.update(rollout_diagnostics(buf, data, args, alive_stats))
    return metrics, diagnostics

def arguments(resources=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out")
    p.add_argument("--actor-learner", choices=["2:2"], default=argparse.SUPPRESS,
                   help="Four ranks: two actors and two PPO learners. Sizes use four-rank units.")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--resume", action="store_true")
    p.add_argument("--helper", action="store_true", default=argparse.SUPPRESS,
                   help="Attach one standalone GPU to an asynchronous master")
    source.add_argument("--qat-from", metavar="CHECKPOINT")
    source.add_argument("--init-from", metavar="CHECKPOINT",
                        help="Recovery: a fresh world, league and optimiser from a float policy-*.pt or last.pt; "
                             "the weights, the EMA and the decision count (learning-rate schedule) carry over")
    p.add_argument("--export-int", metavar="PATH", help="Export the selected EMA and exit")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--mazes")
    p.add_argument("--trap-bank", default=argparse.SUPPRESS)
    p.add_argument("--trap-share", type=float, default=argparse.SUPPRESS)
    p.add_argument("--trap-source", choices=("file", "online", "mixed"), default=argparse.SUPPRESS)
    for flag in ("scan-every", "scan-lanes", "bank-size", "per-round", "online-min", "online-ramp"):
        p.add_argument("--trap-" + flag, type=int, default=argparse.SUPPRESS)
    p.add_argument("--trap-scan-starts", action="store_true", default=argparse.SUPPRESS)
    p.add_argument("--trap-online-share", type=float, default=argparse.SUPPRESS)
    p.add_argument("--trap-preload", action="store_true", default=argparse.SUPPRESS,
                   help="Seed each rank's online bank with the --trap-bank states by kind on a fresh start")
    p.add_argument("--trap-outcome", action="store_true", default=argparse.SUPPRESS,
                   help="Include trap starts in the outcome-head calibration loss")
    p.add_argument("--device", default="cuda")
    p.add_argument("--net", default="root",
                   choices=[k for k, c in PRESETS.items() if c.role != "leaf"],
                   help="PPO network preset. Search leaves consume a trained root's maze cache.")
    p.add_argument("--rival", action="append", default=[])
    p.add_argument("--init-warmup", type=int, default=10,
                   help="After --init-from: updates that fit every head but the policy with both trunks frozen")
    p.add_argument("--warmup-ramp", type=int, default=None,
                   help="Updates over which the learning rate rises linearly after the warm-up "
                        "(default 10 after --init-from, else 0)")
    p.add_argument("--outcome-head", choices=("private", "public"),
                   help="Where the outcome head reads (tnet.NetConfig.outcome_head); --init-from can switch it")
    p.add_argument("--allreduce-dtype", choices=("float32", "bfloat16"), default="float32",
                   help="Gradient all-reduce precision across ranks (bfloat16 halves the bytes)")
    p.add_argument("--rival-stream", action=argparse.BooleanOptionalAction, default=False,
                   help="Run the league rivals' forward passes on a second CUDA stream, beside the learner's")
    p.add_argument("--rival-cache", type=int, default=1024, help="Maze-cache entries per rival")
    p.add_argument("--keep-policies", type=int, default=0,
                   help="Single process: keep only the newest N policy-*.pt files (0 keeps all)")
    p.add_argument("--milestone-every", type=float, default=0.,
                   help="Also keep milestone-<M>m.pt each time the decision count crosses a multiple of this")
    p.add_argument("--hf-repo", help="Hugging Face dataset repo for milestones, the newest policy and log.jsonl")
    p.add_argument("--hf-prefix", default="", help="Folder in --hf-repo, e.g. models/2026-11-25/R2.9")
    p.add_argument("--upload-every", type=int, default=3600, help="Seconds between uploads")
    p.add_argument("--neon-workers", type=int, default=0, help="Total Node workers across this machine")
    p.add_argument("--neon-envs-per-worker", type=int, default=4)
    p.add_argument("--wheel-workers", type=int, default=0, help="Total wheel Node workers across ranks")
    p.add_argument("--wheel-envs-per-worker", type=int, default=4)
    p.add_argument("--wheel-dir", help="Unpacked wheel v0.8 page directory")
    p.add_argument("--neon-dir", help="Unpacked Neon arena directory")
    p.add_argument("--heuristic-rival", type=lambda s: s.lower().split(","), default=[],
                   help="Comma-separated permanent PFSP slots: fable,astra,gemini")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--fast-maze", action=argparse.BooleanOptionalAction, default=True,
                   help="Use cuDNN for bf16 updates; --no-fast-maze restores checkpointed Linear")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False,
                   help="Compile the fixed-shape training trunk and loss (eager by default)")
    p.add_argument("--cap-range", type=int, nargs=2, metavar=("MIN", "MAX"))
    for name, default in dict(envs=16384, rollout=32, cap=900, pool=16, snapshot_every=32,
                              epochs=2, minibatch=16384, forward_batch=8192, sim_batch=8192,
                              critic_warmup=None, stats_rows=65536, save_every=None,
                              maze_limit=0, seed=1).items():
        p.add_argument("--"+name.replace("_", "-"), type=int, default=default)
    for name, default in dict(steps=2e9, lr=3e-4, lr_steps=0., lr_floor=0.05, gamma=.999,
                              lam=.95, clip=.2, grad_clip=.5, entropy=.01, entropy_floor=.45,
                              entropy_min=.1, target_kl=0., pfsp_decay=.95,
                              league=.3, pfsp_floor=.1, win=1., late_win=.5, win_seconds=10.,
                              loss=-1., double_ko=-.1, undecided=-.5, ema=.95, value_coef=.5,
                              outcome_coef=.2, search_coef=.1, action_coef=.1,
                              death_coef=.1).items():
        p.add_argument("--"+name.replace("_", "-"), type=float, default=default)
    # Resolve presets and saved settings as defaults. Explicit CLI flags win.
    first = p.parse_args()
    if getattr(first, "helper", False):
        if (not ASYNC_RANKS or not first.resume or not first.out or first.export_int
                or "RANK" in os.environ or int(os.environ.get("WORLD_SIZE", 1)) != 1 or dist.is_initialized()):
            p.error("--helper requires KF_ASYNC_RANKS=1, --resume --out DIR and a process outside torchrun")
        resources.enter_context(helper_slot(Path(first.out)))
    if first.export_int:
        if not (first.qat_from or (first.resume and first.out)):
            p.error("--export-int requires --qat-from CHECKPOINT or --resume --out DIR")
        return first, None
    if first.out is None:
        if not first.smoke or first.resume:
            p.error("Supply --out for training or resume")
        p.set_defaults(out=tempfile.mkdtemp(prefix="killfield-smoke-"))
    saved = None
    if first.resume:
        saved = load_shared(first.out)
        if saved["contract_version"] not in (tobs.VERSION, getattr(tobs, "TOPO_VERSION", tobs.VERSION)):
            raise ValueError("Incompatible observation contract in last.pt")
        p.set_defaults(**{k: v for k, v in saved["args"].items()
                          if k not in ("resume", "qat_from", "init_from", "export_int")})
        if "net" not in saved["args"]:
            p.set_defaults(net="smoke" if saved["args"]["smoke"] else "teacher_attn")
        if first.rival:
            # argparse's append action otherwise appends the repeated command
            # line to the already restored list of external checkpoints.
            p.set_defaults(rival=[])
    elif first.smoke:
        p.set_defaults(net="smoke", device="cpu", envs=32, rollout=1, steps=65, cap=4, epochs=1, stats_rows=32,
                       minibatch=32, forward_batch=32, critic_warmup=1, pool=2,
                       snapshot_every=1, save_every=1)
    args = p.parse_args()
    if hasattr(args, "trap_source"):
        if args.trap_source != "online" and not getattr(args, "trap_bank", None):
            p.error("--trap-source file and mixed require --trap-bank")
        for k, default in dict(scan_every=8, scan_lanes=0, bank_size=20000, per_round=2, online_min=2000,
                               online_ramp=100, online_share=.9, scan_starts=False, preload=False).items():
            name = "trap_" + k
            if not hasattr(args, name):
                setattr(args, name, default)
        if (args.trap_scan_every < 1 or args.trap_scan_lanes < 0 or args.trap_bank_size < 2
                or args.trap_per_round < 1 or args.trap_online_min < 1 or args.trap_online_ramp < 0
                or not 0 <= args.trap_online_share <= 1):
            p.error("Invalid trap scan, bank, or mixing parameters")
        if args.trap_source == "mixed" and args.trap_online_min > args.trap_bank_size:
            p.error("--trap-online-min exceeds --trap-bank-size")
    if getattr(args, "trap_bank", None) or hasattr(args, "trap_source"):
        args.trap_share = getattr(args, "trap_share", 0.)
        if not 0 <= args.trap_share <= 1:
            p.error("--trap-share must lie in [0, 1]")
        if args.neon_workers or args.wheel_workers or args.heuristic_rival or getattr(args, "actor_learner", None):
            p.error("--trap-bank requires the ordinary trainer with network opponents")
    elif getattr(args, "trap_share", 0.):
        p.error("--trap-share requires --trap-bank")
    multi = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if ASYNC_RANKS:
        if getattr(args, "actor_learner", None):
            p.error("KF_ASYNC_RANKS and --actor-learner use incompatible rank layouts")
        if int(os.environ.get("LOCAL_WORLD_SIZE", 1)) != int(os.environ.get("WORLD_SIZE", 1)):
            p.error("KF_ASYNC_RANKS requires all ranks on one host")
        if first.out is None and multi:
            p.error("Supply a shared --out directory for asynchronous ranks")
    args.disk_budget = multi and first.save_every is None and (args.save_every is None or getattr(args, "disk_budget", False))
    if args.save_every is None:
        args.save_every = 512 if multi else 24
    if set(args.heuristic_rival) - HEURISTICS.keys() or len(set(args.heuristic_rival)) != len(args.heuristic_rival):
        p.error("--heuristic-rival must name distinct bots from fable,astra,gemini")
    if saved and args.heuristic_rival != saved["args"].get("heuristic_rival", []):
        p.error("--resume requires the saved heuristic slots")
    if args.neon_workers < 0 or args.neon_envs_per_worker < 1 or (args.neon_workers and not (args.neon_dir and args.mazes)):
        p.error("Neon workers require --neon-dir, --mazes and positive capacity")
    if saved and any(getattr(args, k) != saved["args"].get(k, default) for k, default in
                     (("neon_workers", 0), ("neon_envs_per_worker", 4))):
        p.error("--resume requires the saved Neon worker layout")
    if args.wheel_workers < 0 or args.wheel_envs_per_worker < 1 or (args.wheel_workers and not args.wheel_dir):
        p.error("Wheel workers require --wheel-dir and positive capacity")
    if saved and saved["args"].get("wheel_workers") and any(
            getattr(args, k) != saved["args"][k] for k in ("wheel_workers", "wheel_envs_per_worker")):
        p.error("--resume requires the saved Wheel worker layout")
    args.lr_steps = args.lr_steps or args.steps
    if args.warmup_ramp is None:
        args.warmup_ramp = 10 if args.init_from else 0
    if args.init_warmup < 0 or args.warmup_ramp < 0 or args.keep_policies < 0 or args.milestone_every < 0:
        p.error("--init-warmup, --warmup-ramp, --keep-policies and --milestone-every must be nonnegative")
    if args.amp is None:
        args.amp = torch.device(args.device).type == "cuda"
    if min(args.envs, args.rollout, args.epochs, args.minibatch, args.forward_batch, args.sim_batch,
           args.snapshot_every, args.save_every, args.cap, args.steps, args.lr_steps,
           args.win_seconds, args.stats_rows) <= 0 or not 1 <= args.pool <= 16:
        p.error("Sizes, schedules and time limits must be positive, pool must be 1..16")
    if args.cap_range and not 0 < args.cap_range[0] <= args.cap_range[1]:
        p.error("--cap-range needs two positive ordered frame counts")
    if args.critic_warmup is None:
        cap = (args.cap_range or (args.cap, args.cap))[1]
        args.critic_warmup = math.ceil(3*(cap + 75)/args.rollout)
    if args.critic_warmup < 0 or args.target_kl < 0 or (args.stats_rows < 65536 and not args.smoke):
        p.error("Warm-up and target KL must be nonnegative; full runs need at least 65,536 statistics rows")
    if any(not 0 <= v <= 1 for v in (args.league, args.pfsp_floor, args.pfsp_decay,
                                       args.entropy_min, args.ema, args.lr_floor)):
        p.error("League, PFSP, EMA and schedule fractions must be in [0, 1]")
    if saved:
        # Earlier trainer checkpoints stored the full network configuration
        # before the CLI had a preset name. Preserve that lineage on resume.
        saved_name = saved["args"].get("net", "smoke" if args.smoke else "teacher_attn")
        if args.net != saved_name:
            p.error(f"--resume requires the saved network {saved_name}")
        for k in ("envs", "device", "pool", "rival", "maze_limit", "smoke"):
            if getattr(args, k) != saved["args"][k]:
                p.error(f"--resume uses the saved {k} for live episodes")
    return args, saved


def split_league(league, *, include_curriculum=True):
    shared = league.state(include_curriculum=include_curriculum)
    local = {k: shared.pop(k) for k in ("assigned", "seat", "caps")}
    if "trap_start" in shared:
        local["trap_start"] = shared.pop("trap_start")
    if "curriculum" in shared:
        local["curriculum"] = shared.pop("curriculum")
    rivals = shared["rivals"]
    shared["slot_order"] = list(rivals)
    local["rivals"] = {k: rivals.pop(k) for k in list(rivals) if "heuristic" in rivals[k] or "neon" in rivals[k] or "wheel" in rivals[k]}
    return shared, local


def local_checkpoint(out, state):
    return torch.load(Path(out)/state["generation"]/f"rank-{rank()}.pt", weights_only=False)


def async_update(state, *, whole=False):
    pushes, ranks = state["pushes"], len(state["rank_pushes"])
    if "update_offset" in state:
        # Exact even at a cadence boundary after several different rank counts.
        num, den = state["update_offset"]
        pushes, ranks = pushes * den + num * ranks, ranks * den
    return pushes // ranks if whole else pushes / ranks


def async_log(state):
    window = state["push_window"]
    return dict(pushed_updates=state["pushes"], global_update=async_update(state),
                rank_pushes=state["rank_pushes"], rank_seconds=state["rank_seconds"],
                rank_mean_weight=[s["weight"]/max(1, s["count"]) if s["max_tau"] is not None else None
                                  for s in window],
                rank_dropped=[s["dropped"] for s in window], rank_max_tau=[s["max_tau"] for s in window],
                global_results_seat0=state["results"],
                **({"helper_pushes": state["helper_pushes"]} if "helper_pushes" in state else {}),
                **({"global_by_start": state["by_start"]} if "by_start" in state else {}))


def start_statistics(buf, league):
    """Per rollout, per opponent. Results use the learner's view, or seat zero in self-play."""
    slots = len(league.tally) + 1
    group = (buf.trap_slot.long() + 1 + slots * buf.trap_start.long()).flatten()
    learner_seat = (~buf.learner[..., 0]).long()
    result = buf.result.gather(2, learner_seat.unsqueeze(-1)).flatten()
    scored = buf.done.flatten() & (result >= 0)
    decisions = (buf.learner & buf.live).sum(-1).flatten()
    totals = group.new_zeros((2 * slots, 5))
    totals[:, 4].scatter_add_(0, group, decisions)
    totals.view(-1).scatter_add_(0, 5 * group + result.clamp_min(0), scored.long())
    values = reduced(totals).view(2, slots, 5).tolist()
    names = {0: "selfplay", **{s + 1: rival.name for s, rival in league.rivals.items()}}
    return {kind: {name: dict(results=rows[s][:4], learner_decisions=rows[s][4]) for s, name in names.items()}
            for kind, rows in zip(("fresh", "trap_start"), values, strict=True)}


def merge_start_statistics(total, report):
    for kind, rivals in report.items():
        group = total.setdefault(kind, {})
        for name, row in rivals.items():
            dest = group.setdefault(name, dict(results=[0] * 4, learner_decisions=0))
            dest["learner_decisions"] += row["learner_decisions"]
            for i, n in enumerate(row["results"]):
                dest["results"][i] += n


def async_root(out):
    tag = hashlib.sha256(os.fsencode(out.resolve())).hexdigest()[:16]
    return Path("/dev/shm") / f"kf-async-{os.getuid()}-{tag}"


class HelperSlot(NamedTuple):
    root: Path
    n: int
    slot: int
    gpu: str
    token: str
    owner: object
    retiring: set

    def check_owner(self):
        import fcntl
        try:
            fcntl.flock(self.owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise SystemExit(0)  # Rank 0 closed (or died with) its session lease.


@contextmanager
def helper_slot(out):
    """Lease a fixed inbox. Kernel leases disappear on SIGKILL, including rank 0's."""
    import fcntl
    global _helper
    # KF_HELPER_GPU names the physical card (the box's GPU proxy ignores CUDA_VISIBLE_DEVICES).
    gpu = os.environ.get("KF_HELPER_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES", "") or "cpu"
    if not all(c.isalnum() or c in "-_" for c in gpu):
        raise ValueError("A helper requires one card in KF_HELPER_GPU")

    def terminate(*_):
        raise SystemExit(0)

    with ExitStack() as stack:
        stack.callback(signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, terminate))
        if "KF_WATCHDOG_PID" in os.environ:
            import ctypes
            # Linux clears PDEATHSIG across fork. Arm the actual trainer, then close the parent-death race.
            if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0):
                raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG)")
            if os.getppid() != int(os.environ["KF_WATCHDOG_PID"]):
                raise SystemExit(0)
        base = async_root(out)
        try:
            root = base / (base / "current").read_text()
            layout = json.loads((root / "layout").read_text())
            owner = stack.enter_context((root / "owner").open("rb"))
        except FileNotFoundError:
            raise ValueError("No helper-capable asynchronous master running for this output directory") from None
        try:
            fcntl.flock(owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError("The asynchronous master is no longer running")
        if layout["cuda"] and (gpu == "cpu" or gpu in layout["cards"]):
            raise ValueError("Set KF_HELPER_GPU to one GPU outside the regular rank set")
        last = out / "last.pt"
        if not last.exists() or checkpoint_identity(last) == layout["previous_save"]:
            raise ValueError("Helper needs a last.pt published since this master started")
        for slot in range(layout["ranks"], layout["capacity"]):
            inbox = root / f"helper-{slot}"
            lease = stack.enter_context((inbox / "lease").open("rb"))
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (inbox / "push.pt").exists():
                fcntl.flock(lease, fcntl.LOCK_UN)
                continue  # A complete push from the previous occupant is still owed.
            card = stack.enter_context((out / f"helper-{gpu}.lock").open("a+"))
            try:
                fcntl.flock(card, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"Helper GPU {gpu} is occupied or being probed") from None
            card.truncate(0)
            print(os.getpid(), card.fileno(), file=card, flush=True)
            _helper = HelperSlot(root, layout["ranks"], slot, gpu, uuid.uuid4().hex, owner, set())
            try:
                yield
            except FileNotFoundError:
                _helper.check_owner()
                raise
            finally:
                _helper = None
            return
        raise ValueError("No free helper slot in this asynchronous master (KF_ASYNC_MAX_RANKS)")


def checkpoint_identity(path):
    st = path.stat()
    return [st.st_ino, st.st_mtime_ns]


def remove_master_directory(path):
    # Detach all inbox pathnames before deletion. An exiting helper cannot create
    # a new temporary file in a directory that rmtree has already enumerated.
    retired = path.with_name(f"{path.name}.retired")
    if retired.exists():
        shutil.rmtree(retired)
    if path.exists():
        path.rename(retired)
        shutil.rmtree(retired)


def async_snapshot_due(league, previous, update):
    cadence = league.args.snapshot_every
    return not league.order or update//cadence > previous//cadence


class AsyncMaster:
    """Single-host master. Only host copies and small metadata transactions hold the lock."""

    def __init__(self, out, policy, league, ema, counters, history, *, resumed=False, fresh_stats=False):
        import fcntl
        self.flock = fcntl
        self.out, self.n, self.rank = out, worker_world_size(), rank()
        self.staleness_limits = None
        limits = os.environ.get("KF_ASYNC_STALENESS")
        if limits is not None:
            try:
                a, b = map(int, limits.split(":"))
                if not 0 <= a <= b:
                    raise ValueError
            except ValueError:
                raise ValueError("KF_ASYNC_STALENESS requires integer A:B with 0 <= A <= B") from None
            self.staleness_limits = a, b
        base = async_root(out)
        self.slots = out / ".async-snapshots"
        self.params = list(policy.parameters())
        self.base = torch.empty(sum(p.numel() for p in self.params), dtype=torch.float32)
        self.views = [v.view_as(p) for v, p in zip(self.base.split([p.numel() for p in self.params]),
                                                   self.params, strict=True)]
        self.version = 0
        self.local_generation = None
        self.pending_save = None
        self.norms = copy.deepcopy(getattr(policy, "norms", nn.ModuleDict())).cpu()
        burn_stats = copy.deepcopy(self.norms) if self.rank and fresh_stats else None
        if self.rank == 0:
            # Never reuse a mapping or an inbox across restarts, even if an orphan is still exiting.
            remove_master_directory(base)
            base.mkdir(mode=0o700)
            self.root = base / uuid.uuid4().hex
            self.root.mkdir()
            self.owner = (self.root / "owner").open("wb")
            fcntl.flock(self.owner, fcntl.LOCK_EX)
            (self.root / "reserve").touch()
            capacity = max(self.n, int(os.environ.get("KF_ASYNC_MAX_RANKS", "8")))
            self.inboxes = {}
            for slot in range(self.n, capacity):
                inbox = self.root / f"helper-{slot}"
                inbox.mkdir()
                (inbox / "lease").touch()
                self.inboxes[slot] = inbox
            visible = os.environ.get("KF_RANK_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES")
            cards = visible.split(",")[:self.n] if visible else list(map(str, range(self.n)))
            layout = dict(ranks=self.n, capacity=capacity, cuda=self.params[0].is_cuda, cards=cards, previous_save=(
                checkpoint_identity(out / "last.pt") if (out / "last.pt").exists() else None))
            (self.root / "layout").write_text(json.dumps(layout))
            self.slots.mkdir(exist_ok=True)
            self._map(league, create=True)
            self._pack()
            self.master.copy_(self.base)
            counts = history.get("rank_pushes", [counters["update"]] * self.n)
            pushes = history.get("pushes", sum(counts))
            seconds = history.get("rank_seconds", [0.] * len(counts))
            resume_fields = {}
            for key in ("helper_pushes", "helper_results"):
                if key in history:
                    resume_fields[key] = history[key]
            if "update_offset" in history:
                resume_fields["update_offset"] = history["update_offset"]
            window = self.empty_push_window()
            if len(counts) != self.n:
                old = len(counts)
                offset = Fraction(*history.get("update_offset", (0, 1)))
                offset += Fraction(pushes, old) - Fraction(pushes, self.n)
                resume_fields["update_offset"] = (offset.numerator, offset.denominator)
                resume_fields["rank_count"] = {"event": "rank_count", "from": old, "to": self.n}
                counts = (counts + [0] * self.n)[:self.n]
                seconds = (seconds + [0.] * self.n)[:self.n]
                kept = min(old, self.n)
                if "push_window" in history:
                    window[:kept] = history["push_window"][:kept]
                for stats in window[old:]:
                    stats["max_tau"] = 0
            self._write(dict(**counters, **resume_fields, pushes=pushes, rank_pushes=counts,
                             **({"by_start": history["by_start"]} if "by_start" in history else {}),
                             push_window=window, rank_seconds=seconds,
                             results=history.get("results", [0]*4), version=0, slots={},
                             draining=league.draining, order=list(league.order),
                             ack=[-1]*self.n, busy=[[] for _ in range(self.n)], request=None,
                             final="checkpoint-"+uuid.uuid4().hex))
            # Calibration tables and the initial EMA may depend on the burn-in rank.
            if self.n > 1 and not resumed:
                save(self.slots/"initial.pt", dict(buffers=dict(policy.named_buffers()), ema=ema.state_dict()))
            (base / "current").write_text(self.root.name)
        if self.n > 1 and _helper is None:
            dist.barrier()
        if self.rank:
            self.root = _helper.root if _helper is not None else base / (base / "current").read_text()
            self._map(league, create=False)
        if self.rank and not resumed:
            initial = torch.load(self.slots/"initial.pt", map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name, buf in policy.named_buffers():
                    buf.copy_(initial["buffers"][name])
            ema.load_state_dict(initial["ema"])
        self.lock_file = (self.root/"lock").open("a+b") if _helper is None else None
        self.policy = policy
        if _helper is not None:
            self.version = -1
            self.helper_pushes = 0
        if self.rank and not resumed:
            tally, recent = league.tally.cpu(), league.recent.cpu()
            with self.locked(write=True):
                self.tally.add_(tally)
                self.recent.add_(recent)
                merge_moments(self.norms, burn_stats)
        self.refresh(policy, league)
        self.last_push = time.monotonic()

    def empty_push_window(self):
        return [dict(count=0, weight=0., dropped=0, max_tau=None) for _ in range(self.n)]

    def _tensor(self, name, example, create):
        path = self.root/name
        if create:
            # Reserve tmpfs pages up front so a short /dev/shm fails at startup.
            with path.open("wb") as stream:
                os.posix_fallocate(stream.fileno(), 0, example.numel()*example.element_size())
        if _helper is not None and path.stat().st_size != example.numel()*example.element_size():
            raise ValueError(f"Helper's {name} layout differs from the master; check the trainer environment")
        return torch.from_file(str(path), shared=_helper is None, size=example.numel(),
                               dtype=example.dtype).view_as(example)

    def _map(self, league, create):
        self.master = self._tensor("weights", self.base, create)
        self.tally = self._tensor("tally", league.tally, create)
        self.recent = self._tensor("recent", league.recent, create)
        if create:
            self.tally.copy_(league.tally)
            self.recent.copy_(league.recent)
        for name, moment in self.norms.items():
            for key, buf in list(moment.named_buffers()):
                mapped = self._tensor(f"{name}-{key}", buf, create)
                if create:
                    mapped.copy_(buf)
                setattr(moment, key, mapped)

    def _write(self, state):
        tmp = self.root / "state.tmp"
        tmp.write_text(json.dumps(state))
        tmp.replace(self.root / "state.json")

    @contextmanager
    def locked(self, *, write=False):
        self.flock.flock(self.lock_file, self.flock.LOCK_EX if write else self.flock.LOCK_SH)
        try:
            state = json.loads((self.root/"state.json").read_text())
            if write:
                (self.root / "writing").touch()
            yield state
            if write:
                self._write(state)
                (self.root / "writing").unlink()
        finally:
            self.flock.flock(self.lock_file, self.flock.LOCK_UN)

    @torch.no_grad()
    def _pack(self):
        for target, source in zip(self.views, self.params, strict=True):
            target.copy_(source, non_blocking=True)
        sync(self.params[0].device)

    def _image(self):
        self.base.copy_(self.master)
        return {k: v.clone() for k, v in self.norms.state_dict().items()}

    @torch.no_grad()
    def _install(self, policy, norms):
        for target, source in zip(self.params, self.views, strict=True):
            target.copy_(source, non_blocking=True)
        if norms:
            policy.norms.load_state_dict(norms)
        sync(self.params[0].device)

    def refresh(self, policy, league):
        if _helper is None:
            with self.locked() as state:
                norms = self._image()
                tally, recent = self.tally.clone(), self.recent.clone()
        else:
            # Optimistic checkout. Even a SIGSTOP during the copy holds no master lock.
            # Keep the old inode open so it cannot be recycled between the two reads.
            path = self.root / "state.json"
            while True:
                _helper.check_owner()
                with path.open() as stream:
                    state = json.load(stream)
                    norms = self._image()
                    tally, recent = self.tally.clone(), self.recent.clone()
                    if not (self.root / "writing").exists() and os.path.samestat(os.fstat(stream.fileno()), path.stat()):
                        break
                time.sleep(.01)
        self.base_version = state["pushes"]
        self._install(policy, norms)
        league.tally.copy_(tally)
        league.recent.copy_(recent)
        return state

    def begin(self, world, league, device):
        if _helper is not None:
            state = self.refresh(self.policy, league)
            tally, recent = league.tally, league.recent
        else:
            if self.rank == 0 and self.accept_helpers(league):
                self.refresh(self.policy, league)
            with self.locked() as state:
                tally, recent = self.tally.clone(), self.recent.clone()
        if state["request"] and _helper is None:
            self.local_save(state["request"], world, league, device)
        if state["version"] != self.version or (_helper is not None and _helper.retiring):
            assigned = set(league.assigned.unique().tolist()) if _helper is not None else set()
            for slot, name in state["slots"].items():
                slot = int(slot)
                if slot not in league.rivals or league.rivals[slot].name != name:
                    if _helper is not None:
                        # Regular ranks never wait for helper episodes to drain. Finish old
                        # episodes locally and tag their results with the actual rival name.
                        _helper.retiring.add(slot)
                        if slot in assigned:
                            continue
                    data = torch.load(self.slots/f"slot-{slot}.pt", map_location="cpu", weights_only=True)
                    if data["name"] != name:
                        if _helper is not None:
                            continue  # Rank 0 published another snapshot during checkout.
                        raise RuntimeError(f"League slot {slot} expected {name}, found {data['name']}")
                    league.rivals.pop(slot, None)  # release the old model and its graphs before allocation
                    league.install(slot, name, data)
                    if _helper is not None:
                        _helper.retiring.discard(slot)
            league.order = list(state["order"])
            league.draining = state["draining"]
            league.next_routes = None
            self.version = state["version"]
        league.tally.copy_(tally)
        league.recent.copy_(recent)
        if _helper is not None and _helper.retiring:
            # The master now tracks replacements in these slots. Use a neutral prior
            # for the remaining local episodes against each retired opponent.
            league.recent[list(_helper.retiring)] = 0
        return state

    def accept_helpers(self, league):
        """Only rank 0 consumes atomically published CPU packets, between its own rollouts."""
        applied = False
        for slot, inbox in self.inboxes.items():
            path = inbox / "push.pt"
            if not path.exists():
                continue
            packet = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            with self.locked(write=True) as state:
                tau = state["pushes"] - packet["base_version"]
                weight = self.push_weight(tau)
                # N counts regular ranks throughout a session, including across helper arrivals/departures.
                if weight:
                    self.master.add_(packet["delta"], alpha=weight/self.n)
                if packet["moments"]:
                    moments = copy.deepcopy(self.norms)
                    moments.load_state_dict(packet["moments"])
                    merge_moments(self.norms, moments)
                results = state.setdefault("helper_results", {})
                delta = packet["pfsp"]
                for i, name in packet["names"].items():
                    counts = delta[i].tolist()
                    previous = results.get(name, [0]*4)
                    results[name] = [a+b for a, b in zip(previous, counts, strict=True)]
                    if i not in league.rivals or league.rivals[i].name != name:
                        delta[i].zero_()  # Retired rival. Never credit its replacement.
                self.tally.add_(delta)
                self.recent.mul_(league.args.pfsp_decay**(1/self.n)).add_(delta)
                self.advance(state, **packet["counts"])
                state["helper_pushes"] = state.get("helper_pushes", 0) + 1
                state.setdefault("helper_ack", {})[str(slot)] = dict(token=packet["token"], push=packet["push"],
                                                                     tau=tau, weight=weight)
                # Unlink before publishing the acknowledgement so the next occupant
                # cannot replace this file between the acknowledgement and removal.
                path.unlink()
            applied = True
        return applied

    def push_weight(self, tau):
        if self.staleness_limits is not None:
            a, b = self.staleness_limits
            if tau > b:
                return 0.
            if tau > a:
                return a / tau
        return 1.

    @staticmethod
    def advance(state, gained, frames, rounds, results, entropy, by_start):
        state["pushes"] += 1
        state["update"] = async_update(state, whole=True)
        state["decisions"] += gained
        change = state.get("rank_count")
        if change is not None and "decisions" not in change:
            change.update(update=state["update"], decisions=state["decisions"])
        state["frames"] += frames
        state["rounds"] += rounds
        state["entropy_steps"] += entropy
        state["results"] = [a+b for a, b in zip(state["results"], results, strict=True)]
        if by_start is not None:
            merge_start_statistics(state.setdefault("by_start", {}), by_start)

    def helper_push(self, league, delta, additions, counts):
        before = self.base.clone()
        self._pack()
        self.helper_pushes += 1
        inbox = self.root / f"helper-{self.rank}"
        packet = ram_image(dict(delta=self.base.sub_(before), pfsp=delta.cpu(),
                                names={i: r.name for i, r in league.rivals.items()},
                                moments=additions.cpu().state_dict() if additions else None,
                                counts=counts, base_version=self.base_version,
                                token=_helper.token, push=self.helper_pushes))
        del before
        tmp = inbox / "push.tmp"
        with tmp.open("wb") as stream:
            # Serialize reservations only between helpers. Leave tmpfs space for master metadata
            # even if this process is SIGKILLed while writing a large policy delta.
            with (self.root / "reserve").open("rb") as reserve:
                self.flock.flock(reserve, self.flock.LOCK_EX)
                if shutil.disk_usage(inbox).free < len(packet) + (16 << 20):
                    raise RuntimeError("Insufficient free /dev/shm for a helper push")
                os.posix_fallocate(stream.fileno(), 0, len(packet))
            stream.write(packet)
        del packet
        tmp.replace(inbox / "push.pt")
        while True:
            _helper.check_owner()
            state = json.loads((self.root / "state.json").read_text())
            ack = state.get("helper_ack", {}).get(str(self.rank), {})
            if ack.get("token") == _helper.token and ack["push"] == self.helper_pushes:
                self.staleness, self.weight = ack["tau"], ack["weight"]
                return state  # begin() pulls a coherent image before the next rollout.
            if state["decisions"] >= league.args.steps:
                raise SystemExit(0)
            time.sleep(.05)

    @torch.no_grad()
    def push(self, policy, league, delta, additions, gained, frames, rounds, results, entropy, *, by_start=None):
        if _helper is not None:
            counts = dict(gained=gained, frames=frames, rounds=rounds, results=results, entropy=entropy,
                          by_start=by_start)
            return self.helper_push(league, delta, additions, counts)
        # Retain the exact checkout that produced this delta even if other ranks pushed meanwhile.
        before = self.base.clone() if self.n > 1 else None
        self._pack()
        if before is not None:
            self.base.sub_(before)
            del before
        delta = delta.cpu()
        busy = league.assigned.unique().tolist()
        if additions is not None:
            additions.cpu()
        with self.locked(write=True) as state:
            tau = state["pushes"] - self.base_version
            weight = self.push_weight(tau)
            if self.n == 1:
                self.master.copy_(self.base)
                for k, buf in self.norms.state_dict().items():
                    buf.copy_(policy.norms.state_dict()[k])
            else:
                if weight:
                    self.master.add_(self.base, alpha=weight/self.n)
                merge_moments(self.norms, additions)
            norms = self._image()
            self.tally.add_(delta)
            if self.n == 1:
                self.recent.copy_(league.recent)
            else:
                self.recent.mul_(league.args.pfsp_decay**(1/self.n)).add_(delta)
            tally, recent = self.tally.clone(), self.recent.clone()
            state["ack"][self.rank], state["busy"][self.rank] = self.version, busy
            self.staleness = tau
            window = state["push_window"]
            stats = window[self.rank]
            stats["max_tau"] = max(stats["max_tau"], tau) if stats["count"] else tau
            stats["count"] += 1
            stats["weight"] += weight
            stats["dropped"] += int(weight == 0)
            if self.rank == 0:
                # The row covers exactly the pushes up to this checkout, including ours.
                state["push_window"] = self.empty_push_window()
            self.advance(state, gained, frames, rounds, results, entropy, by_start)
            self.base_version = state["pushes"]
            state["rank_pushes"][self.rank] += 1
            now = time.monotonic()
            state["rank_seconds"][self.rank] = now - self.last_push
            self.last_push = now
        self._install(policy, norms)
        league.tally.copy_(tally)
        league.recent.copy_(recent)
        state["push_window"] = window
        return state

    def snapshot(self, policy, league, state, scheduled):
        # Until every worker acknowledges the drain, an apparently free slot can
        # still be assigned mid-rollout. Only the drained slot can be recycled.
        busy = None
        if self.n > 1:
            busy = set(league.order)
            slot = league.draining
            if slot is not None and all(v == self.version and slot not in lanes
                                        for v, lanes in zip(state["ack"], state["busy"], strict=True)):
                busy.discard(slot)
        previous = league.draining
        installed = league.snapshot(policy, state["update"], scheduled=scheduled, busy=busy)
        if installed:
            slot = league.order[-1]
            rival = league.rivals[slot]
            if self.n > 1 or self.inboxes:
                save(self.slots/f"slot-{slot}.pt", rival.state())
        if installed or previous != league.draining:
            with self.locked(write=True) as shared:
                if installed:
                    self.tally[slot].zero_()
                    self.recent[slot].zero_()
                    shared["slots"][str(slot)] = rival.name
                shared["version"] += 1
                self.version = shared["version"]
                shared.update(order=list(league.order), draining=league.draining)
        return installed

    def local_save(self, generation, world, league, device):
        """Freeze this rank's simulator, feature history, live rivals, trap bank and RNG."""
        if self.local_generation == generation:
            return
        folder = self.out/generation
        folder.mkdir(exist_ok=True)
        local = dict(assigned=league.assigned, seat=league.seat, caps=league.caps,
                     rivals={s: rival.state() for s, rival in league.rivals.items() if not isinstance(rival, Rival)})
        if hasattr(league, "trap_start"):
            local["trap_start"] = league.trap_start
        if league.curriculum:
            local["curriculum"] = league.curriculum.state()
        save(folder/f"rank-{self.rank}.pt", dict(world=world_without_bank(world), league=local, **rng_state(device)))
        self.local_generation = generation

    def stage_save(self, generation, shared, weights, name, *, final):
        folder = self.out/generation
        folder.mkdir(exist_ok=True)
        save(folder/"shared.pt", dict(shared, world_size=self.n, generation=generation, policy_file=name))
        save(folder/"policy.pt", weights)
        (folder/"policy-file").write_text(name)
        self.pending_save = (folder, name)
        if not final:
            with self.locked(write=True) as state:
                state["request"] = generation

    def publish_ready(self):
        if self.pending_save is None:
            return
        folder, name = self.pending_save
        if all((folder/f"rank-{i}.pt").exists() for i in range(self.n)):
            (folder/"policy.pt").replace(self.out/name)
            (folder/"shared.pt").replace(self.out/"last.pt")
            with self.locked(write=True) as state:
                state["request"] = None
            prune_generations(self.out, folder.name, name, protected=state["final"])
            self.pending_save = None

    def finish(self):
        if self.lock_file is not None:
            self.lock_file.close()
        if self.rank == 0:
            self.owner.close()
            shutil.rmtree(self.slots)
            remove_master_directory(self.root.parent)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    with ExitStack() as resources:
        args, state = arguments(resources)
        if not args.export_int:
            return train(args, state, resources)
    if int(os.environ.get("RANK", 0)) != 0:
        return
    source = Path(args.qat_from) if args.qat_from else Path(args.out) / "last.pt"
    dest = Path(args.export_int)
    if source.resolve() == dest.resolve():
        raise ValueError("Choose an export path distinct from the source checkpoint")
    model = checkpoint_ema(source, "cpu")
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = export_int(model, dest)
    print(f"{digest}  {dest}", flush=True)


def learner_setup(policy, args, state, device):
    if os.environ.get("KF_OPP_CRITIC") == "1":
        # Reserve IDs for self-play and both worker slots, including a Wheel
        # worker enabled later on resume. Snapshot and frozen IDs stay stable.
        slots = 3 + args.pool + len(args.rival) + len(args.heuristic_rival)
        policy.opponent_critic = OpponentCritic(slots, device)
        if state and "opponent_critic.offset" in state["policy"]:
            policy.opponent_critic.load_state_dict({
                k.removeprefix("opponent_critic."): v for k, v in state["policy"].items()
                if k.startswith("opponent_critic.")})
    if os.environ.get("KF_OUTCOME_CLEAN") == "1" and isinstance(policy, QNetwork):
        for name in ("outcome", "utility"):
            policy.layer(name).register_forward_pre_hook(detach_head_input)
    optimizer = make_optimizer(policy, args.lr, None if state is None else state["optimizer"])
    overlap = (os.environ.get("KF_OVERLAP_ALLREDUCE") == "1" and world_size() > 1
               and device.type == "cuda" and isinstance(policy, Network))
    reducer = (BucketedGradients(policy, getattr(torch, args.allreduce_dtype),
                                float(os.environ.get("KF_BUCKET_MB", 25))) if overlap else None)
    functions = update_functions(policy, args.compile, overlap=overlap)
    use_scaler = args.amp and device.type == "cuda" and amp_dtype(device) == torch.float16
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    return optimizer, scaler, reducer, functions


def detach_head_input(module, inputs):
    return (inputs[0].detach(),)


def initial_policy(args, device, world):
    init = None
    if args.init_from:
        init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        policy = model_from(init, device)
        if isinstance(policy, QNetwork):
            raise ValueError("--init-from takes a float checkpoint; continue a QAT run with --resume")
        args.net = next((k for k, cfg in PRESETS.items() if cfg == policy.config), args.net)
        if args.outcome_head and args.outcome_head != policy.config.outcome_head:
            # Same weights; the heads-only warm-up refits the outcome head on its new input.
            policy.config = replace(policy.config, outcome_head=args.outcome_head)
    elif args.qat_from:
        policy = checkpoint_ema(args.qat_from, device)
        if isinstance(policy, QNetwork) or policy.config.role != "root" or policy.config.attention_blocks:
            raise ValueError("--qat-from training requires a pooled float root checkpoint")
        # The checkpoint determines the architecture, even for a smoke run.
        args.net = next((k for k, cfg in PRESETS.items() if cfg == policy.config), args.net)
        policy = calibrate_first_rollout(world, policy, args, device)
    else:
        policy = Network(replace(PRESETS[args.net], outcome_head=args.outcome_head or "private")).to(device)
    return policy, init


def train(args, state, resources):
    device = launch(args.device)
    if ASYNC_RANKS and args.resume and state["decisions"] >= args.steps:
        return
    if args.smoke and device.type == "cpu":
        torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and (out / "last.pt").exists():
        raise FileExistsError(f"Use --resume to continue {out} or choose a new output directory")
    if world_size() > 1:
        path = [str(out)]
        dist.broadcast_object_list(path, 0, device=device)
        out = Path(path[0])
    torch.manual_seed(rank_seed(args.seed))
    if getattr(args, "actor_learner", None):
        return train_split(args, state, resources, out, device)
    ranks = worker_world_size()
    saved_ranks = state.get("world_size", 1) if ASYNC_RANKS and state is not None else ranks
    rank_change = saved_ranks != ranks
    added_rank = _helper is not None or rank() >= saved_ranks
    # Once elastic, retain the generation format even when only rank 0 remains.
    async_shards = ASYNC_RANKS and (ranks > 1 or rank_change or (state is not None and "generation" in state))
    if rank_change and (args.neon_workers or args.wheel_workers):
        # Existing CPU worker tapes/pools own fixed lane prefixes in the saved worlds.
        args.async_worker_ranks = getattr(args, "async_worker_ranks", saved_ranks)
    if added_rank:
        # Older single-rank saves inline both halves in last.pt.
        for key in ("world", "cpu_rng", "cuda_rng"):
            state.pop(key, None)
        league_state = state["league"]
        for key in ("assigned", "caps", "seat", "curriculum", "trap_start"):
            league_state.pop(key, None)
        league_state["rivals"] = {slot: rival for slot, rival in league_state["rivals"].items()
                                  if not ("heuristic" in rival or "neon" in rival or "wheel" in rival)}
        for key in ("tally", "recent"):
            league_state[key] = league_state[key].to(device)
        del league_state
        # Keep rank 0's warmed Adam from last.pt. A fresh Adam ran 24 full-rate steps from m = v = 0 (the ramp is
        # long over when a helper or grown rank joins), and its first pushes jerked the master (T0.7, 2026-11-27:
        # the sharpest dip of the run followed the helper pushes at updates 280-292; review-t07-regression-neon.md).
    elif state is not None and "generation" in state:
        if rank() == 0:
            prune_generations(out, state["generation"], state["policy_file"])
        local = local_checkpoint(out, state)
        league_part = local.pop("league")
        rivals = state["league"]["rivals"]
        rivals.update(league_part.pop("rivals"))
        state["league"]["rivals"] = {i:rivals[i] for i in state["league"].pop("slot_order")}
        state["league"].update(league_part)
        for key in ("tally", "recent"):
            state["league"][key] = state["league"][key].to(device)
        state.update(local)
        del local, league_part, rivals
    elif (ASYNC_RANKS and state is not None and device.type == "cuda"
          and state["world"][0][0].tx.device.type == "cpu"):
        # Multi-rank startup (or an orphan from an interrupted grow) mapped
        # the inline checkpoint to CPU. Its owner needs the original CUDA world.
        state = torch.load(out/"last.pt", weights_only=False, mmap=True)
    digest = bank_digest(args)
    if state is None:
        world = new_world(args, device)
        if ASYNC_RANKS and worker_world_size() > 1 and not (args.init_from or args.qat_from):
            # Common random network for burn-in, independent rank-local action streams.
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.random.default_generator.manual_seed(args.seed)
                policy, init = initial_policy(args, device, world)
        else:
            policy, init = initial_policy(args, device, world)
    else:
        if state["bank_sha256"] != digest:
            raise ValueError("Resume requires the original maze-bank contents and row order")
        if added_rank:
            history = state["async_history"]
            pushes = history.get("pushes", sum(history["rank_pushes"]))
            saved_update = Fraction(pushes, saved_ranks) + Fraction(*history.get("update_offset", (0, 1)))
            seed_key = f"{args.seed}:{rank()}:{saved_update}"
            if _helper is not None:
                seed_key += f":helper:{_helper.token}"
            seed = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:8], "little") >> 1
            torch.manual_seed(seed)
            world = new_world(args, device, seed=seed)
        else:
            world = state["world"]
            bank = load_bank(args, device)
            for sim, _ in world:
                sim.bank = bank
        policy = model_from(state, device)
    broadcast_model(policy)
    if (getattr(policy.config, "contract_version", tobs.VERSION) != tobs.VERSION
            and getattr(world[0][1], "contract_version", tobs.VERSION) != policy.config.contract_version):
        raise ValueError("Set KF_OBS_VERSION to the contract of the migrated learner")
    ema = copy.deepcopy(policy).eval().requires_grad_(False)
    optimizer, scaler, reducer, functions = learner_setup(policy, args, state, device)
    league = League(args, policy, device, None if state is None else state["league"], seed_snapshot=False, world=world,
                    fresh_update=state["update"] if added_rank else None)
    if league.neon:
        resources.callback(league.neon.close)
    if league.wheel:
        resources.callback(league.wheel.close)
    decisions = frames = rounds = update = 0
    history = state.get("async_history", {}) if state is not None else {}
    if state is not None:
        warmup_until, warmup_mode = state["warmup_until"], state.get("warmup_mode", "critic")
    elif args.init_from:
        warmup_until, warmup_mode = args.init_warmup, "heads"
    else:
        warmup_until, warmup_mode = args.critic_warmup, "critic"
    entropy_steps = 0
    burn_report = None
    if state is None and args.init_from:
        if init.get("ema") is not None:
            ema.load_state_dict(init["ema"])
        decisions = int(init.get("decisions", 0))
        entropy_steps = init.get("entropy_decay_steps", 0)
        del init
    if state is not None:
        ema.load_state_dict(state["ema"])
        if not added_rank and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        decisions, frames, rounds, update = (state[k] for k in ("decisions", "frames", "rounds", "update"))
        entropy_steps = state["entropy_decay_steps"]
        if not added_rank:
            restore_rng(state, device)
        state.clear()
        del state
    sim, feat = world[0]
    obs = observe(world)
    if not args.resume:
        keep = bool(args.qat_from or args.init_from)
        obs, burn_report = burn_in(world, obs, policy, league, args, keep_stats=keep)
        if not keep:
            ema.load_state_dict(inference_weights(policy.state_dict()))
        if rank() == 0:
            print("Burn-in " + json.dumps(burn_report), flush=True)
    master = None
    if ASYNC_RANKS:
        counters = dict(decisions=decisions, frames=frames, rounds=rounds, update=update, entropy_steps=entropy_steps)
        master = AsyncMaster(out, policy, league, ema, counters, history, resumed=args.resume,
                             fresh_stats=not (args.resume or args.init_from or args.qat_from))
    if _helper is not None:
        helper_log = resources.enter_context((out / f"helper-{_helper.gpu}.jsonl").open("a"))
        helper_info = dict(gpu=_helper.gpu, pid=os.getpid(), session=_helper.token, slot=_helper.slot)
        print(json.dumps(dict(**helper_info, event="attached", pushes=0)), file=helper_log, flush=True)
        ema_source = None
    last_snapshot_check, last_save = update, update
    buf = Rollout(obs, args.rollout, len(sim.bank))
    if hasattr(league, "trap_start"):
        buf.trap_start = torch.empty_like(buf.done)
        buf.trap_slot = torch.empty_like(buf.done, dtype=torch.int16)
        if league.curriculum:
            buf.trap_role = torch.empty_like(buf.done, dtype=torch.uint8)
    if rank() == 0:
        print(f"{type(feat).__name__}, {sum(p.numel() for p in policy.parameters()):,} parameters, "
              f"{len(sim.bank)} mazes, {args.envs*ranks} total environments, output {out}", flush=True)
    writer = DistributedSave(out, device) if world_size() > 1 else None
    uploader = Uploader(args) if rank() == 0 and args.hf_repo else None
    milestone = decisions // args.milestone_every if args.milestone_every else 0
    if writer:
        resources.callback(writer.close)

    def checkpoint(final, progress=None):
        nonlocal milestone
        weights = dict(**payload(policy), ema=ema.state_dict(), decisions=decisions,
                       entropy_decay_steps=entropy_steps)
        millions = f"{decisions//1000000}.{decisions%1000000:06d}".rstrip("0").rstrip(".")
        name = f"policy-{millions}m.pt"
        shared = dict(**weights, bank_sha256=digest, args=vars(args), optimizer=optimizer.state_dict(),
                      scaler=scaler.state_dict(), frames=frames, rounds=rounds, update=update,
                      warmup_until=warmup_until, warmup_mode=warmup_mode)
        shared["policy"] = policy.state_dict()
        if progress is not None:
            # Adam, scaler and EMA run locally. The shared save holds rank 0's
            # copies, which surviving ranks have always loaded on resume.
            shared["async_history"] = {k: progress[k] for k in ("rank_pushes", "rank_seconds", "results")}
            if "update_offset" in progress or "helper_results" in progress:
                shared["async_history"]["pushes"] = progress["pushes"]
            for key in ("update_offset", "helper_results", "helper_pushes"):
                if key in progress:
                    shared["async_history"][key] = progress[key]
            # Regular saves follow rank 0's logged push, which emptied the window.
            # A final refresh can include late pushes from other ranks.
            if final and any(s["count"] for s in progress["push_window"]):
                shared["async_history"]["push_window"] = progress["push_window"]
            if "by_start" in progress:
                shared["async_history"]["by_start"] = progress["by_start"]
        if async_shards:
            generation = progress["final"] if final else "checkpoint-"+uuid.uuid4().hex
            master.local_save(generation, world, league, device)
            shared["league"], _ = split_league(league, include_curriculum=False)
            master.stage_save(generation, shared, weights, name, final=final)
            master.publish_ready()
        else:
            local = dict(world=world_without_bank(world), **rng_state(device))
            if writer:
                shared["league"], local["league"] = split_league(league)
                writer.write(shared, local, weights, name, final=final, budget=args.disk_budget)
            else:
                save(out/name, weights)
                save(out/"last.pt", dict(**shared, **local, league=league.state()))
                if args.keep_policies:
                    prune_policies(out, args.keep_policies, name)
        if rank() == 0 and args.milestone_every and decisions // args.milestone_every > milestone:
            milestone = decisions // args.milestone_every
            save(out/f"milestone-{millions}m.pt", weights)

    with ((out / "log.jsonl").open("a") if rank() == 0 else nullcontext(None)) as log:
        def log_rank_change(progress):
            nonlocal rank_change
            if rank_change and log:
                print(json.dumps(progress["rank_count"]), file=log, flush=True)
                rank_change = False

        while True:
            if master:
                progress = master.begin(world, league, device)
                decisions, update, entropy_steps = (progress[k] for k in ("decisions", "update", "entropy_steps"))
                if decisions >= args.steps:
                    if _helper is not None:
                        break
                    if ranks > 1:
                        master.local_save(progress["final"], world, league, device)
                        if rank() == 0:
                            # Training has ended. Include every already-started rollout in the final save.
                            folder = out/progress["final"]
                            deadline = time.monotonic()+1800
                            while not all((folder/f"rank-{r}.pt").exists() for r in range(ranks)):
                                if time.monotonic() > deadline:
                                    raise TimeoutError(f"Missing final rank checkpoint in {folder}")
                                time.sleep(.05)
                            progress = master.refresh(policy, league)
                    if rank() == 0:
                        decisions, frames, rounds, update, entropy_steps = (
                            progress[k] for k in ("decisions", "frames", "rounds", "update", "entropy_steps"))
                        log_rank_change(progress)
                        scheduled = async_snapshot_due(league, last_snapshot_check, update)
                        if (update > last_snapshot_check and update >= warmup_until
                                and (scheduled or league.pending is not None)):
                            master.snapshot(policy, league, progress, scheduled)
                        checkpoint(True, progress)
                        if ranks > 1:
                            print(json.dumps(dict(event="async_final", update=update, learner_decisions=decisions,
                                                  env_frames=frames, rounds=rounds, entropy_decay_steps=entropy_steps,
                                                  **async_log(progress))), file=log, flush=True)
                        if uploader:
                            uploader.maybe(out, final=True)
                    master.finish()
                    break
                if rank() == 0:
                    master.publish_ready()
            elif decisions >= args.steps:
                break
            sync(device)
            overrides = read_overrides(out, args, device)
            start = time.monotonic()
            prev = league.tally.clone()
            if league.wheel:
                wheel_before = league.wheel.worker_totals(args.wheel_workers)
            league.recent.mul_(args.pfsp_decay**(1/ranks) if master else args.pfsp_decay)
            teacher = {"ema": ema} if os.environ.get("KF_OUTCOME_CLEAN") == "1" else {}
            if teacher and _helper is not None:
                # Helpers only read rank 0's published EMA for clean outcome targets.
                latest = checkpoint_identity(out / "last.pt")
                if latest != ema_source:
                    saved = torch.load(out / "last.pt", map_location="cpu", weights_only=False, mmap=True)
                    ema.load_state_dict(saved["ema"])
                    ema_source = latest
                    del saved
            bootstrap, obs = collect(world, obs, policy, league, buf, args, **teacher)
            sync(device)
            collected = time.monotonic()
            if MEM_LOG:
                peak_rollout = torch.cuda.max_memory_allocated(device)
                print(f"mem rank {os.environ.get('RANK', 0)} update {update+1} rollout peak {peak_rollout/2**30:.2f} "
                      f"reserved {torch.cuda.memory_reserved(device)/2**30:.2f} GiB {collected-start:.1f} s", flush=True)
                torch.cuda.reset_peak_memory_stats(device)
            active = buf.live & buf.learner
            packed_counts = world_size() > 1 and os.environ.get("KF_BATCH_DENOMS") == "1"
            if world_size() == 1:
                gained = int(active.sum())
                entropy = float(masked_mean(buf.entropy, active))
            else:
                scalars = [active.sum().double(), torch.where(active, buf.entropy, 0.).sum().double()]
                if packed_counts:
                    scalars.append((buf.done & (buf.result[..., 0] >= 0)).sum())
                    scalars.extend((buf.result[..., 0] == i).sum() for i in range(4))
                    if league.wheel:
                        scalars.append((league.assigned == league.wheel_slot).sum())
                activity = reduced(torch.stack(scalars))
                gained = int(activity[0])
                entropy = float(activity[1]/activity[0].clamp_min(1))
            lr = args.lr * max(args.lr_floor, 1 - decisions / args.lr_steps)
            schedule_update = async_update(progress) if master else update
            if args.warmup_ramp and warmup_until <= schedule_update < warmup_until + args.warmup_ramp:
                lr *= min(1., (schedule_update - warmup_until + 1) / args.warmup_ramp)
            for group in optimizer.param_groups:
                group["lr"] = lr
            coef = args.entropy * max(args.entropy_min, 1 - entropy_steps / args.lr_steps)
            entropy_gain = gained if entropy >= args.entropy_floor else 0
            entropy_steps += entropy_gain
            warmup = warmup_mode if update < warmup_until else False
            with PHASES("targets"):
                data = targets(buf, bootstrap, args)
            additions = (fresh_moments(policy.norms) if master and (ranks > 1 or _helper is not None)
                         and getattr(policy, "norms", None)
                         else None)
            metrics, diagnostics = optimise(policy, ema, optimizer, scaler, buf, data, args, coef, warmup,
                                            functions=functions, phase=PHASES if PHASES.enabled else nullcontext,
                                            reducer=reducer, async_moments=additions)
            sync(device)
            trained = time.monotonic()
            if MEM_LOG:
                print(f"mem rank {os.environ.get('RANK', 0)} update {update+1} learn peak "
                      f"{torch.cuda.max_memory_allocated(device)/2**30:.2f} reserved "
                      f"{torch.cuda.memory_reserved(device)/2**30:.2f} GiB {trained-collected:.1f} s", flush=True)
                torch.cuda.reset_peak_memory_stats(device)
            if EMPTY_CACHE:
                torch.cuda.empty_cache()
            if CENSUS and (update + 1) % CENSUS == 0 and os.environ.get("RANK", "0") == "0":
                cuda_census(update + 1)
            update += 1
            decisions += gained
            frames += args.envs * world_size() * args.rollout
            if packed_counts:
                completed, *result_counts = map(int, activity[2:7].tolist())
            else:
                completed = int(reduced((buf.done & (buf.result[..., 0] >= 0)).sum()))
                result_counts = reduced(torch.stack([(buf.result[..., 0] == i).sum() for i in range(4)])).tolist()
            durations = reduced(torch.tensor([collected-start, trained-collected], device=device,
                                             dtype=torch.float64), dist.ReduceOp.MAX).tolist()
            rollout_s, update_s = durations
            rounds += completed
            rivals = {}
            league_delta = league.tally-prev
            cohort = {"by_start": start_statistics(buf, league)} if hasattr(buf, "trap_start") else {}
            if master:
                if os.environ.get("KF_ASYNC_TEST_DELAY_RANK") == str(rank()):
                    time.sleep(float(os.environ.get("KF_ASYNC_TEST_DELAY_SECONDS", "1")))
                progress = master.push(policy, league, league_delta, additions, gained, args.envs*args.rollout,
                                       completed, result_counts, entropy_gain, **cohort)
                decisions, frames, rounds, update, entropy_steps = (
                    progress[k] for k in ("decisions", "frames", "rounds", "update", "entropy_steps"))
                log_rank_change(progress)
                if _helper is not None:
                    report = league.curriculum.report(buf, collected - start) if league.curriculum else None
                    print(json.dumps(dict(**helper_info, pushes=master.helper_pushes, update=update,
                                          seconds=time.monotonic()-master.last_push, losses=metrics,
                                          staleness=master.staleness, weight=master.weight, trap_curriculum=report)),
                          file=helper_log, flush=True)
                    master.last_push = time.monotonic()
                    continue
                if diagnostics["ema_updated"] or ranks > 1:
                    update_ema(ema, policy, args.ema)
                    diagnostics["ema_updated"] = True
            delta = league_delta.tolist()
            cumulative = league.tally.tolist()
            league_rounds = sum(sum(counts) for counts in delta)
            for slot, rival in league.rivals.items():
                count = sum(delta[slot])
                rivals[rival.name] = dict(rounds=count, episode_share=count/max(1, completed),
                                          league_episode_share=count/max(1, league_rounds),
                                          results=delta[slot], lifetime_results=cumulative[slot])
            row = dict(update=update, learner_decisions=decisions, steps=args.steps, env_frames=frames, rounds=rounds,
                       rollout_decisions=gained, rollout_seconds=rollout_s, world_size=ranks,
                       total_envs=args.envs*ranks, results_seat0=result_counts,
                       update_seconds=update_s, rollout_decisions_s=gained/rollout_s,
                       update_decisions_s=gained/update_s,
                       update_sample_decisions_s=diagnostics["update_live_samples"]/update_s,
                       completed=completed, league_rounds=league_rounds,
                       selfplay_rounds=completed-league_rounds, rivals=rivals, losses=metrics, lr=lr,
                       rollout_entropy=entropy, entropy_coef=coef, entropy_decay_steps=entropy_steps,
                       critic_warmup=warmup, burn_in=burn_report, **diagnostics, **cohort)
            burn_report = None
            if league.curriculum:
                row["trap_curriculum"] = league.curriculum.report(buf, collected - start)
                if rank() != 0:
                    with (out / f"traps-rank-{rank()}.jsonl").open("a") as trap_log:
                        print(json.dumps(dict(update=update, **row["trap_curriculum"])), file=trap_log)
            if overrides:
                row["overrides"] = overrides
            if PHASES.enabled:
                row["phases"] = {k: round(v, 3) for k, v in PHASES.take().items()}
            if league.neon:
                neon_counts = reduced(torch.tensor([league.neon.desyncs, league.neon.n], device=device)).tolist()
                row["neon_desyncs"], row["neon_envs"] = neon_counts
                row["neon_workers"] = args.neon_workers
            if league.wheel:
                row["wheel_envs"] = int(activity[7] if packed_counts else reduced((league.assigned == league.wheel_slot).sum()))
                row["wheel_workers"] = args.wheel_workers
                worker_delta = league.wheel.worker_totals(args.wheel_workers) - wheel_before
                worker_counts = reduced(worker_delta.to(device)).cpu()
                row["wheel_decisions"] = worker_counts[:, 0].long().tolist()
                row["wheel_act_seconds"] = worker_counts[:, 1].tolist()
                row["wheel_service_seconds"] = worker_counts[:, 2].tolist()
            ready = update >= warmup_until
            scheduled = not league.order or (update-warmup_until) % args.snapshot_every == 0
            if master:
                row.update(async_log(progress))
                row["stale_pushes"] = master.staleness
                scheduled = async_snapshot_due(league, last_snapshot_check, update)
                last_snapshot_check = update
            if ready and (scheduled or league.draining is not None) and (not master or rank() == 0):
                if scheduled and league.pending is not None:
                    row["superseded_snapshot"] = league.pending[0]
                row["snapshot_taken"] = (master.snapshot(policy, league, progress, scheduled) if master
                                         else league.snapshot(policy, update, scheduled=scheduled))
                row["pending_snapshot"] = None if league.pending is None else league.pending[0]
            if log:
                print(json.dumps(row), file=log, flush=True)
                print(f"update {update}: {decisions:,} decisions, {rounds:,} rounds, "
                      f"{row['rollout_decisions_s']:.0f} rollout decisions/s", flush=True)
            if writer:
                writer.check()
            if master:
                if (rank() == 0 and decisions < args.steps and master.pending_save is None
                        and update//args.save_every > last_save//args.save_every):
                    checkpoint(False, progress)
                    last_save = update
            elif update % args.save_every == 0 or decisions >= args.steps:
                checkpoint(decisions >= args.steps)
            if uploader and (not master or decisions < args.steps):
                uploader.maybe(out, final=decisions >= args.steps)
    if uploader:
        uploader.close()
    if writer:
        writer.close()
        dist.barrier()


class SplitGroups:
    """Each actor owns half of all environment trajectories and feeds one learner."""

    def __init__(self):
        if world_size() != 4:
            raise ValueError("--actor-learner 2:2 requires four ranks")
        self.actor = rank() < 2
        self.source = rank() % 2
        # All ranks create the communicators in the same order.
        groups = [dist.new_group(ranks=ranks, timeout=timedelta(hours=2))
                  for ranks in ([0, 1], [2, 3], [0, 2], [1, 3])]
        self.role = groups[0 if self.actor else 1]
        self.pair = groups[2 + self.source]

    def metadata(self, obj, device):
        message = [obj]
        dist.broadcast_object_list(message, self.source, group=self.pair, device=device)
        return message[0]

    def tensors(self, tensors, source):
        size = 0
        for t in tensors:
            # In particular the final observation can contain expanded views.
            wire = t.contiguous()
            dist.broadcast(wire, source, group=self.pair)
            size += wire.numel() * wire.element_size()
        return size

    @torch.no_grad()
    def weights(self, policy):
        # Pack by native dtype. Preserve FP32 parameters, integer buffers and
        # FP64 running counts. Both actor copies are exact between rollouts.
        by_type = {}
        for v in inference_weights(policy.state_dict()).values():
            by_type.setdefault(v.dtype, []).append(v)
        size = 0
        for values in by_type.values():
            lengths = [v.numel() for v in values]
            flat = (values[0].new_empty((sum(lengths),)) if self.actor else
                    torch.cat([v.reshape(-1) for v in values]))
            size += self.tensors([flat], self.source + 2)
            if self.actor:
                torch._foreach_copy_(values, [p.view_as(v) for p, v in zip(flat.split(lengths), values, strict=True)])
        return size


def split_rank_file(out, state, source, device):
    # map_location moves tensor storages, but a pickled CUDA Generator also
    # constructs itself from a torch.device before restoring its RNG bytes.
    class Remap(pickle.Unpickler):
        def find_class(self, module, name):
            obj = super().find_class(module, name)
            if obj is torch.Generator:
                def generator(saved_device="cpu"):
                    return torch.Generator(device=device if torch.device(saved_device).type == "cuda" else saved_device)
                return generator
            if obj is torch.device:
                def map_device(*args):
                    original = torch.device(*args)
                    return device if original.type == "cuda" else original
                return map_device
            return obj

    class Reader:
        Unpickler = Remap
        load = staticmethod(pickle.load)

    return torch.load(out/state["generation"]/f"rank-{source}.pt", weights_only=False, pickle_module=Reader,
                      map_location={f"cuda:{i}": str(device) for i in range(4)})


def actor_league(shared, local, device):
    league = dict(shared)
    rivals = dict(league["rivals"])
    rivals.update(local["rivals"])
    for key in ("assigned", "caps", "seat"):
        league[key] = local[key]
    for key in ("recent", "tally"):
        league[key] = league[key].to(device)
    league["rivals"] = {slot: rivals[slot] for slot in league.pop("slot_order")}
    return league


def legacy_actor(out, state, groups, device):
    """Join old ranks i and i+2. All per-shard simulator generators stay intact."""
    first, second = [split_rank_file(out, state, i, device) for i in (rank(), rank()+2)]
    # Reuse the four old process RNGs for the two actors and two shuffles.
    learner_rng = {k: second[k].cpu() if second[k] is not None else None for k in ("cpu_rng", "cuda_rng")}
    groups.metadata(learner_rng, device)
    first["world"].extend(second["world"])
    left, right = first["league"], second["league"]
    for key in ("assigned", "caps", "seat"):
        left[key] = torch.cat([left[key], right[key]])
    for slot, local in left["rivals"].items():
        local["shards"] += right["rivals"][slot]["shards"]
    first["league"] = actor_league(state["league"], left, device)
    return first


def rng_state(device):
    return dict(cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(local, device):
    torch.set_rng_state(local["cpu_rng"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(local["cuda_rng"].cpu(), device)


class SplitBuffer:
    """Match the actor's observation contract once, then transfer only dynamic rows."""
    columns = ("action", "logp", "reward", "learner", "live", "died", "done", "result")

    def __init__(self, groups, obs, sim, args, device):
        self.groups = groups
        schema = None
        if groups.actor:
            schema = [(f.name, getattr(obs, f.name).shape[1:], getattr(obs, f.name).dtype)
                      for f in fields(obs) if f.name != "maze"]
        schema = groups.metadata(schema, device)
        self.names = [name for name, _, _ in schema]
        if groups.actor:
            from tkern import frame_enabled
            planes = (obs.bank_planes if isinstance(obs, BankObservation) else
                      sim.bank.observation_planes(obs.pub.dtype, native=frame_enabled(sim)))
        shape, dtype = groups.metadata((planes.shape, planes.dtype) if groups.actor else None, device)
        if not groups.actor:
            planes = torch.empty(shape, dtype=dtype, device=device)
            tail = {k: torch.empty((args.envs, *dims), dtype=dt, device=device) for k, dims, dt in schema}
            obs = BankObservation(**tail, maze=planes)
        groups.tensors([planes], groups.source)
        self.buf = Rollout(obs, args.rollout, len(planes), immutable_planes=planes)
        if hasattr(self.buf, "both_dead"):
            self.columns += ("both_dead",)
        if hasattr(self.buf, "rival_slot"):
            self.columns += ("rival_slot", "win_rate", "tail_slot", "tail_rate")
        self.tail = obs

    def exchange(self, tail):
        g = self.groups
        if g.actor:
            self.tail = tail
        return g.tensors([*self.buf.inputs.values(), *(getattr(self.buf, k) for k in self.columns),
                          *(getattr(self.tail, k) for k in self.names)], g.source)


@torch.no_grad()
def current_bootstrap(policy, buf, tail, args, ema=None):
    policy.eval()
    cache = MazeCache(capacity=args.envs)
    values = buf.value.flatten(0, 1)
    with autocast(args, values.device):
        for start in range(0, len(values), args.forward_batch):
            part = slice(start, start+args.forward_batch)
            _, value = policy.act(buf.obs(part), cache)
            if hasattr(policy, "opponent_critic"):
                value = policy.opponent_critic(value, buf.rival_slot.flatten()[part], buf.win_rate.flatten()[part])
            values[part].copy_(value)
    return tail_bootstrap(policy, ema, buf, tail, args, cache)


def split_rollout(world, obs, policy, league, buf, args, version):
    started = time.monotonic()
    before = league.tally.clone()
    if league.wheel:
        workers = league.wheel.worker_totals(args.wheel_workers)
    league.recent.mul_(args.pfsp_decay)
    obs, cache = collect_frames(world, obs, policy, league, buf, args)
    del cache
    active = buf.live & buf.learner
    counts = reduced(torch.stack([active.sum().double(), torch.where(active, buf.entropy, 0.).sum().double(),
                                  *((buf.result[..., 0] == i).sum() for i in range(4))])).tolist()
    gained, entropy_sum, *results = counts
    results = list(map(int, results))
    completed = sum(results)
    deltas = (league.tally - before).tolist()
    lifetime = league.tally.tolist()
    league_rounds = sum(map(sum, deltas))
    rivals = {}
    for slot, rival in league.rivals.items():
        count = sum(deltas[slot])
        rivals[rival.name] = dict(rounds=count, results=deltas[slot], lifetime_results=lifetime[slot],
                                  episode_share=count/max(1, completed), league_episode_share=count/max(1, league_rounds))
    row = dict(behavior_update=version, rollout_decisions=int(gained), rollout_entropy=entropy_sum/max(1, gained),
               completed=completed, results_seat0=results, rivals=rivals, league_rounds=league_rounds,
               selfplay_rounds=completed-league_rounds)
    if league.neon:
        row["neon_desyncs"], row["neon_envs"] = reduced(buf.action.new_tensor([league.neon.desyncs, league.neon.n])).tolist()
        row["neon_workers"] = args.neon_workers
    if league.wheel:
        row["wheel_envs"] = int(reduced((league.assigned == league.wheel_slot).sum()))
        row["wheel_workers"] = args.wheel_workers
        delta = reduced((league.wheel.worker_totals(args.wheel_workers)-workers).to(buf.action.device)).cpu()
        row["wheel_decisions"], row["wheel_act_seconds"], row["wheel_service_seconds"] = (
            delta[:, 0].long().tolist(), delta[:, 1].tolist(), delta[:, 2].tolist())
    sync(buf.action.device)
    row["rollout_seconds"] = float(reduced(torch.tensor(time.monotonic()-started, device=buf.action.device),
                                           dist.ReduceOp.MAX))
    return obs, row


def split_snapshot(league, policy, version, warmup_until):
    scheduled = not league.order or (version-warmup_until) % league.args.snapshot_every == 0
    result = {}
    if version >= warmup_until and (scheduled or league.draining is not None):
        if scheduled and league.pending is not None:
            result["superseded_snapshot"] = league.pending[0]
        result["snapshot_taken"] = league.snapshot(policy, version, scheduled=scheduled)
        result["pending_snapshot"] = None if league.pending is None else league.pending[0]
    return result


def stage_actor(world, league, policy, version, device):
    # Save the frontier after buffer k, before prefetch mutates the live world.
    # A resumed actor will regenerate k+1 with these exact behavior weights.
    start = time.monotonic()
    shared, local = split_league(league)
    image = ram_image(dict(world=world_without_bank(world), league=local, **rng_state(device)))
    common = (ram_image(dict(league=shared, behavior_policy=policy.state_dict(), behavior_update=version))
              if rank() == 0 else b"")
    return image, common, time.monotonic()-start


def train_split(base, state, resources, out, device):
    groups = SplitGroups()
    actor = groups.actor
    args = copy.copy(base)
    args.envs *= 2
    args.minibatch *= 2
    args.stats_rows *= 2
    digest = bank_digest(args)
    native = state is not None and state["args"].get("actor_learner") == "2:2"
    if state is not None and state["bank_sha256"] != digest:
        raise ValueError("Resume requires the original maze-bank contents and row order")
    if state is not None and not native and (state["args"].get("neon_workers") or state["args"].get("wheel_workers")):
        raise ValueError("Legacy CPU worker tapes use rank-local lane numbers. Migration supports T0.3's GPU league.")
    local = {}
    if state is not None:
        if rank() == 2:
            prune_generations(out, state["generation"], state["policy_file"])
        if native:
            local = split_rank_file(out, state, rank(), device)
            if actor:
                frozen = torch.load(out/state["generation"]/"actors.pt", weights_only=False,
                                    map_location="cpu", mmap=True)
                if frozen["behavior_update"] != state["update"]-1:
                    raise ValueError("Actor and learner checkpoint versions are inconsistent")
                local["behavior_policy"] = frozen["behavior_policy"]
                local["league"] = actor_league(frozen["league"], local["league"], device)
                del frozen
        elif actor:
            local = legacy_actor(out, state, groups, device)
        else:
            local = groups.metadata(None, device)

    world = obs = bank = league = None
    if actor:
        if state is None:
            world = new_world(args, device)
            bank = world[0][0].bank
        else:
            world = local.pop("world")
            bank = load_bank(args, device)
            for sim, feat in world:
                sim.bank = bank
                sim.device = device
                if hasattr(feat, "sim"):
                    feat.sim = sim
            if sum(sim.n for sim, _ in world) != args.envs:
                raise ValueError("Actor checkpoint environment count differs from --envs")

    init = None
    if state is not None:
        policy = model_from(state, device)
    elif args.qat_from and not actor:
        policy = prepare_qat(checkpoint_ema(args.qat_from, device))
        args.net = next((k for k, cfg in PRESETS.items() if cfg == policy.config), args.net)
    else:
        with role_collectives(groups.role):
            policy, init = initial_policy(args, device, world)
    broadcast_model(policy)
    if native and actor:
        policy.load_state_dict(local.pop("behavior_policy"))
    decisions = int((state or init or {}).get("decisions", 0))
    entropy_steps = (state or init or {}).get("entropy_decay_steps", 0)
    frames, rounds, update = ((state or {}).get(k, 0) for k in ("frames", "rounds", "update"))
    if state is not None:
        warmup_until, warmup_mode = state["warmup_until"], state.get("warmup_mode", "critic")
    elif init is not None:
        warmup_until, warmup_mode = args.init_warmup, "heads"
    else:
        warmup_until, warmup_mode = args.critic_warmup, "critic"
    version = update - int(native)
    burn_report = None
    if actor:
        with role_collectives(groups.role):
            league = League(args, policy, device, local.pop("league", None), seed_snapshot=False, world=world)
            for rival in (league.neon, league.wheel):
                if rival:
                    resources.callback(rival.close)
            obs = observe(world)
            if state is None:
                obs, burn_report = burn_in(world, obs, policy, league, args,
                                           keep_stats=bool(args.init_from or args.qat_from))
    if state is None:
        # Includes the actors' merged initial input moments.
        broadcast_model(policy)
    if not actor:
        ema = copy.deepcopy(policy).eval().requires_grad_(False)
        if (state or init or {}).get("ema") is not None:
            ema.load_state_dict((state or init)["ema"])
        with role_collectives(groups.role):
            optimizer, scaler, reducer, functions = learner_setup(policy, args, state, device)
        if state and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
    if state is not None:
        restore_rng(local, device)
        state.clear()
    del local, state, init
    channel = SplitBuffer(groups, obs, world[0][0] if actor else None, args, device)
    buf = channel.buf
    writer = DistributedSave(out, device, primary_rank=2)
    resources.callback(writer.close)
    uploader = Uploader(args) if rank() == 2 and args.hf_repo else None
    if uploader:
        resources.callback(uploader.close)
    milestone = decisions // args.milestone_every if args.milestone_every else 0
    log = resources.enter_context((out/"log.jsonl").open("a")) if rank() == 2 else None
    current = None
    last_update = time.monotonic()
    while decisions < args.steps:
        overrides = read_overrides(out, args, device)
        training = current is not None
        drain = training and decisions+current["rollout_decisions"] >= args.steps
        saving = training and (drain or (update+1) % args.save_every == 0)
        upcoming = None
        if training:
            gained = current["rollout_decisions"]
            lr = args.lr * max(args.lr_floor, 1-decisions/args.lr_steps)
            if args.warmup_ramp and warmup_until <= update < warmup_until+args.warmup_ramp:
                lr *= (update-warmup_until+1)/args.warmup_ramp
            coef = args.entropy * max(args.entropy_min, 1-entropy_steps/args.lr_steps)
            warmup = warmup_mode if update < warmup_until else False
        sync(device)
        dist.barrier()
        started = time.monotonic()
        local_image, actor_image, staging = None, b"", 0.
        if saving and actor:
            local_image, actor_image, staging = stage_actor(world, league, policy, version, device)
        with role_collectives(groups.role):
            if actor and not drain:
                obs, upcoming = split_rollout(world, obs, policy, league, buf, args, version)
                if PHASES.enabled:
                    upcoming["rollout_phases"] = PHASES.take()
                if burn_report is not None:
                    upcoming["burn_in"] = burn_report
                    burn_report = None
            if not actor and training:
                for group in optimizer.param_groups:
                    group["lr"] = lr
                with PHASES("targets"):
                    teacher = {"ema": ema} if os.environ.get("KF_OUTCOME_CLEAN") == "1" else {}
                    bootstrap = current_bootstrap(policy, buf, channel.tail, args, **teacher)
                    data = targets(buf, bootstrap, args)
                metrics, diagnostics = optimise(policy, ema, optimizer, scaler, buf, data, args, coef, warmup,
                                                functions=functions, phase=PHASES if PHASES.enabled else nullcontext,
                                                reducer=reducer)
                del data, bootstrap
        sync(device)
        ready = time.monotonic()
        dist.barrier()
        exchanged = time.monotonic()
        wait = exchanged-ready
        if training:
            if current["rollout_entropy"] >= args.entropy_floor:
                entropy_steps += gained
            decisions += gained
            frames += args.envs * 2 * args.rollout
            rounds += current["completed"]
            update += 1
        wire_bytes = 0
        if not drain:
            wire_bytes = channel.exchange(obs)
            if version != update:
                wire_bytes += groups.weights(policy)
            sync(device)
        elapsed = time.monotonic()-exchanged
        times = reduced(torch.tensor([wait if actor else 0., 0. if actor else wait,
                                      ready-started if not actor and training else 0., elapsed if not drain else 0.],
                                     dtype=torch.float64, device=device), dist.ReduceOp.MAX).tolist()
        if not drain:
            if actor and version != update:
                with role_collectives(groups.role):
                    upcoming.update(split_snapshot(league, policy, update, warmup_until))
            version = update
            message = [upcoming if rank() == 0 else None]
            dist.broadcast_object_list(message, 0, device=device)
            upcoming = message[0]
            # Per trained buffer, count its inbound transfer exactly once. Two
            # disjoint links carry identical numbers of bytes, one receiver each.
            upcoming.update(transfer_seconds=times[3], transfer_bytes=2*wire_bytes)
            if not training:
                upcoming.update(fill_actor_wait_seconds=times[0], fill_learner_wait_seconds=times[1])
        if training and log:
            learn_s = times[2]
            now = time.monotonic()
            row = dict(**current, update=update, learner_decisions=decisions, steps=args.steps, env_frames=frames,
                       rounds=rounds, world_size=4, total_envs=2*args.envs, update_seconds=learn_s,
                       learning_seconds=learn_s, actor_wait_seconds=times[0], learner_wait_seconds=times[1],
                       pipeline_seconds=now-last_update,
                       staleness=update-1-current["behavior_update"], pipeline_drain=drain,
                       rollout_decisions_s=gained/current["rollout_seconds"], update_decisions_s=gained/learn_s,
                       update_sample_decisions_s=diagnostics["update_live_samples"]/learn_s,
                       losses=metrics, lr=lr, entropy_coef=coef, entropy_decay_steps=entropy_steps,
                       critic_warmup=warmup, **diagnostics)
            if overrides:
                row["overrides"] = overrides
            if PHASES.enabled:
                row["phases"] = PHASES.take()
            print(json.dumps(row), file=log, flush=True)
            print(f"update {update}: {decisions:,} decisions, {learn_s:.2f}s learning", flush=True)
            last_update = now
        writer.check()
        if saving:
            local = local_image if actor else rng_state(device)
            shared = weights = None
            millions = f"{decisions//1000000}.{decisions%1000000:06d}".rstrip("0").rstrip(".")
            if rank() == 2:
                weights = dict(**payload(policy), ema=ema.state_dict(), decisions=decisions,
                               entropy_decay_steps=entropy_steps)
                # Persist CLI sizes in their original four-rank units.
                saved_args = dict(vars(args), envs=base.envs, minibatch=base.minibatch, stats_rows=base.stats_rows)
                shared = dict(**weights, bank_sha256=digest, args=saved_args, optimizer=optimizer.state_dict(),
                              scaler=scaler.state_dict(), frames=frames, rounds=rounds, update=update,
                              warmup_until=warmup_until, warmup_mode=warmup_mode)
                shared["policy"] = policy.state_dict()
            writer.write(shared, local, weights, f"policy-{millions}m.pt", final=decisions >= args.steps,
                         budget=args.disk_budget, actor_image=actor_image, prestage_seconds=staging)
            if rank() == 2 and args.milestone_every and decisions // args.milestone_every > milestone:
                milestone = decisions // args.milestone_every
                save(out/f"milestone-{millions}m.pt", weights)
            del local, local_image, actor_image, shared, weights
        if uploader and training:
            uploader.maybe(out, final=decisions >= args.steps)
        current = upcoming
    writer.close()
    dist.barrier()


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
