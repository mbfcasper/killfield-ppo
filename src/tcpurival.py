"""Run Neon 3 on CPU alongside a TensorSim. One outstanding frame per pool.

begin() binds arbitrary sim IDs to one Neon seat each (two pools can share a sim).
Apply its returned records, then request(sim) for opening actions. After each step,
end or begin any terminal rows before request(sim). Compute learner features/actions
while the workers run. collect() returns torch.long actions on sim.device, aligned
with pool.env_ids. Apply them unchanged, including on the first frame.

On desync, discard the affected episode. Its action is neutral and its ID stays in
desynced_env_ids until end/begin. On worker failure the pool closes and raises
NeonWorkerError. Resume with a new pool and new first rounds.
"""
import heapq
import json
import operator
import os
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
import struct
import subprocess

import numpy as np
import torch

from tsim import SLOTS, maze_scale


# Little endian, per slot: command/seat/previous mask/padding, seed, 30 floats.
# Floats: two (x,y,rotation,alive), count, frozen, ten creation-ordered (x,y).
_ROW = np.dtype([("command", "u1"), ("seat", "u1"), ("mask", "u1"), ("pad", "u1"),
                 ("seed", "<u4"), ("state", "<f4", (30,))])
_TIMES = struct.Struct("<Idd")
_READY = b"NEONv1\r\n"


def worker_share(total, world_size, rank):
    """Split the machine-wide process budget, including totals smaller than N."""
    if total < 0 or not 0 <= rank < world_size:
        raise ValueError("invalid Neon worker split")
    per_rank, extra = divmod(total, world_size)
    return per_rank + int(rank < extra)


class NeonWorkerError(RuntimeError):
    """The pool lost a worker or its protocol stream."""


def apply_starts(sim, env_ids, records, maze_ids):
    """maze_ids indexes sim.bank in records' order (e.g. the rows of the same JSONL)."""
    env = torch.as_tensor(env_ids, device=sim.device, dtype=torch.long)
    if len(records) != len(env) or len(maze_ids) != len(env):
        raise ValueError("one maze ID and first-round record required per environment")
    if not len(env):
        return
    cells, headings = [], []
    for record in records:
        scale = maze_scale(record["w"], record["h"])
        cells.append([[int(x // scale), int(y // scale)] for x, y, _ in record["tanks"]])
        headings.append([rot for _, _, rot in record["tanks"]])
    sim.set_maze(env, torch.as_tensor(maze_ids, device=sim.device, dtype=torch.long))
    sim.set_round(env, torch.tensor(cells, device=sim.device),
                  torch.tensor(headings, device=sim.device, dtype=sim.dtype))


class NeonPool:
    def __init__(self, unpacked_dir, workers, envs_per_worker, *, mazes=None, timeout=60.0, kinds=None):
        """mazes defaults to mazes50k.jsonl beside the unpacked directory. kinds: the Neon policies the workers
        host, assigned round-robin (default: KF_NEON_KINDS, comma-separated, else neon3 only)."""
        kinds = kinds or [k for k in os.environ.get("KF_NEON_KINDS", "neon3").split(",") if k]
        if not kinds or any(k not in ("neon3", "neon3_agg") for k in kinds):
            raise ValueError(f"unsupported Neon kinds {kinds}")
        self.kinds = [kinds[i % len(kinds)] for i in range(operator.index(workers))]
        self.workers, self.width = operator.index(workers), operator.index(envs_per_worker)
        if min(self.workers, self.width, timeout) <= 0 or SLOTS != 10:
            raise ValueError("positive pool dimensions and timeout, and ten bullet slots required")
        self.timeout = timeout
        root = Path(unpacked_dir).resolve()
        path = Path(mazes) if mazes is not None else root.parent / "mazes50k.jsonl"
        self._records = {}
        self.maze_ids = {}  # seed -> row in the supplied dump
        with path.open() as lines:
            for i, line in enumerate(lines):
                record = json.loads(line)
                seed = record["seed"]
                if seed in self._records:
                    raise ValueError(f"duplicate engine seed {seed} in {path}")
                self._records[seed] = record
                self.maze_ids[seed] = i

        capacity = self.workers * self.width
        self._free = list(range(capacity))
        self._slots = {}
        self._fresh = np.zeros(capacity, dtype=bool)
        self._seeds = np.zeros(capacity, dtype=np.uint32)
        self._seats = np.zeros(capacity, dtype=np.uint8)
        self._masks = np.zeros(capacity, dtype=np.uint8)
        self._quarantined = np.zeros(capacity, dtype=bool)
        self.desynced_env_ids = set()
        self.desyncs = 0
        self.decisions = np.zeros(self.workers, dtype=np.int64)
        self.act_seconds = np.zeros(self.workers)
        self.service_seconds = np.zeros(self.workers)
        self._index = None
        self._pending = None
        self._closed = False
        self._threads = ThreadPoolExecutor(max_workers=self.workers)
        self._procs = []
        worker = Path(__file__).with_name("neon_pool.mjs")
        try:
            for i in range(self.workers):
                self._procs.append(subprocess.Popen(
                    ["node", str(worker), str(root), str(self.width), self.kinds[i]],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            ready = [self._threads.submit(self._exchange, p, None, len(_READY)) for p in self._procs]
            if any(reply != _READY for reply in self._responses(ready)):
                raise NeonWorkerError("invalid Neon worker greeting")
        except BaseException:
            self.close()
            raise

    @property
    def env_ids(self):
        """Active IDs in collect() order. Partial begin() preserves existing positions."""
        return tuple(self._slots)

    def _available(self):
        if self._closed:
            raise NeonWorkerError("pool is closed")
        if self._pending is not None:
            raise RuntimeError("collect the outstanding request first")

    def begin(self, env_ids, seeds, seats):
        self._available()
        ids, seeds, seats = (tuple(map(operator.index, x)) for x in (env_ids, seeds, seats))
        if len(ids) != len(seeds) or len(ids) != len(seats) or len(set(ids)) != len(ids):
            raise ValueError("expected equal length lists with unique environment IDs")
        if any(e < 0 for e in ids) or any(s not in (0, 1) for s in seats):
            raise ValueError("invalid environment ID or seat")
        if len(set(ids).difference(self._slots)) > len(self._free):
            raise ValueError("pool capacity exceeded")
        if any(s < 0 or s >= 2**32 for s in seeds):
            raise ValueError("expected uint32 engine seeds")
        records = [self._records[s] for s in seeds]  # validate before changing any bindings
        for env, seed, seat in zip(ids, seeds, seats):
            if env not in self._slots:
                self._slots[env] = heapq.heappop(self._free)
                self._index = None
            slot = self._slots[env]
            self._fresh[slot] = True
            self._seeds[slot], self._seats[slot], self._masks[slot] = seed, seat, 0
            self._quarantined[slot] = False
            self.desynced_env_ids.discard(env)
        return records

    def end(self, env_ids):
        """Release finished rows, leaving their worker slots idle until reused."""
        self._available()
        ids = tuple(map(operator.index, env_ids))
        if len(set(ids)) != len(ids) or any(e not in self._slots for e in ids):
            raise ValueError("expected distinct active environment IDs")
        for env in ids:
            heapq.heappush(self._free, self._slots.pop(env))
            self.desynced_env_ids.discard(env)
        if ids:
            self._index = None

    @staticmethod
    def _exchange(proc, frame, size):
        if frame is not None:
            proc.stdin.write(frame)
            proc.stdin.flush()
        data = proc.stdout.read(size)
        if len(data) != size:
            raise EOFError(f"{len(data)} of {size} bytes, exit code {proc.poll()}")
        return data

    def _responses(self, futures):
        done, _ = wait(futures, timeout=self.timeout, return_when=FIRST_EXCEPTION)
        for i, future in enumerate(futures):
            if future in done and future.exception() is not None:
                raise NeonWorkerError(f"Neon worker {i} failed: {future.exception()}") from future.exception()
        if len(done) != len(futures):
            slow = [i for i, f in enumerate(futures) if f not in done]
            raise NeonWorkerError(f"Neon worker timeout after {self.timeout}s: {slow}")
        return [f.result() for f in futures]

    @torch.no_grad()
    def request(self, sim):
        self._available()
        if self._index is None or self._index.device != sim.device:
            self._index = torch.tensor(self.env_ids, device=sim.device, dtype=torch.long)
            self._active = np.fromiter(self._slots.values(), dtype=np.intp)
            self._env_array = np.fromiter(self._slots, dtype=np.intp)
        if self._env_array.max(initial=-1) >= sim.n:
            raise ValueError("environment ID outside TensorSim")
        env, slots = self._index, self._active
        # Consecutive logical slots go to different workers, including small batches.
        workers, rows = slots % self.workers, slots // self.workers
        frame = np.zeros((self.workers, self.width), dtype=_ROW)
        command = np.where(self._fresh[slots], 1, np.where(self._quarantined[slots], 0, 2))
        frame["command"][workers, rows] = command
        frame["seat"][workers, rows] = self._seats[slots]
        frame["seed"][workers, rows] = self._seeds[slots]
        frame["mask"][workers, rows] = self._masks[slots]
        if np.any(command == 2):
            # Gather the rival rows only. Slot reuse breaks storage order, so sort by
            # creation ID before packing. The render buffer that Neon sees is float32.
            tanks = torch.stack([v[env] for v in (sim.tx, sim.ty, sim.trot, sim.alive)], -1)
            active, ids = sim.b_active[env], sim.b_id[env]
            order = ids.masked_fill(~active, torch.iinfo(ids.dtype).max).argsort(1)
            bullets = torch.stack([v[env].gather(1, order) for v in (sim.bx, sim.by)], -1)
            state = torch.cat((tanks.flatten(1), active.sum(1, keepdim=True),
                               sim.frozen[env, None], bullets.flatten(1)), 1)
            frame["state"][workers, rows] = state.float().cpu().numpy()  # single D2H
        self._fresh[slots] = False
        self._pending = [self._threads.submit(self._exchange, proc, memoryview(frame[i]).cast("B"),
                                              _TIMES.size + 3 * self.width)
                         for i, proc in enumerate(self._procs)]

    def collect(self):
        if self._pending is None:
            raise RuntimeError("request a frame before collect")
        try:
            replies = self._responses(self._pending)
        except BaseException:
            self.close()
            raise
        self._pending = None
        batch = np.empty((self.workers, self.width, 3), dtype=np.uint8)
        for i, reply in enumerate(replies):
            decisions, act, service = _TIMES.unpack_from(reply)
            self.decisions[i] += decisions
            self.act_seconds[i] += act
            self.service_seconds[i] += service
            batch[i] = np.frombuffer(reply, dtype=np.uint8, offset=_TIMES.size).reshape(-1, 3)
        slots = self._active
        masks, actions, status = batch[slots % self.workers, slots // self.workers].T
        self._masks[slots] = masks
        bad = status != 0
        if bad.any():
            self._quarantined[slots[bad]] = True
            self.desynced_env_ids.update(self._env_array[bad].tolist())
            self.desyncs += int(bad.sum())
        return torch.as_tensor(actions.astype(np.int64), device=self._index.device)

    def close(self):
        if self._closed:
            return
        self._closed = True
        # Kill before joining I/O threads: a stopped worker can block a pipe writer.
        for p in self._procs:
            if p.poll() is None:
                p.kill()
        self._threads.shutdown(wait=True)
        for p in self._procs:
            p.wait()
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass  # A failed flush may still have buffered bytes at teardown.
            p.stdout.close()
        self._pending = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
