"""Asynchronous WheelBot CPU workers. collect() returns rows in env_ids order.

begin(ids, seats) creates new bots at the next request. request(sim) accepts one
TensorSim or consecutive shards on one device. After collect(), actuate() applies
fire/snap and returns the executed no-fire buttons for the bound seats. It keeps
shot acknowledgments on device until the next public-state transfer.
"""
import heapq
import operator
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
import struct
import subprocess

import numpy as np
import torch

from tsim import SLOTS

_U32 = struct.Struct("<I")
_TIMES = struct.Struct("<Idd")
_ROW = np.dtype([("id", "<u4"), ("seat", "u1"), ("fresh", "u1"), ("shot", "u1"),
                 ("pad", "u1"), ("state", "<f4", (31,))])
_REPLY = np.dtype([("fire", "u1"), ("action", "u1"), ("pad", "<u2"), ("rotation", "<f4")])


class WheelPool:
    def __init__(self, directory, workers, envs_per_worker, *, timeout=120):
        self.workers, self.width = operator.index(workers), operator.index(envs_per_worker)
        if min(self.workers, self.width, timeout) <= 0 or SLOTS != 10:
            raise ValueError("positive worker dimensions and ten bullet slots required")
        self.timeout = timeout
        self._free = list(range(workers*self.width))
        self._slots, self._seats, self._fresh = {}, {}, set()
        self._pending = self._cached = self._route = None
        self._shots = {}
        self.decisions = np.zeros(workers, np.int64)
        self.act_seconds = np.zeros(workers)
        self.service_seconds = np.zeros(workers)
        self._threads = ThreadPoolExecutor(workers)
        self._procs = []
        try:
            for _ in range(workers):
                self._procs.append(subprocess.Popen(
                    ["node", str(Path(__file__).with_name("wheel_pool.mjs")), str(directory), str(self.width)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            ready = self._wait([self._threads.submit(p.stdout.read, 8) for p in self._procs])
            if any(s != b"WHEEL1\r\n" for s in ready):
                raise RuntimeError("invalid wheel worker greeting")
        except BaseException:
            self.close()
            raise

    @property
    def env_ids(self):
        return tuple(sorted(self._slots))

    def _idle(self):
        if self._pending is not None or self._cached is not None:
            raise RuntimeError("collect the outstanding wheel request first")

    def begin(self, env_ids, seats):
        self._idle()
        ids, seats = (tuple(map(operator.index, seq)) for seq in (env_ids, seats))
        if len(set(ids)) != len(ids) or len(ids) != len(seats) or any(e < 0 for e in ids):
            raise ValueError("expected distinct nonnegative IDs and one seat per ID")
        if any(s not in (0, 1) for s in seats) or len(set(ids)-self._slots.keys()) > len(self._free):
            raise ValueError("invalid seat or wheel capacity exceeded")
        for e, s in zip(ids, seats):
            if e not in self._slots:
                self._slots[e] = heapq.heappop(self._free)
            self._seats[e] = s
        self._fresh.update(ids)
        self._route = None

    def end(self, ids):
        self._idle()
        for e in ids:
            heapq.heappush(self._free, self._slots.pop(e))
            del self._seats[e]
            self._fresh.discard(e)
        self._route = None

    @staticmethod
    def _exchange(proc, payload):
        proc.stdin.write(_U32.pack(len(payload)))
        proc.stdin.write(payload)
        proc.stdin.flush()
        header = proc.stdout.read(4)
        if len(header) != 4:
            raise EOFError("wheel worker closed its pipe")
        size, = _U32.unpack(header)
        result = proc.stdout.read(size)
        if size != len(result):
            raise EOFError("incomplete wheel worker reply")
        return result

    def _send(self, packets):
        return [self._threads.submit(self._exchange, p, data) for p, data in zip(self._procs, packets)]

    def _wait(self, futures):
        done, _ = wait(futures, timeout=self.timeout, return_when=FIRST_EXCEPTION)
        try:
            for future in done:
                future.result()
            if len(done) != len(futures):
                raise TimeoutError("wheel worker timed out")
            return [f.result() for f in futures]
        except BaseException:
            self.close()
            raise

    def _bind(self, sims):
        ids = np.asarray(self.env_ids, dtype=np.int64)
        self._route = []
        start = 0
        for sim in sims:
            lo, hi = ids.searchsorted([start, start+sim.n])
            group = ids[lo:hi]
            if len(group):
                env = torch.as_tensor(group-start, device=sim.device)
                seat = torch.tensor([self._seats[e] for e in group], device=sim.device)
                self._route.append((sim, slice(lo, hi), env, seat))
            start += sim.n
        if ids.max(initial=-1) >= start:
            raise ValueError("wheel lane outside sim")
        slots = np.array([self._slots[e] for e in ids], dtype=np.int64)
        self._by_worker = [np.flatnonzero(slots % self.workers == i) for i in range(self.workers)]
        self._row = np.zeros(len(ids), dtype=_ROW)
        self._row["id"] = slots // self.workers
        self._row["seat"] = [self._seats[e] for e in ids]
        self._ids = ids
        self._device = sims[0].device

    @staticmethod
    def _geometry(sim, env):
        scalars = torch.stack((sim.mw[env], sim.mh[env], sim.scale[env], sim.half_t[env]), 1)
        lines = scalars.new_tensor([sim.gx.size(1), sim.gy.size(1)]).expand(len(env), 2)
        return torch.cat((scalars, lines, sim.gx[env], sim.gy[env], sim.hw[env].flatten(1),
                          sim.vw[env].flatten(1)), 1)

    @torch.no_grad()
    def request(self, sim):
        self._idle()
        sims = tuple(sim) if isinstance(sim, (list, tuple)) else (sim,)
        if self._route is None or self._sims != sims:
            self._sims = sims
            self._bind(sims)
        states, new_maps, fresh_rows = [], [], []
        row = self._row
        row["fresh"] = 0
        for shard, part, env, seat in self._route:
            active, ids = shard.b_active[env], shard.b_id[env]
            order = ids.masked_fill(~active, torch.iinfo(ids.dtype).max).argsort(1)
            tanks = torch.stack([x[env] for x in (shard.tx, shard.ty, shard.trot, shard.alive)], -1)
            bullets = torch.stack([x[env].gather(1, order) for x in (shard.bx, shard.by)], -1)
            shot = self._shots.get(shard)
            shot = torch.zeros_like(seat) if shot is None else shot[env]
            states.append(torch.cat((tanks.flatten(1), active.sum(1, keepdim=True), shard.frozen[env,None],
                                     shard.frame[env,None], bullets.flatten(1), shot[:,None]), 1).flatten())
            if self._fresh:
                fresh = np.flatnonzero(np.isin(self._ids[part], list(self._fresh)))
                if len(fresh):
                    fresh_rows.extend(fresh + part.start)
                    new_maps.append(self._geometry(shard, env[torch.as_tensor(fresh, device=env.device)]))
        maps = {}
        if states:
            # One device-to-host copy per frame, even when several shards reset.
            data = torch.cat(states + [x.flatten() for x in new_maps]).float().cpu().numpy()
            live = data[:32*len(row)].reshape(-1, 32)
            row["state"] = live[:, :31]
            row["shot"] = live[:, 31]
            if fresh_rows:
                row["fresh"][fresh_rows] = 1
                geom = data[32*len(row):].reshape(len(fresh_rows), -1).astype("<f4", copy=False)
                maps = dict(zip(fresh_rows, geom))
        packets = []
        for indices in self._by_worker:
            parts = [b"\x01", _U32.pack(len(indices)), row[indices].tobytes()]
            if maps:
                for i in indices[row["fresh"][indices] != 0]:
                    parts.extend((_U32.pack(len(maps[i])), maps[i].tobytes()))
            packets.append(b"".join(parts))
        self._fresh.clear()
        self._pending = self._send(packets)

    def collect(self):
        if self._cached is not None:
            replies, self._cached = self._cached, None
        elif self._pending is not None:
            replies = self._wait(self._pending)
            self._pending = None
        else:
            raise RuntimeError("request a wheel frame before collect")
        result = np.empty(len(self._row), dtype=_REPLY)
        for i, (indices, reply) in enumerate(zip(self._by_worker, replies)):
            n, act, service = _TIMES.unpack_from(reply)
            if n != len(indices):
                raise RuntimeError("wheel reply count mismatch")
            self.decisions[i] += n
            self.act_seconds[i] += act
            self.service_seconds[i] += service
            result[indices] = np.frombuffer(reply, dtype=_REPLY, offset=_TIMES.size)
        return tuple(torch.from_numpy(result[name].astype(dtype)).to(self._device)
                     for name, dtype in (("fire", bool), ("rotation", np.float32), ("action", np.int64)))

    @torch.no_grad()
    def actuate(self, commands):
        """Apply pre_step before sim.step, acknowledge actual shots on the next request."""
        fire, rotation, fallback = commands
        executed = fallback.clone()
        for sim, part, env, seat in self._route:
            taps = torch.zeros_like(sim.alive)
            heading = torch.full_like(sim.trot, float("nan"))
            taps[env, seat] = fire[part]
            heading[env, seat] = rotation[part].to(heading.dtype)
            before = sim.fired[env, seat]
            snapped = sim.pre_step(taps, heading)[env, seat]
            shot = self._shots.get(sim)
            if shot is None:
                shot = self._shots[sim] = torch.zeros_like(sim.frozen)
            shot[env] = sim.fired[env, seat] > before
            base = fallback[part]
            executed[part] = torch.where(snapped, base//6*6 + 2, base)
        return executed

    def state(self):
        # The next command was prefetched. Freeze it along with the bot *after*
        # act(), so resume never reruns a decision against a wall-clock deadline.
        if self._pending is not None:
            self._cached = self._wait(self._pending)
            self._pending = None
        blobs = self._wait(self._send([b"\x02"]*self.workers))
        # A caller can also checkpoint between actuate and request. Keep the
        # pending shot acknowledgment indexed by shard, never by simulator object.
        shots = [self._shots.get(sim) for sim in getattr(self, "_sims", ())]
        return dict(blobs=blobs, slots=self._slots.copy(), seats=self._seats.copy(),
                    cached=self._cached, fresh=list(self._fresh), shots=shots)

    def restore(self, saved, sims):
        self._idle()
        if len(saved["blobs"]) != self.workers:
            raise ValueError("wheel checkpoint has a different worker count")
        self._slots, self._seats = saved["slots"].copy(), saved["seats"].copy()
        self._free = sorted(set(range(self.workers*self.width))-set(self._slots.values()))
        self._fresh = set(saved["fresh"])
        self._sims = tuple(sims)
        self._bind(self._sims)
        self._shots = {sim: shot for sim, shot in zip(self._sims, saved["shots"]) if shot is not None}
        self._cached = saved["cached"]
        self._wait(self._send([b"\x03"+b for b in saved["blobs"]]))

    def close(self):
        for p in self._procs:
            if p.poll() is None:
                p.kill()
        self._threads.shutdown(wait=True)
        for p in self._procs:
            p.wait()
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            p.stdout.close()
        self._procs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
