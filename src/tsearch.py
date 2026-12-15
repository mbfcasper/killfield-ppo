"""Clock-free play-time search on the GPU simulator, for measuring its headroom (task 010 E1, plan-search.md).

src/teval.py --search SPEC plays the evaluated network with this search on top. On a searched frame (the gate below,
both tanks alive) it takes the top k own buttons (the network's private policy) and the top k opponent buttons (the
network's public actor on the opponent's seat, the browser bot's opponent prior), copies the environment into k x k
child lanes (TensorSim.copy_envs and FeatureState.copy_envs: the frame boundary and the observation history), steps
each joint action for one frame and then holds both movements without fire for h - 1 more frames, and scores every
child by the network's public outcome head (both seats in one forward, the learner's row) or exactly when the round
ends in the prefix (a double death counts as a double KO). The matrix gives the learner a new distribution over its k
rows; the other buttons keep their probability, and the button is sampled from the result.

Update rules (rule=):
- one: fixed opponent prior. Q_i = sum_j q_j U_ij with q the opponent prior renormalised over the k columns and
  U = P(win) - P(loss) - cdk P(double KO) - cs P(undecided); x_i ~ p_i exp(Q_i / tau).
- two: KL-regularised zero-sum play on W = P(win) - P(loss): `iters` rounds of x = softmax(log p + W ybar / lam),
  y = softmax(log q - W^T xbar / lam) with running averages; x = xbar.

SPEC is comma-separated key=value: k (3; kown and kopp, 0 = k, set the own and opponent widths apart), h (4), rule (one), tau (0.2), lam (0.2), cdk (0.15), cs (0.5), iters (50),
temp (1.0: the learner's 18-button sampling temperature, as the browser bot's; the prior and the final draw use it),
gate (1; 0 searches every both-alive frame), danger (16: frames to a bullet's closest pass), gap (1.0: cells),
close (5.0: cells with line of sight), lanes (4096: child lanes per batch).
"""
import time

import torch

import tobs
import tppo2
from tfeat2 import FeatureState
from tsim import TensorSim

DEFAULTS = dict(k=3, kown=0, kopp=0, h=4, temp=1.0, rule="one", tau=0.2, lam=0.2, cdk=0.15, cs=0.5, iters=50, gate=1, danger=16, gap=1.0,
                close=5.0, lanes=4096)


def parse_spec(spec):
    out = dict(DEFAULTS)
    for part in filter(None, spec.split(",")):
        key, _, value = part.partition("=")
        if key not in DEFAULTS:
            raise ValueError(f"unknown search option {key!r}; known: {', '.join(DEFAULTS)}")
        out[key] = type(DEFAULTS[key])(value) if key != "rule" else value
    if out["rule"] not in ("one", "two"):
        raise ValueError("rule must be one or two")
    out["kown"] = out["kown"] or out["k"]
    out["kopp"] = out["kopp"] or out["k"]
    if min(out["kown"], out["kopp"], out["h"]) < 1 or max(out["kown"], out["kopp"]) > 18 \
            or out["lanes"] < out["kown"] * out["kopp"]:
        raise ValueError("need 1 <= kown, kopp <= 18, h >= 1 and lanes >= kown * kopp")
    return out


def solve_one(p_rows, q_cols, utility, tau):
    """p_rows [g,k], q_cols [g,k] (probabilities), utility [g,k,k] -> new row distribution [g,k]."""
    q = q_cols / q_cols.sum(-1, keepdim=True).clamp_min(1e-12)
    value = (utility * q[:, None, :]).sum(-1)
    return torch.softmax(p_rows.clamp_min(1e-12).log() + value / tau, -1)


def solve_two(p_rows, q_cols, win_minus_loss, lam, iters):
    """KL-regularised fictitious play on the zero-sum matrix; returns the averaged row strategy [g,k]."""
    lp, lq = p_rows.clamp_min(1e-12).log(), q_cols.clamp_min(1e-12).log()
    x = torch.softmax(lp, -1)
    y = torch.softmax(lq, -1)
    xbar, ybar = x.clone(), y.clone()
    for t in range(1, iters + 1):
        x = torch.softmax(lp + torch.einsum("gij,gj->gi", win_minus_loss, ybar) / lam, -1)
        y = torch.softmax(lq - torch.einsum("gij,gi->gj", win_minus_loss, xbar) / lam, -1)
        xbar += (x - xbar) / (t + 1)
        ybar += (y - ybar) / (t + 1)
    return xbar


class Searcher:
    def __init__(self, model, sim, spec, cache):
        self.o = parse_spec(spec) if isinstance(spec, str) else dict(spec)
        self.model, self.cache = model, cache
        kk = self.o["kown"] * self.o["kopp"]
        self.roots_per_batch = self.o["lanes"] // kk
        self.lanes = self.roots_per_batch * kk
        self.child = TensorSim(self.lanes, sim.bank, sim.device, dtype=sim.dtype, seed=12345)
        self.child.reset()
        self.cfeat = FeatureState(self.child, contract_version=model.config.contract_version)
        self.stats = dict(frames=0, searched=0, changed=0, exact=0, seconds=0.0)

    def gate(self, sim, obs, learner):
        n = sim.n
        both = sim.alive.all(1)
        if not self.o["gate"]:
            return both
        b, m = obs.bullets, obs.bullet_mask
        frames = b[..., 7] * tobs.HORIZON
        gap = b[..., 8] * 4
        danger = (m & (frames <= self.o["danger"]) & (gap < self.o["gap"])).flatten(1).any(1)
        rel = obs.rel[torch.arange(n, device=sim.device), learner]
        close = (rel[:, 11] > 0.5) & (rel[:, 2] * 12 < self.o["close"])
        return both & (danger | close)

    @torch.no_grad()
    def choose(self, sim, feat, obs, learner, logits, action):
        """Overwrite action[env, learner] on searched frames. logits [n,18]: the learner's private logits."""
        began = time.time()
        ko, kq, h = self.o["kown"], self.o["kopp"], self.o["h"]
        kk = ko * kq
        n, dev = sim.n, sim.device
        self.stats["frames"] += n
        roots = self.gate(sim, obs, learner).nonzero().flatten()
        if not len(roots):
            return
        self.stats["searched"] += len(roots)
        model = self.model
        for chunk in roots.split(self.roots_per_batch):
            g = len(chunk)
            seat = learner[chunk]
            other = 1 - seat
            ar = torch.arange(g, device=dev)
            part = tppo2.take(obs, chunk)
            hh, z, shared = model.features(part, self.cache)
            public = model.public_trunk(z, shared)
            q_full = torch.softmax(model.actor(public)[ar, other].float(), -1)
            p_full = torch.softmax(logits[chunk].float() / self.o["temp"], -1)
            own = p_full.topk(ko, -1).indices
            opp = q_full.topk(kq, -1).indices
            # Child lanes: root r, own row i, opponent column j at lane r*kk + i*kq + j; pad to the batch size.
            src = chunk.repeat_interleave(kk)
            pad = self.lanes - len(src)
            src = torch.cat((src, src[-1:].expand(pad))) if pad else src
            dst = torch.arange(self.lanes, device=dev)
            self.child.copy_envs(src, dst, source=sim)
            self.cfeat.copy_envs(src, dst, source=feat)
            rows = own.repeat_interleave(kq, 1).flatten()
            cols = opp.repeat(1, ko).flatten()
            lane_seat = seat.repeat_interleave(kk)
            joint = torch.full((self.lanes, 2), 8, dtype=torch.long, device=dev)
            live = g * kk
            joint[torch.arange(live, device=dev), lane_seat] = rows
            joint[torch.arange(live, device=dev), 1 - lane_seat] = cols
            if pad:
                joint[live:] = joint[live - 1]
            ended = torch.zeros(self.lanes, dtype=torch.bool, device=dev)
            result = torch.full((self.lanes,), -1, dtype=torch.long, device=dev)
            for t in range(h):
                step = joint if t == 0 else (joint // 2) * 2
                scored = self.child.step(step)
                self.cfeat.after_step(self.child, step)
                fresh = scored & ~ended
                result = torch.where(fresh, self.child.winner, result)
                ended |= scored
            cobs = self.cfeat.observe(self.child)
            heads = model(tppo2.take(cobs, slice(0, live)), cache=self.cache)
            prob = torch.softmax(heads["outcome"].float(), -1)[torch.arange(live, device=dev), lane_seat[:live]]
            # Exact scores where the round ended in the prefix, or both tanks died.
            r, done = result[:live], ended[:live]
            both_dead = ~self.child.alive[:live].any(1)
            exact = done | both_dead
            onehot = torch.zeros_like(prob)
            onehot[:, 0] = (done & (r == lane_seat[:live])).float()
            onehot[:, 1] = (done & (r == 1 - lane_seat[:live])).float()
            onehot[:, 2] = ((done & (r == 2)) | (~done & both_dead)).float()
            prob = torch.where(exact[:, None], onehot, prob)
            self.stats["exact"] += int(exact.sum())
            pw, pl, pd, pu = prob.unbind(-1)
            p_rows = p_full.gather(1, own)
            q_cols = q_full.gather(1, opp)
            if self.o["rule"] == "one":
                util = (pw - pl - self.o["cdk"] * pd - self.o["cs"] * pu).view(g, ko, kq)
                x = solve_one(p_rows, q_cols, util, self.o["tau"])
            else:
                x = solve_two(p_rows, q_cols, (pw - pl).view(g, ko, kq), self.o["lam"], self.o["iters"])
            mass = p_rows.sum(-1, keepdim=True)
            new = p_full.scatter(1, own, x * mass)
            pick = torch.multinomial(new, 1).squeeze(1)
            before = action[chunk, seat]
            self.stats["changed"] += int((pick != before).sum())
            action[chunk, seat] = pick
        self.stats["seconds"] += time.time() - began

    def summary(self):
        s = dict(self.stats, options=self.o)
        s["searched_share"] = s["searched"] / max(1, s["frames"])
        return s
