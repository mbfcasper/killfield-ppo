"""Online DAgger distillation of a frozen teacher into a smaller pooled root, with a W8A8 QAT phase (task 010).

    KF_OBS_VERSION=3 KF_MAZE_BANK_INDEX=1 python src/tdistill.py --teacher T1.0.pt --mazes train.jsonl \
        --rival T0.5-parent=T0.5-parent-ema-v3.pt --rival T0.8=T0.8-ema-v3.pt --preset root --run RUN \
        [--envs 1024] [--steps 64] [--buffer-cycles 8] [--epochs 3] [--minibatch 2048] \
        [--float-decisions 150e6] [--qat-decisions 30e6] [--lr 3e-4] [--qat-lr 5e-5] [--smoke]

Plan: tasks/010-t10-search-2026-11-28/review-distill-qat-neon.md (Neon's answer, which this follows unless noted).

Rollouts run on src/tsim.py TensorSim with src/tfeat2.py features (KF_OBS_VERSION=3 so the frozen v3 rivals see their
topology columns; contract-2 networks read the first columns). Lanes are fixed by opponent: 40 % the teacher, 30 %
student self-play, 30 % the rivals. In each round every non-rival seat is driven by the teacher with probability beta
(drawn per round and seat, never per frame) and otherwise by the student; actions are sampled at temperature one.
The teacher labels every frame for both seats in one forward: its actor logits, actor(public) (the opponent prior the
browser search reads, src/kfbot_net.h public_outputs), the public outcome, the utility u and the critic.

Labelled frames go into a GPU ring buffer of --buffer-cycles rollouts; after each rollout the student takes
--epochs passes worth of minibatches drawn uniformly from the buffer. Loss: forward KL(teacher || student) on the
actor at temperature one over live seats, plus 0.2 x the same on actor(public), 0.2 x KL on the outcome, 0.1 x MSE
on v, 0.01 x SmoothL1 on u and 0.1 x SmoothL1 on the critic (the critic weight is 0 in QAT). The student's input
moments are copied from the teacher and frozen.

Beta: 1.0 to 15M labelled decisions, linear to 0.10 at 60M, 0.05 to the end of the float phase, 0 in QAT. The float
phase uses cosine lr --lr -> --lr / 10; at --float-decisions the float EMA is saved (float-final.pt) and the QAT phase
starts from it with src/kfquant.py's fake quantisation of the int8 trunk matrices (the actor stays float), cosine lr
--qat-lr -> --qat-lr / 10, until --qat-decisions more. A labelled decision is one live seat of one frame.

Output in --run: log.jsonl (one row per rollout), last.pt (resume state, written atomically every --save-every
rollouts), student-<M>m.pt snapshots every --snapshot-every labelled decisions, float-final.pt and qat-final.pt.
Each snapshot is a tppo2 payload (config, contract_version, policy, ema), loadable by src/teval.py; QAT snapshots
carry "fake_quant": true and need teval --fake-quant; "fake_quant_float" lists the trunk matrices --qat-float kept
float32 (teval reads it). The run resumes from last.pt (the buffer is refilled).
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from argparse import Namespace
from dataclasses import asdict, fields, replace
from pathlib import Path

os.environ["KF_OUTCOME_CLEAN"] = "0"   # the public trunk must learn from the outcome and utility targets
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import kfquant  # noqa: E402
import tobs  # noqa: E402
import tppo2  # noqa: E402
from tnet import BankObservation, MazeCache, Network, PRESETS  # noqa: E402

WEIGHTS = dict(actor=1.0, public=0.2, outcome=0.2, v=0.1, u=0.01, critic=0.1)


def beta_at(decisions, a, qat):
    if qat:
        return 0.0
    if decisions < 15e6 * a.schedule_scale:
        return 1.0
    if decisions < 60e6 * a.schedule_scale:
        f = (decisions - 15e6 * a.schedule_scale) / (45e6 * a.schedule_scale)
        return 1.0 + f * (0.10 - 1.0)
    return 0.05


def cosine(step_fraction, top):
    f = min(max(step_fraction, 0.0), 1.0)
    return top * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * f)))


def make_student(teacher, preset):
    cfg = replace(PRESETS[preset], contract_version=teacher.config.contract_version, outcome_head="public",
                  input_stats=True)
    student = Network(cfg)
    norms = {k: v for k, v in teacher.state_dict().items() if k.startswith("norms.")}
    missing = student.load_state_dict(norms, strict=False)
    if missing.unexpected_keys:
        raise ValueError(f"teacher moments do not fit the student: {missing.unexpected_keys}")
    for p in student.norms.parameters():
        p.requires_grad_(False)
    return student


def payload(model, ema, extra):
    return dict(config=asdict(model.config), contract_version=model.config.contract_version,
                policy=model.state_dict(), ema=ema.state_dict(), **extra)


@torch.no_grad()
def update_ema(ema, model, decay):
    for e, m in zip(ema.parameters(), model.parameters()):
        e.lerp_(m.detach(), 1 - decay)
    for e, m in zip(ema.buffers(), model.buffers()):
        e.copy_(m)


class Buffer:
    """GPU ring of labelled frames: observation fields (not the maze planes) and teacher targets."""

    def __init__(self, obs, capacity):
        self.capacity, self.size, self.at = capacity, 0, 0
        self.obs = {f.name: torch.empty((capacity, *getattr(obs, f.name).shape[1:]), dtype=getattr(obs, f.name).dtype,
                                        device=obs.cell.device)
                    for f in fields(obs) if f.name != "maze"}
        self.planes = obs.bank_planes
        self.targets = None

    def add(self, obs, targets):
        n = len(obs.cell)
        if self.targets is None:
            self.targets = {k: torch.empty((self.capacity, *v.shape[1:]), dtype=v.dtype, device=v.device)
                            for k, v in targets.items()}
        idx = (torch.arange(n, device=obs.cell.device) + self.at) % self.capacity
        for k, buf in self.obs.items():
            buf[idx] = getattr(obs, k)
        for k, buf in self.targets.items():
            buf[idx] = targets[k]
        self.at = (self.at + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, m, generator):
        idx = torch.randint(self.size, (m,), device=self.planes.device, generator=generator)
        obs = BankObservation(**{k: v[idx] for k, v in self.obs.items()}, maze=self.planes)
        return obs, {k: v[idx] for k, v in self.targets.items()}


@torch.no_grad()
def teacher_targets(teacher, obs, cache, live):
    h, z, shared = teacher.features(obs, cache)
    public = teacher.public_trunk(z, shared)
    out = teacher.heads(h, public)
    return dict(logits=out["logits"].float(), public=teacher.actor(public).float(), outcome=out["outcome"].float(),
                u=out["u"].float(), critic=out["critic"].float(), live=live.clone())


def kl(teacher_logits, student_logits, mask):
    p = teacher_logits.log_softmax(-1)
    q = student_logits.float().log_softmax(-1)
    per = (p.exp() * (p - q)).sum(-1)
    return (per * mask).sum() / mask.sum().clamp_min(1)


def student_heads(student, obs):
    h, z, shared = student.features(obs)
    public = student.public_trunk(z, shared)
    out = student.heads(h, public)
    out["public"] = student.actor(public)
    return out


def loss_terms(out, t, qat):
    live = t["live"].float()
    rows = torch.ones_like(live)
    terms = dict(actor=kl(t["logits"], out["logits"], live), public=kl(t["public"], out["public"], live),
                 outcome=kl(t["outcome"], out["outcome"], rows),
                 v=F.mse_loss(torch.tanh((out["u"] - out["u"].flip((1,))) * 0.5).float(),
                              torch.tanh((t["u"] - t["u"].flip((1,))) * 0.5)),
                 u=F.smooth_l1_loss(out["u"].float(), t["u"]),
                 critic=F.smooth_l1_loss(out["critic"].float(), t["critic"]))
    weights = dict(WEIGHTS, critic=0.0 if qat else WEIGHTS["critic"])
    total = sum(weights[k] * v for k, v in terms.items())
    return total, {k: float(v.detach()) for k, v in terms.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", required=True)
    p.add_argument("--mazes", required=True)
    p.add_argument("--rival", action="append", default=[], metavar="NAME=CHECKPOINT")
    p.add_argument("--preset", default="root", choices=sorted(k for k in PRESETS if k.startswith("root")))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=64, help="frames per rollout")
    p.add_argument("--buffer-cycles", type=int, default=8)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--minibatch", type=int, default=2048, help="frames (both seats) per optimizer step")
    p.add_argument("--float-decisions", type=float, default=150e6)
    p.add_argument("--qat-decisions", type=float, default=30e6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--qat-lr", type=float, default=5e-5)
    p.add_argument("--qat-float", default="", metavar="LAYERS",
                   help="comma-separated int8 trunk matrices kept float32 in QAT and in the export (e.g. seat.0)")
    p.add_argument("--ema", type=float, default=0.995)
    p.add_argument("--qat-ema", type=float, default=0.99)
    p.add_argument("--cap", type=int, default=900)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--save-every", type=int, default=20, help="rollouts between last.pt saves")
    p.add_argument("--snapshot-every", type=float, default=25e6, help="labelled decisions between snapshots")
    p.add_argument("--memory-fraction", type=float, default=0.82)
    p.add_argument("--smoke", action="store_true", help="tiny budgets: 64 envs, 0.2M + 0.1M decisions")
    a = p.parse_args()
    if a.smoke:
        a.envs, a.steps, a.float_decisions, a.qat_decisions = 64, 16, 6e4, 3e4
        a.minibatch, a.snapshot_every, a.save_every = 256, 3e4, 5
    # The beta schedule is written for a 150M float phase; it scales with a shorter one.
    a.schedule_scale = a.float_decisions / 150e6
    a.qat_float = tuple(x for x in a.qat_float.split(",") if x)
    if os.environ.get("KF_OBS_VERSION") != "3" or os.environ.get("KF_MAZE_BANK_INDEX") != "1":
        raise SystemExit("set KF_OBS_VERSION=3 and KF_MAZE_BANK_INDEX=1")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    a.run.mkdir(parents=True, exist_ok=True)

    teacher = tppo2.model_from(torch.load(a.teacher, map_location="cpu", weights_only=False), dev,
                               prefer_ema=True).eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    rivals = []
    for spec in a.rival:
        name, _, path = spec.partition("=")
        model = tppo2.model_from(torch.load(path, map_location="cpu", weights_only=False), dev).eval()
        rivals.append((name, model, MazeCache(capacity=4 * a.envs)))

    last = a.run / "last.pt"
    state = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    if state and state.get("done"):
        print(f"{last} is finished", flush=True)
        return
    student = make_student(teacher, a.preset).to(dev)
    qat = bool(state and state["qat"])
    if qat:
        if tuple(state.get("qat_float", ())) != a.qat_float:
            raise SystemExit(f"QAT already runs with float layers {state.get('qat_float', ())}, not {a.qat_float}")
        kfquant.apply(student, float_layers=a.qat_float)
    ema = copy.deepcopy(student)
    params = [q for q in student.parameters() if q.requires_grad]
    optimizer = torch.optim.Adam(params, lr=a.lr, eps=1e-5)
    decisions, rollouts, steps = 0, 0, 0
    if state:
        student.load_state_dict(state["policy"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        decisions, rollouts, steps = state["decisions"], state["rollouts"], state["steps"]
        print(f"resume: {decisions / 1e6:.2f}M decisions, rollout {rollouts}, qat {qat}", flush=True)
    phase_start = state["phase_start"] if state else 0.0

    args = Namespace(envs=a.envs, sim_batch=a.envs, seed=a.seed + rollouts, mazes=a.mazes, maze_limit=0, smoke=False,
                     cap=a.cap, cap_range=None, neon_workers=0, neon_envs_per_worker=1, neon_dir=None,
                     win_seconds=10., win=1., late_win=.5, loss=-1., double_ko=0., undecided=0.)
    world = tppo2.new_world(args, dev)
    sim, feat = world[0]
    n = a.envs
    every = torch.arange(n, device=dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed * 7919 + rollouts)
    # Lanes: 0 teacher opponent, 1 self-play, 2 + r rival r.
    n_teacher, n_self = round(0.4 * n), round(0.3 * n)
    kind = torch.full((n,), 1, dtype=torch.long, device=dev)
    kind[:n_teacher] = 0
    rest = n - n_teacher - n_self
    for r in range(len(rivals)):
        lo = n_teacher + n_self + r * rest // len(rivals)
        hi = n_teacher + n_self + (r + 1) * rest // len(rivals)
        kind[lo:hi] = 2 + r
    if not rivals:
        kind[n_teacher + n_self:] = 1
    learner = torch.zeros(n, dtype=torch.long, device=dev)
    by_teacher = torch.zeros(n, 2, dtype=torch.bool, device=dev)
    caps = torch.full((n,), a.cap, dtype=torch.long, device=dev)

    def begin(ids, beta):
        learner[ids] = torch.randint(2, (len(ids),), device=dev, generator=gen)
        by_teacher[ids] = torch.rand(len(ids), 2, device=dev, generator=gen) < beta
        rows = torch.arange(2, device=dev)
        other = rows[None] != learner[ids, None]
        fixed = (kind[ids] != 1)[:, None] & other            # the teacher or a rival plays the other seat
        by_teacher[ids] = torch.where(fixed, kind[ids, None] == 0, by_teacher[ids])

    sim.reset(every)
    feat.reset(every)
    begin(every, beta_at(decisions, a, qat))
    buffer = None
    log = (a.run / "log.jsonl").open("a")
    top_lr = a.qat_lr if qat else a.lr
    budget = a.qat_decisions if qat else a.float_decisions
    next_snapshot = (math.floor(decisions / a.snapshot_every) + 1) * a.snapshot_every
    print(f"student {a.preset}: {sum(q.numel() for q in student.parameters()) / 1e6:.2f}M parameters, "
          f"lanes teacher {n_teacher} self {n_self} rivals {n - n_teacher - n_self if rivals else 0}", flush=True)

    while True:
        began = time.time()
        beta = beta_at(decisions, a, qat)
        tcache, scache = MazeCache(capacity=4 * n), MazeCache(capacity=4 * n)
        fresh = None
        played = 0
        student.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(a.steps):
                obs = feat.observe(sim)
                live = sim.alive.clone()
                t = teacher_targets(teacher, obs, tcache, live)
                s_logits, _ = student.act(obs, cache=scache)
                logits = torch.where(by_teacher[..., None], t["logits"], s_logits.float())
                for r, (_, model, cache) in enumerate(rivals):
                    ids = (kind == 2 + r).nonzero().flatten()
                    if len(ids):
                        seat = 1 - learner[ids]
                        part = tppo2.take(obs, ids)
                        out, _ = model.act(part, cache=cache, observer=seat)
                        logits[ids, seat] = out[:, 0].float()
                action = torch.distributions.Categorical(logits=logits).sample()
                if buffer is None:
                    buffer = Buffer(obs, a.buffer_cycles * a.steps * n)
                buffer.add(obs, t)
                fresh = (obs, t)
                played += int(live.sum())
                scored = sim.step(action)
                feat.after_step(sim, action)
                done, _, _ = tppo2.terminal(sim, caps, scored, args)
                ids = done.nonzero().flatten()
                if len(ids):
                    sim.reset(ids)
                    feat.reset(ids)
                    begin(ids, beta)
        roll_s = time.time() - began
        # On-policy check before training on this rollout: KL on the newest frames, live seats.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            obs, t = fresh
            fresh_terms = loss_terms(student_heads(student, obs), t, qat)[1]
        del fresh
        student.train()
        updates = max(1, round(a.epochs * a.steps * n / a.minibatch))
        sums = {}
        for _ in range(updates):
            lr = cosine((decisions - phase_start) / budget, top_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            obs, t = buffer.sample(a.minibatch, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total, terms = loss_terms(student_heads(student, obs), t, qat)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            update_ema(ema, student, a.qat_ema if qat else a.ema)
            steps += 1
            for k, v in dict(terms, grad=float(grad)).items():
                sums[k] = sums.get(k, 0.0) + v
        decisions += played
        rollouts += 1
        row = dict(rollout=rollouts, decisions=decisions, qat=qat, beta=beta, lr=lr, steps=steps,
                   rollout_s=round(roll_s, 2), total_s=round(time.time() - began, 2),
                   decisions_s=round(played / (time.time() - began)),
                   fresh={k: round(v, 5) for k, v in fresh_terms.items()},
                   train={k: round(v / updates, 5) for k, v in sums.items()},
                   mem_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
        log.write(json.dumps(row) + "\n")
        log.flush()
        if rollouts % 10 == 1:
            print(json.dumps(row), flush=True)
        extra = dict(decisions=decisions, preset=a.preset, teacher=str(a.teacher), fake_quant=qat,
                     fake_quant_float=list(a.qat_float) if qat else [])
        if decisions >= next_snapshot:
            tppo2.save(a.run / f"student-{decisions / 1e6:.0f}m.pt", payload(student, ema, extra))
            next_snapshot += a.snapshot_every
        phase_end = decisions - phase_start >= budget
        if phase_end and not qat:
            tppo2.save(a.run / "float-final.pt", payload(student, ema, extra))
            # QAT starts from the float EMA.
            student.load_state_dict(ema.state_dict())
            kfquant.apply(student, float_layers=a.qat_float)
            kfquant.apply(ema, float_layers=a.qat_float)
            qat, phase_start, top_lr, budget = True, decisions, a.qat_lr, a.qat_decisions
            optimizer = torch.optim.Adam(params, lr=a.qat_lr, eps=1e-5)
            print(f"QAT from the float EMA at {decisions / 1e6:.1f}M", flush=True)
        elif phase_end and qat:
            tppo2.save(a.run / "qat-final.pt", payload(student, ema, extra))
            tppo2.save(last, dict(policy=student.state_dict(), ema=ema.state_dict(),
                                  optimizer=optimizer.state_dict(), decisions=decisions, rollouts=rollouts,
                                  steps=steps, qat=qat, phase_start=phase_start, done=True, qat_float=list(a.qat_float)))
            print(f"done at {decisions / 1e6:.1f}M", flush=True)
            return
        if rollouts % a.save_every == 0 or phase_end:
            tppo2.save(last, dict(policy=student.state_dict(), ema=ema.state_dict(),
                                  optimizer=optimizer.state_dict(), decisions=decisions, rollouts=rollouts,
                                  steps=steps, qat=qat, phase_start=phase_start, qat_float=list(a.qat_float)))


if __name__ == "__main__":
    main()
