"""PPO league training for Killfield in JAX: jsim (simulation), jfeat (tobs v1), jnet (networks). TPU or GPU.

A port of tppo2.py without Neon, with the plan-v4 fixes for R2.9 (tasks/005-search-plan-2026-11-24/plan-v4.md):

- --init-from a torch checkpoint (R2.1): heads-only warm-up (trunk frozen; critic, outcome, utility, move, fire
  and death heads trained, Adam moments filled), then a learning-rate ramp, then PPO. --target-kl stops an update's
  epochs early (0.015).
- League with fixed environment blocks: self-play (both seats learn), snapshot slots (a ring refreshed every
  --snapshot-every updates), frozen rivals from torch checkpoints (--rival NAME=PATH@SHARE: R2.0, R2.1,
  exploiters). In a rival block the learner plays a random seat each round.
- Outcome head on the public trunk, consistent between seats (--outcome public).
- Checkpoints: last.pkl (resume) and torch exports policy-<M>m.pt (tppo2's format: kfexport.py and the web bot
  read them), pruned to --keep, uploaded to a Hugging Face repo every --upload-every seconds when --hf-repo is set
  and the machine is logged in.

    python src/jppo.py --mazes MAZES.jsonl --out runs/R2.9 --init-from R2.1-2001.4M.pt \
        --rival R2.1=R2.1-2001.4M.pt@0.075 --rival R2.0=R2.0.pt@0.075
    python src/jppo.py --smoke --mazes MAZES.jsonl --out /tmp/smoke

Rewards and targets are tppo2's: GAE per seat, the observed outcome class (or the bootstrapped prediction), the
signed result for the search value v, deaths within 24 frames, the other seat's move and fire.
"""
import argparse
import json
import math
import os
import pickle
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")   # torch_tpu would take the TPU from JAX

import jax
import jax.numpy as jnp
import numpy as np
import optax

import jfeat
import jnet
import jsim
import tnet
import tobs

STORE = ("pub", "priv", "rel", "glob", "bullets", "bullet_mask", "cell", "maze_id")
HEAD_LAYERS = ("critic", "utility", "outcome", "move", "fire", "death")
RESULTS = ("win", "loss", "double_ko", "undecided")


# ---------------------------------------------------------------- arguments

def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--mazes", required=True, help="Maze bank JSONL (dump_engine.mjs mazes)")
    p.add_argument("--maze-limit", type=int, default=0)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--init-from", help="torch checkpoint (tppo2 payload): policy, EMA, decisions carry over")
    src.add_argument("--resume", action="store_true", help="Continue --out/last.pkl (a fresh world)")
    p.add_argument("--net", default="root", choices=[k for k, c in tnet.PRESETS.items() if c.role == "root"])
    p.add_argument("--rival", action="append", default=[], metavar="NAME=PATH@SHARE",
                   help="Frozen rival from a torch checkpoint, playing SHARE of the environments")
    p.add_argument("--rival-weights", choices=("ema", "policy"), default="ema")
    p.add_argument("--snapshots", type=int, default=4, help="Snapshot slots (0: none)")
    p.add_argument("--snapshot-share", type=float, default=0.15)
    p.add_argument("--snapshot-every", type=int, default=32)
    p.add_argument("--outcome", choices=("public", "private"), default="public")
    p.add_argument("--smoke", action="store_true", help="Tiny network and world, a few updates")
    for name, default in dict(envs=16384, rollout=32, epochs=1, minibatch=8192, cap=900, stats_rows=65536,
                              warm_heads=10, warm_ramp=10, burn_in=-1, save_every=50, keep=3, seed=1,
                              capacity=0, max_updates=0, upload_every=3600).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in dict(steps=1e10, lr=5e-5, lr_floor=0.3, lr_steps=8e9, gamma=.999, lam=.95, clip=.2,
                              grad_clip=.5, entropy=.002, entropy_floor=.45, entropy_min=.1, target_kl=.015,
                              win=1., late_win=.5, win_seconds=10., loss=-1., double_ko=-.2, undecided=-.5,
                              ema=.95, value_coef=.5, outcome_coef=.2, search_coef=.1, action_coef=.1,
                              death_coef=.1, hours=0.).items():
        p.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    p.add_argument("--remat", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile-cache", default=str(Path.home() / ".cache" / "jax-killfield"),
                   help="Persistent XLA compilation cache ('' to disable)")
    p.add_argument("--hf-repo", help="Upload exports and the log here (a dataset repo), e.g. your-name/your-dataset")
    p.add_argument("--hf-prefix", default="", help="Folder in the repo, e.g. models/2026-11-25/R2.9")
    a = p.parse_args(argv)
    if a.smoke:
        a.net = "smoke"
        for k, v in dict(envs=64, rollout=8, epochs=1, minibatch=128, cap=60, stats_rows=256, warm_heads=1,
                         warm_ramp=1, burn_in=16, save_every=2, max_updates=4, snapshots=1,
                         snapshot_every=2).items():
            if getattr(a, k) == p.get_default(k):
                setattr(a, k, v)
    if a.burn_in < 0:
        a.burn_in = a.cap
    if (a.envs * a.rollout) % a.minibatch:
        p.error("--minibatch must divide --envs x --rollout")
    return a


def parse_rival(text):
    name, rest = text.split("=", 1)
    path, share = rest.rsplit("@", 1)
    return name, path, float(share)


# ---------------------------------------------------------------- checkpoints

def load_torch(path, which="policy"):
    import torch
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("contract_version") != tobs.VERSION:
        raise ValueError(f"{path}: observation contract {data.get('contract_version')} != {tobs.VERSION}")
    cfg = tnet.NetConfig(**data["config"])
    weights = data["ema"] if which == "ema" and data.get("ema") is not None else data["policy"]
    if "layers.actor.weight" in weights:
        raise ValueError(f"{path}: QAT checkpoints are not supported; use a float checkpoint")
    return cfg, weights, data


def torch_payload(cfg, params, ema, stats, extra):
    return dict(config=asdict(cfg), policy=jnet.to_torch(params, stats), ema=jnet.to_torch(ema, stats),
                contract_version=tobs.VERSION, **extra)


def host(tree):
    return jax.tree.map(lambda v: np.asarray(v), jax.device_get(tree))


# ---------------------------------------------------------------- league layout

class Layout:
    """Fixed environment blocks: [0, self_n) self-play, then one block per rival slot."""

    def __init__(self, n, shares):
        self.blocks = []
        start = n - sum(int(round(s * n)) for s in shares)
        if start < 0:
            raise ValueError("Rival shares exceed 1")
        self.self_n = start
        for s in shares:
            size = int(round(s * n))
            self.blocks.append((start, start + size))
            start += size
        self.self_env = np.zeros(n, bool)
        self.self_env[:self.self_n] = True


# ---------------------------------------------------------------- the rollout

def terminal(state, cap, scored, a):
    """tppo2.terminal: done, result per seat (0 win, 1 loss, 2 double KO, 3 undecided, -1 running), reward."""
    capped = ~scored & jnp.all(state["alive"], 1) & (state["frame"] >= cap)
    done = scored | capped
    seat = jnp.arange(2)[None]
    winner = state["winner"][:, None]
    result = jnp.where(winner == seat, 0, 1)
    result = jnp.where(winner == 2, 2, result)
    result = jnp.where(capped[:, None], 3, result)
    result = jnp.where(done[:, None], result, -1)
    early = jsim.FPS * a.win_seconds
    frame = state["frame"].astype(jnp.float32)
    capf = cap.astype(jnp.float32)
    elapsed = jnp.log(jnp.maximum(frame / early, 1.))
    span = jnp.maximum(jnp.log(jnp.maximum(capf / early, 1.)), 1e-6)
    progress = jnp.where(capf > early, jnp.minimum(elapsed / span, 1.), 0.)
    win = a.win + (a.late_win - a.win) * progress
    reward = jnp.where(result == 0, win[:, None], a.loss)
    reward = jnp.where(result == 2, a.double_ko, reward)
    reward = jnp.where(result == 3, a.undecided, reward)
    return done, result, jnp.where(done[:, None], reward, 0.).astype(jnp.float32)


def cells_from(maps, obs):
    return maps[obs["maze_id"][:, None], obs["cell"]]


def cells_of(params, obs):
    """Each environment's maze encoded in the frame: no per-bank map tables, which for a 50,000-maze bank would
    not fit next to the rivals in a v5e's 16 GB (about 15 % more compute than the policy alone)."""
    return jnet.maze_cells(params, obs)


class Trainer:
    def __init__(self, a, cfg, bank, layout, rival_cfgs):
        self.a, self.cfg, self.bank, self.layout = a, cfg, bank, layout
        self.rival_cfgs = rival_cfgs           # one per block (snapshots use cfg)
        self.capacity = a.capacity or None
        self.optimizer = optax.chain(optax.clip_by_global_norm(a.grad_clip), optax.scale_by_adam(eps=1e-5))
        # The bank is an argument (not a closed-over constant) so it is not embedded in the compiled programs.
        self._rollout_jit = jax.jit(self._rollout, donate_argnums=(3,))
        self._update_jit = jax.jit(self._update, static_argnums=(9,), donate_argnums=(1, 2))
        self.update_stats = jax.jit(self._update_stats)

    def rollout(self, *args):
        return self._rollout_jit(self.bank, *args)

    def update(self, *args):
        return self._update_jit(self.bank["planes"], *args)

    # -- world

    def new_world(self, key):
        a, n = self.a, self.a.envs
        k1, k2, k3, k4 = jax.random.split(key, 4)
        state = jsim.reset(self.bank, jsim.empty_state(n), jnp.ones((n,), bool), k1)
        hist = jfeat.init_history(state)
        seat = jax.random.randint(k2, (n,), 0, 2)
        # Staggered first rounds, so the episode phases spread out during burn-in.
        cap = 1 + jax.random.randint(k3, (n,), 0, a.cap)
        return dict(state=state, hist=hist, seat=seat, cap=cap, key=k4)

    # -- one frame

    def _frame(self, bank, params, stats, rivals, world):
        a, cfg, layout = self.a, self.cfg, self.layout
        state, hist, seat, cap, key = (world[k] for k in ("state", "hist", "seat", "cap", "key"))
        n = seat.shape[0]
        obs = jfeat.observe(bank, state, hist, self.capacity)
        logits, value = jnet.act(cfg, params, stats, obs, cells_of(params, obs))
        for (lo, hi), rcfg, (rp, rs) in zip(layout.blocks, self.rival_cfgs, rivals):
            sub = {k: obs[k][lo:hi] for k in STORE + ("maze",)}
            rseat = 1 - seat[lo:hi]
            rl, _ = jnet.act(rcfg, rp, rs, sub, cells_of(rp, sub), observer=rseat)
            logits = logits.at[jnp.arange(lo, hi), rseat].set(rl[:, 0].astype(logits.dtype))
        key, k_act, k_reset, k_seat, k_cap = jax.random.split(key, 5)
        logits = logits.astype(jnp.float32)
        logp_all = jax.nn.log_softmax(logits)
        action = jax.random.categorical(k_act, logits).astype(jnp.int32)
        logp = jnp.take_along_axis(logp_all, action[..., None], -1)[..., 0]
        entropy = -(jnp.exp(logp_all) * logp_all).sum(-1)
        learner = jnp.asarray(layout.self_env)[:, None] | (jnp.arange(2)[None] == seat[:, None])
        alive = state["alive"]
        state2, scored, _ = jsim.step(state, action, self.capacity)
        hist2 = jfeat.after_step(state2, hist, action)
        done, result, reward = terminal(state2, cap, scored, a)
        live = alive & ~state2["frozen"][:, None]
        died = alive & ~state2["alive"]
        state3 = jsim.reset(bank, state2, done, k_reset)
        hist3 = jfeat.reset_history(state3, hist2, done)
        seat3 = jnp.where(done, jax.random.randint(k_seat, (n,), 0, 2), seat)
        cap3 = jnp.where(done, a.cap, cap)
        world2 = dict(state=state3, hist=hist3, seat=seat3, cap=cap3, key=key)
        record = dict(obs={k: obs[k] for k in STORE}, action=action, logp=logp, value=value.astype(jnp.float32),
                      reward=reward, done=done, result=result, live=live, learner=learner, died=died,
                      entropy=entropy, seat=seat)
        return world2, record

    def _rollout(self, bank, params, stats, world, rivals):
        a = self.a

        def body(w, _):
            return self._frame(bank, params, stats, rivals, w)

        world, buf = jax.lax.scan(body, world, None, length=a.rollout)
        obs = jfeat.observe(bank, world["state"], world["hist"], self.capacity)
        pred = jnet.forward(self.cfg, params, stats, obs, cells_of(params, obs), a.outcome)
        boot = dict(critic=pred["critic"].astype(jnp.float32), v=pred["v"],
                    outcome=jax.nn.softmax(pred["outcome"].astype(jnp.float32), -1))
        data = targets(buf, boot, a)
        report = rollout_report(buf, self.layout)
        return world, buf, data, report

    # -- the update

    def _loss(self, params, stats, rows, sample, coef, heads_only, planes):
        a, cfg = self.a, self.cfg
        if heads_only:
            params = {k: v if k.split(".")[0] in HEAD_LAYERS else jax.lax.stop_gradient(v)
                      for k, v in params.items()}
        if planes.shape[0] <= rows["cell"].shape[0]:
            cells = cells_from(jnet.maze_maps(params, planes), rows)
        else:
            cells = jnet.maze_cells(params, dict(maze=planes[rows["maze_id"]], cell=rows["cell"]))
        pred = jnet.forward(cfg, params, stats, rows, cells, a.outcome, remat=a.remat)
        return losses(pred, sample, a, coef, heads_only)

    def _update(self, planes, params, opt_state, stats, buf, data, key, lr, coef, heads_only):
        a = self.a
        rows_total = a.envs * a.rollout
        batches = rows_total // a.minibatch
        flat_obs = {k: v.reshape(rows_total, *v.shape[2:]) for k, v in buf["obs"].items()}
        flat = {k: v.reshape(rows_total, *v.shape[2:]) for k, v in data.items()}
        grad_fn = jax.value_and_grad(self._loss, has_aux=True)
        names = METRICS

        def step(carry, idx):
            params, opt_state, totals, stop, sums, steps, guard = carry

            def run(_):
                rows = {k: v[idx] for k, v in flat_obs.items()}
                sample = {k: v[idx] for k, v in flat.items()}
                (_, metrics), grads = grad_fn(params, stats, rows, sample, coef, heads_only, planes)
                weight = (sample["learner"] & sample["live"]).sum().astype(jnp.float32)
                current = jnp.stack((metrics["approx_kl"] * weight, metrics["clip_frac"] * weight, weight))
                candidate = totals + current
                over = (a.target_kl > 0) & (not heads_only) & \
                       (candidate[0] / jnp.maximum(candidate[2], 1) > a.target_kl)
                updates, new_opt = self.optimizer.update(grads, opt_state, params)
                new_params = jax.tree.map(lambda p, u: p - lr * u, params, updates)
                grad_norm = optax.global_norm(grads)
                vec = jnp.stack([metrics[k] for k in names[:-1]] + [grad_norm])
                keep = lambda new, old: jax.tree.map(lambda x, y: jnp.where(over, y, x), new, old)
                return (keep(new_params, params), keep(new_opt, opt_state), jnp.where(over, totals, candidate),
                        over, jnp.where(over, sums, sums + vec), steps + (~over).astype(jnp.int32),
                        jnp.where(over, candidate[0] / jnp.maximum(candidate[2], 1), guard))

            return jax.lax.cond(stop, lambda _: carry, run, None), None

        def epoch(carry, k):
            perm = jax.random.permutation(k, rows_total).reshape(batches, a.minibatch)
            carry, _ = jax.lax.scan(step, carry, perm)
            return carry, None

        carry = (params, opt_state, jnp.zeros(3), jnp.asarray(False), jnp.zeros(len(names)), jnp.int32(0),
                 jnp.float32(0))
        carry, _ = jax.lax.scan(epoch, carry, jax.random.split(key, a.epochs))
        params, opt_state, totals, stop, sums, steps, guard = carry
        metrics = {k: sums[i] / jnp.maximum(steps, 1) for i, k in enumerate(names)}
        metrics.update(approx_kl=totals[0] / jnp.maximum(totals[2], 1),
                       clip_frac=totals[1] / jnp.maximum(totals[2], 1), optimizer_steps=steps,
                       kl_stopped=stop, guard_kl=guard)
        return params, opt_state, metrics

    def _update_stats(self, stats, buf, data, key):
        a = self.a
        rows_total = a.envs * a.rollout
        take = min(rows_total, a.stats_rows)
        idx = jax.random.permutation(key, rows_total)[:take]
        rows = {k: v.reshape(rows_total, *v.shape[2:])[idx] for k, v in buf["obs"].items()}
        learner = (data["learner"] & data["live"]).reshape(rows_total, 2)[idx]
        return jnet.update_stats(stats, jnet.moments_rows(self.cfg, rows, learner))


# ---------------------------------------------------------------- targets and losses (tppo2.targets / losses)

def targets(buf, boot, a):
    critic = boot["critic"]
    steps = buf["value"].shape[0]

    def back(carry, t):
        running, next_value, label, next_death = carry
        end = buf["done"][t][:, None]
        delta = buf["reward"][t] + a.gamma * (~end) * next_value - buf["value"][t]
        running = delta + a.gamma * a.lam * (~end) * running
        label = jnp.where(end, buf["result"][t], label)
        next_death = jnp.minimum(jnp.where(end, 25, next_death + 1), 25)
        next_death = jnp.where(buf["died"][t], 1, next_death)
        return (running, buf["value"][t], label, next_death), (running, label, next_death <= 24)

    init = (jnp.zeros_like(critic), critic, jnp.full(critic.shape, -1, jnp.int32),
            jnp.full(critic.shape, 25, jnp.int32))
    _, (advantage, outcome, death) = jax.lax.scan(back, init, jnp.arange(steps), reverse=True)
    returns = advantage + buf["value"]
    active = buf["learner"] & buf["live"]
    mean = masked_mean(advantage, active)
    var = masked_mean(jnp.square(advantage - mean), active)
    advantage = (advantage - mean) * jax.lax.rsqrt(var + 1e-8)
    horizon = (jnp.arange(steps) + 24 <= steps)[:, None, None]
    known = outcome >= 0
    one_hot = jax.nn.one_hot(jnp.maximum(outcome, 0), 4)
    outcome_target = jnp.where(known[..., None], one_hot, boot["outcome"][None])
    signed = (outcome == 0).astype(jnp.float32) - (outcome == 1).astype(jnp.float32)
    v_target = jnp.where(known, signed, boot["v"][None])
    return dict(action=buf["action"], logp=buf["logp"], learner=buf["learner"], live=buf["live"],
                advantage=advantage, returns=returns, outcome=outcome, death=death,
                horizon=jnp.broadcast_to(horizon[..., 0], buf["done"].shape),
                outcome_target=outcome_target, v_target=v_target)


def masked_mean(x, mask):
    return jnp.where(mask, x, 0.).sum() / jnp.maximum(mask.sum(), 1)


METRICS = ("policy", "critic", "entropy", "outcome", "search", "move", "fire", "death", "grad_norm")


def losses(pred, sample, a, entropy_coef, heads_only=False):
    learner, live = sample["learner"], sample["live"]
    active = learner & live
    logits = jnp.where(active[..., None], pred["logits"].astype(jnp.float32), 0.)
    logp = jax.nn.log_softmax(logits)
    action = sample["action"]
    diff = jnp.take_along_axis(logp, action[..., None], -1)[..., 0] - sample["logp"]
    diff = jnp.where(active, diff, 0.)
    ratio = jnp.exp(diff)
    approx_kl = masked_mean(jnp.expm1(diff) - diff, active)
    clip_frac = masked_mean((jnp.abs(ratio - 1) > a.clip).astype(jnp.float32), active)
    adv = sample["advantage"]
    surrogate = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - a.clip, 1 + a.clip) * adv)
    policy_loss = -masked_mean(surrogate, active)
    entropy = masked_mean(-(jnp.exp(logp) * logp).sum(-1), active)
    value_loss = masked_mean(jnp.square(pred["critic"].astype(jnp.float32) - sample["returns"]), learner)
    log_outcome = jax.nn.log_softmax(pred["outcome"].astype(jnp.float32))
    outcome_loss = masked_mean(-(sample["outcome_target"] * log_outcome).sum(-1), learner)
    search_loss = masked_mean(jnp.square(pred["v"].astype(jnp.float32) - sample["v_target"]), learner)
    other_action = jnp.flip(action, 1)
    other_live = jnp.flip(live, 1)
    move = optax.softmax_cross_entropy_with_integer_labels(pred["move"].astype(jnp.float32), other_action // 2)
    fire = optax.sigmoid_binary_cross_entropy(pred["fire"].astype(jnp.float32),
                                              (other_action % 2).astype(jnp.float32))
    move_loss = masked_mean(move, learner & other_live)
    fire_loss = masked_mean(fire, learner & other_live)
    death = sample["death"]
    labels = jnp.stack((death, jnp.flip(death, 1)), -1).astype(jnp.float32)
    valid = (learner & sample["horizon"][:, None])[..., None] & jnp.stack((live, other_live), -1)
    bce = optax.sigmoid_binary_cross_entropy(pred["death"].astype(jnp.float32), labels)
    death_loss = masked_mean(bce, valid)
    aux = (a.value_coef * value_loss + a.outcome_coef * outcome_loss + a.search_coef * search_loss
           + a.action_coef * (move_loss + fire_loss) + a.death_coef * death_loss)
    total = aux if heads_only else policy_loss - entropy_coef * entropy + aux
    return total, dict(policy=policy_loss, critic=value_loss, entropy=entropy, outcome=outcome_loss,
                       search=search_loss, move=move_loss, fire=fire_loss, death=death_loss,
                       approx_kl=approx_kl, clip_frac=clip_frac)


def rollout_report(buf, layout):
    """Counts per block for the learner's seat: rounds by result, learner decisions, entropy sum."""
    done = buf["done"]
    seat0 = buf["result"][..., 0]
    learner_seat = jnp.take_along_axis(buf["result"], buf["seat"][..., None], -1)[..., 0]
    active = buf["learner"] & buf["live"]
    out = {}
    spans = [("self", 0, layout.self_n)] + [(f"block{i}", lo, hi) for i, (lo, hi) in enumerate(layout.blocks)]
    for name, lo, hi in spans:
        res = (seat0 if name == "self" else learner_seat)[:, lo:hi]
        d = done[:, lo:hi]
        out[name] = jnp.stack([(d & (res == c)).sum() for c in range(4)])
    out["decisions"] = active.sum()
    out["entropy"] = jnp.where(active, buf["entropy"], 0.).sum()
    out["rounds"] = done.sum()
    returns = buf["value"]
    out["value_mean"] = masked_mean(returns, active)
    return out


# ---------------------------------------------------------------- uploads

class Uploader:
    def __init__(self, a, out):
        self.a, self.out = a, out
        self.api = None
        self.thread = None
        self.last = time.monotonic()
        if a.hf_repo:
            try:
                from huggingface_hub import HfApi
                api = HfApi()
                api.whoami()
                self.api = api
            except Exception as exc:  # no login: keep training, say so once
                print(f"Hugging Face upload disabled: {exc}", flush=True)

    def maybe(self, files, force=False):
        if self.api is None or (self.thread and self.thread.is_alive()):
            return
        if not force and time.monotonic() - self.last < self.a.upload_every:
            return
        self.last = time.monotonic()
        prefix = self.a.hf_prefix.strip("/")

        def run():
            for f in files:
                try:
                    self.api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{prefix}/{f.name}".lstrip("/"),
                                         repo_id=self.a.hf_repo, repo_type="dataset")
                except Exception as exc:
                    print(f"upload of {f.name} failed: {exc}", flush=True)

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def close(self):
        if self.thread:
            self.thread.join()


# ---------------------------------------------------------------- main

def main(argv=None):
    a = arguments(argv)
    if a.compile_cache:
        jax.config.update("jax_compilation_cache_dir", a.compile_cache)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.resume and (out / "last.pkl").exists():
        raise FileExistsError(f"{out} has last.pkl: use --resume or another --out")
    print("devices", jax.devices(), flush=True)
    bank = jsim.device_bank(jsim.bank_from_jsonl(a.mazes, a.maze_limit or None, np.float32))
    print(f"{bank['planes'].shape[0]} mazes", flush=True)

    decisions = entropy_steps = update = rounds = 0
    saved = None
    if a.resume:
        with (out / "last.pkl").open("rb") as f:
            saved = pickle.load(f)
        cfg = tnet.NetConfig(**saved["config"])
        params, ema, stats = saved["params"], saved["ema"], saved["stats"]
        decisions, entropy_steps, update, rounds = (saved[k] for k in ("decisions", "entropy_steps", "update",
                                                                       "rounds"))
        start_decisions = saved["start_decisions"]
    elif a.init_from:
        cfg, weights, data = load_torch(a.init_from, "policy")
        params, stats = jnet.from_torch(weights, cfg)
        ema = jnet.from_torch(data["ema"], cfg)[0] if data.get("ema") is not None else params
        decisions = int(data.get("decisions", 0))
        entropy_steps = int(data.get("entropy_decay_steps", 0))
        start_decisions = decisions
        del data, weights
    else:
        cfg = tnet.PRESETS[a.net]
        params, stats = jnet.init(cfg, jax.random.PRNGKey(a.seed))
        ema = params
        start_decisions = 0
    # Fresh buffers each: the update donates params, which must not be shared with the EMA or the snapshots.
    params, ema, stats = (jax.tree.map(lambda v: jnp.array(v, copy=True), t) for t in (params, ema, stats))
    copy = lambda tree: jax.tree.map(lambda v: jnp.array(v, copy=True), tree)

    # League: frozen rivals, then snapshot slots.
    rival_specs = [parse_rival(r) for r in a.rival]
    shares = [s for _, _, s in rival_specs] + [a.snapshot_share / a.snapshots] * a.snapshots
    layout = Layout(a.envs, shares)
    rival_cfgs, rivals, names = [], [], []
    for name, path, _ in rival_specs:
        rcfg, rw, _ = load_torch(path, a.rival_weights)
        rp, rs = jnet.from_torch(rw, rcfg)
        rival_cfgs.append(rcfg)
        rivals.append([rp, rs])
        names.append(name)
    snapshot_slots = list(range(len(rivals), len(rivals) + a.snapshots))
    snapshot_names = saved["snapshot_names"] if saved else [f"snapshot-{update}"] * a.snapshots
    for j in range(a.snapshots):
        rival_cfgs.append(cfg)
        if saved:
            rivals.append([jax.tree.map(jnp.asarray, saved["snapshots"][j][0]),
                           jax.tree.map(jnp.asarray, saved["snapshots"][j][1])])
        else:
            rivals.append([copy(params), stats])
        names.append(snapshot_names[j])
    trainer = Trainer(a, cfg, bank, layout, rival_cfgs)
    opt_state = (jax.tree.map(jnp.asarray, saved["opt_state"]) if saved else trainer.optimizer.init(params))
    key = jax.random.PRNGKey(a.seed + 7919 * update)
    key, k_world = jax.random.split(key)
    world = trainer.new_world(k_world)
    print(f"{cfg}: {jnet.parameter_count(params):,} parameters; {a.envs} environments: self-play "
          f"{layout.self_n}, " + ", ".join(f"{n} {hi - lo}" for n, (lo, hi) in zip(names, layout.blocks)),
          flush=True)

    t0 = time.monotonic()
    # Burn-in reuses the rollout program (one compile): whole rollouts, buffers discarded.
    for _ in range(math.ceil(a.burn_in / a.rollout)):
        world, *_ = trainer.rollout(params, stats, world, [tuple(r) for r in rivals])
    jax.block_until_ready(world)
    print(f"burn-in {math.ceil(a.burn_in / a.rollout) * a.rollout} frames (compile included) "
          f"{time.monotonic() - t0:.1f} s", flush=True)
    warm_start = update if a.resume else 0
    uploader = Uploader(a, out)
    deadline = time.monotonic() + a.hours * 3600 if a.hours else None
    exports = sorted(out.glob("policy-*m.pt"), key=lambda p: p.stat().st_mtime)
    with (out / "log.jsonl").open("a") as log:
        while decisions < a.steps and (not a.max_updates or update < a.max_updates):
            t_start = time.monotonic()
            key, k_roll, k_upd, k_stats = jax.random.split(key, 4)
            world["key"] = k_roll
            world, buf, data, report = trainer.rollout(params, stats, world, [tuple(r) for r in rivals])
            report = host(report)
            t_roll = time.monotonic()
            gained = int(report["decisions"])
            entropy = float(report["entropy"]) / max(gained, 1)
            phase = update - warm_start
            heads_only = bool(a.init_from) and not a.resume and phase < a.warm_heads
            ramp = 1.0
            if a.init_from and not a.resume and phase < a.warm_heads + a.warm_ramp:
                ramp = 0.0 if heads_only else (phase - a.warm_heads + 1) / a.warm_ramp
            lr = a.lr * max(a.lr_floor, 1 - decisions / a.lr_steps)
            lr_now = lr if heads_only else lr * ramp      # heads-only: the trunk is frozen by stop_gradient
            coef = a.entropy * max(a.entropy_min, 1 - entropy_steps / a.lr_steps)
            if a.init_from and not a.resume and a.warm_heads and phase == a.warm_heads:
                opt_state = trainer.optimizer.init(params)
            if entropy >= a.entropy_floor:
                entropy_steps += gained
            params, opt_state, metrics = trainer.update(params, opt_state, stats, buf, data, k_upd,
                                                        jnp.float32(lr_now), jnp.float32(coef), heads_only)
            stats = trainer.update_stats(stats, buf, data, k_stats)
            ema = jax.tree.map(lambda e, p: a.ema * e + (1 - a.ema) * p, ema, params)
            metrics = {k: float(v) for k, v in host(metrics).items()}
            t_upd = time.monotonic()
            update += 1
            decisions += gained
            rounds += int(report["rounds"])
            row = dict(update=update, learner_decisions=decisions, rounds=rounds, rollout_decisions=gained,
                       rollout_seconds=t_roll - t_start, update_seconds=t_upd - t_roll,
                       rollout_decisions_s=gained / (t_roll - t_start), env_frames_s=a.envs * a.rollout /
                       (t_upd - t_start), lr=lr_now, entropy_coef=coef, rollout_entropy=entropy,
                       entropy_decay_steps=entropy_steps, heads_only=heads_only,
                       results=dict(self=dict(zip(RESULTS, report["self"].tolist())),
                                    **{names[i]: dict(zip(RESULTS, report[f"block{i}"].tolist()))
                                       for i in range(len(names))}),
                       losses=metrics)
            if a.snapshots and phase >= a.warm_heads + a.warm_ramp and update % a.snapshot_every == 0:
                slot = snapshot_slots[(update // a.snapshot_every) % a.snapshots]
                rivals[slot] = [copy(params), stats]
                names[slot] = f"snapshot-{update}"
                row["snapshot"] = names[slot]
            print(json.dumps(row), file=log, flush=True)
            print(f"update {update}: {decisions:,} decisions, {rounds:,} rounds, "
                  f"{row['env_frames_s']:,.0f} env-frames/s (rollout {row['rollout_seconds']:.1f} s, "
                  f"update {row['update_seconds']:.1f} s), kl {metrics['approx_kl']:.4f}"
                  f"{' stopped' if metrics['kl_stopped'] else ''}, entropy {entropy:.3f}", flush=True)
            final = decisions >= a.steps or (a.max_updates and update >= a.max_updates) or \
                (deadline and time.monotonic() > deadline)
            if update % a.save_every == 0 or final:
                millions = f"{decisions // 1000000}.{decisions % 1000000:06d}".rstrip("0").rstrip(".")
                import torch
                export = out / f"policy-{millions}m.pt"
                extra = dict(decisions=decisions, entropy_decay_steps=entropy_steps,
                             trainer="jppo", outcome_head=a.outcome, start_decisions=start_decisions)
                torch.save(torch_payload(cfg, host(params), host(ema), host(stats), extra), export.with_suffix(".tmp"))
                export.with_suffix(".tmp").replace(export)
                exports.append(export)
                state = dict(config=asdict(cfg), params=host(params), ema=host(ema), stats=host(stats),
                             opt_state=host(opt_state), decisions=decisions, entropy_steps=entropy_steps,
                             update=update, rounds=rounds, start_decisions=start_decisions, args=vars(a),
                             snapshots=[(host(rivals[s][0]), host(rivals[s][1])) for s in snapshot_slots],
                             snapshot_names=[names[s] for s in snapshot_slots])
                with (out / "last.tmp").open("wb") as f:
                    pickle.dump(state, f)
                (out / "last.tmp").replace(out / "last.pkl")
                while len(exports) > a.keep:
                    exports.pop(0).unlink(missing_ok=True)
                uploader.maybe([export, out / "log.jsonl"], force=bool(final))
            if final:
                break
    uploader.close()


if __name__ == "__main__":
    main()
