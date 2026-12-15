"""PPO on the tensor simulation: simulation, features, policy and optimiser all on one device.

    python3 src/tppo.py --mazes mazes.jsonl --out runs/NAME --device cuda --envs 8192 --steps 2e9
    python3 src/tppo.py --mazes mazes.jsonl --out runs/smoke --device cpu --envs 64 --rollout 32 --steps 20000

Every environment is one round of the duel (src/tsim.py) on a maze from the bank. Both seats see the
egocentric features of src/tfeat.py and press one of the 18 button actions each frame.

- Self-play: in most environments both seats are the learner, and both streams train.
- League: in a fraction of the environments (--league) one seat is a frozen earlier snapshot of the
  learner; only the learner's stream trains there, and its results are the run's progress measure.
- A round ends when it is scored (75 steps after the last death) or at --cap frames (a draw).
  Rewards, at the end only: a win is +1 up to 10 s, then falls with log time to +0.5 at the cap; a
  loss -1; a double KO -0.1; a draw -1 for both (the public engine has no draw, a stalled round only
  burns frames, so stalling must not look safe).
- PPO with GAE(gamma, lambda), advantage normalisation, a linear learning-rate decay over --steps
  counted across resumes, and the policy loss masked to frames in which the seat was alive.

Steps are agent decisions: one frame of one seat that trains. Writes log.jsonl and checkpoints to
--out; `--resume` continues from the last checkpoint. Nothing here runs on the Mac.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from tfeat import BULLET, SCALARS, observe, update_paths
from tsim import FPS, MazeBank, SLOTS, TensorSim

ACTIONS = 18


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a, self.b = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x):
        return x + self.b(F.relu(self.a(F.relu(x))))


class Policy(nn.Module):
    """Scalars and a set of bullets -> 18 action logits and a value."""

    def __init__(self, width=512, blocks=3, bullet_width=96):
        super().__init__()
        self.config = dict(width=width, blocks=blocks, bullet_width=bullet_width, scalars=SCALARS, bullet=BULLET)
        self.bullet_net = nn.Sequential(nn.Linear(BULLET, bullet_width), nn.ReLU(),
                                        nn.Linear(bullet_width, bullet_width), nn.ReLU())
        self.fuse = nn.Linear(SCALARS + 2 * bullet_width, width)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(blocks)))
        self.actor, self.critic = nn.Linear(width, ACTIONS), nn.Linear(width, 1)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.orthogonal_(self.critic.weight, 1.0)

    def forward(self, scalars, bullets, mask):
        b = self.bullet_net(bullets)
        m = mask[..., None]
        mean = (b * m).sum(-2) / m.sum(-2).clamp(min=1)
        peak = torch.where(m, b, torch.full_like(b, -1e9)).amax(-2)
        peak = torch.where(mask.any(-1, keepdim=True), peak, torch.zeros_like(peak))
        h = F.relu(self.blocks(self.fuse(torch.cat((scalars, mean, peak), -1))))
        return self.actor(h), self.critic(h)[..., 0]


def win_reward(frames, cap):
    """+1 for a win within 10 s, falling with log time to +0.5 at the cap."""
    t = frames.clamp(min=1).to(torch.float32) / (10 * FPS)
    late = 1.0 - 0.5 * torch.log(t.clamp(min=1.0)) / math.log(cap / (10 * FPS))
    return late.clamp(0.5, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mazes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--steps", type=float, default=2e9, help="agent decisions for the whole lineage")
    ap.add_argument("--cap", type=int, default=900, help="frames before a round is a draw")
    ap.add_argument("--league", type=float, default=0.25)
    ap.add_argument("--pool", type=int, default=8)
    ap.add_argument("--snapshot-every", type=int, default=50, help="updates between snapshots")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--maze-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    bank = MazeBank.from_jsonl(args.mazes, args.maze_limit or None)
    n, T = args.envs, args.rollout
    sim = TensorSim(n, bank, device=device, dtype=torch.float32, seed=args.seed)
    sim.reset()
    for start in range(0, n, 1024):
        update_paths(sim, sim.env_ids[start:start + 1024])

    policy = Policy(args.width, args.blocks).to(device)
    optimiser = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    rival = Policy(args.width, args.blocks).to(device)
    pool, done_steps, update = [], 0, 0
    checkpoint = out / "last.pt"
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        policy.load_state_dict(state["policy"])
        optimiser.load_state_dict(state["optimiser"])
        pool, done_steps, update = state["pool"], state["steps"], state["update"]
    params = sum(p.numel() for p in policy.parameters())
    print(f"policy {params} parameters, {len(bank)} mazes, {n} envs x {T} frames, device {device}", flush=True)

    # In a league environment one seat is the frozen rival; elsewhere both seats learn.
    league = torch.zeros(n, dtype=torch.bool, device=device)
    league[: int(n * args.league)] = True
    rival_seat = (torch.arange(n, device=device) % 2)
    learner = torch.ones(n, 2, dtype=torch.bool, device=device)
    learner[league, rival_seat[league]] = False
    A = 2 * n
    log = open(out / "log.jsonl", "a")
    tally = torch.zeros(5, device=device)          # league rounds: win, loss, double, draw, frames
    tally_all = torch.zeros(4, device=device)      # every round: decided, double, draw, frames

    buf_s = torch.zeros(T, A, SCALARS, device=device)
    buf_b = torch.zeros(T, A, SLOTS, BULLET, device=device)
    buf_m = torch.zeros(T, A, SLOTS, dtype=torch.bool, device=device)
    buf_a = torch.zeros(T, A, dtype=torch.long, device=device)
    buf_logp, buf_v, buf_r = (torch.zeros(T, A, device=device) for _ in range(3))
    buf_done = torch.zeros(T, A, dtype=torch.bool, device=device)
    buf_alive = torch.zeros(T, A, dtype=torch.bool, device=device)

    while done_steps < args.steps:
        started = time.time()
        use_rival = len(pool) > 0 and bool(league.any())
        if use_rival:
            rival.load_state_dict(pool[torch.randint(len(pool), (1,)).item()])
        with torch.no_grad():
            for t in range(T):
                scalars, bullets, mask = observe(sim)
                s, b, m = scalars.view(A, -1), bullets.view(A, SLOTS, -1), mask.view(A, SLOTS)
                logits, value = policy(s, b, m)
                if use_rival:
                    rows = (~learner).view(A)
                    logits[rows] = rival(s[rows], b[rows], m[rows])[0]
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                buf_s[t], buf_b[t], buf_m[t], buf_a[t] = s, b, m, action
                buf_logp[t], buf_v[t] = dist.log_prob(action), value
                buf_alive[t] = (sim.alive & ~sim.frozen[:, None]).view(A)

                scored = sim.step(action.view(n, 2))
                draw = ~scored & ~sim.frozen & (sim.frame >= args.cap)
                over = scored | draw
                reward = torch.zeros(n, 2, device=device)
                if bool(over.any()):
                    win = win_reward(sim.frame, args.cap)
                    for seat in (0, 1):
                        won, lost = scored & (sim.winner == seat), scored & (sim.winner == 1 - seat)
                        reward[:, seat] = torch.where(won, win, reward[:, seat])
                        reward[:, seat] = torch.where(lost, -1.0, reward[:, seat])
                    reward = torch.where((scored & (sim.winner == 2))[:, None], -0.1, reward)
                    reward = torch.where(draw[:, None], -1.0, reward)
                    mine = 1 - rival_seat
                    lg = over & league
                    tally[0] += (lg & scored & (sim.winner == mine)).sum()
                    tally[1] += (lg & scored & (sim.winner == rival_seat)).sum()
                    tally[2] += (lg & scored & (sim.winner == 2)).sum()
                    tally[3] += (lg & draw).sum()
                    tally[4] += sim.frame[lg].sum()
                    tally_all += torch.stack(((scored & (sim.winner < 2)).sum(), (scored & (sim.winner == 2)).sum(),
                                              draw.sum(), sim.frame[over].sum())).to(tally_all.dtype)
                    ids = over.nonzero()[:, 0]
                    sim.reset(ids)
                    update_paths(sim, ids)
                buf_r[t], buf_done[t] = reward.view(A), over.repeat_interleave(2)

            scalars, bullets, mask = observe(sim)
            last_value = policy(scalars.view(A, -1), bullets.view(A, SLOTS, -1), mask.view(A, SLOTS))[1]
            adv = torch.zeros(T, A, device=device)
            running = torch.zeros(A, device=device)
            for t in reversed(range(T)):
                next_value = last_value if t == T - 1 else buf_v[t + 1]
                live = (~buf_done[t]).float()
                delta = buf_r[t] + args.gamma * next_value * live - buf_v[t]
                running = delta + args.gamma * args.lam * live * running
                adv[t] = running
            returns = adv + buf_v

        trains = learner.view(A)[None, :].expand(T, A).reshape(-1)        # the rival's stream never trains
        acts = (buf_alive.view(-1) & trains).float()                      # the policy loss needs a live tank
        flat = lambda x: x.reshape(T * A, *x.shape[2:])
        fs, fb, fm, fa = flat(buf_s), flat(buf_b), flat(buf_m), flat(buf_a)
        flogp, fadv, fret = flat(buf_logp), flat(adv), flat(returns)
        frac = min(1.0, done_steps / args.steps)
        lr = args.lr * (1.0 - frac)
        for group in optimiser.param_groups:
            group["lr"] = lr
        stats = torch.zeros(4, device=device)
        size = T * A // args.minibatches
        for _ in range(args.epochs):
            perm = torch.randperm(T * A, device=device)
            for k in range(args.minibatches):
                idx = perm[k * size:(k + 1) * size]
                logits, value = policy(fs[idx], fb[idx], fm[idx])
                dist = torch.distributions.Categorical(logits=logits)
                w_act, w_val = acts[idx], trains[idx].float()
                a = fadv[idx]
                mean = (a * w_act).sum() / w_act.sum().clamp(min=1)
                std = (((a - mean) ** 2 * w_act).sum() / w_act.sum().clamp(min=1)).sqrt()
                a = (a - mean) / (std + 1e-8)
                ratio = torch.exp(dist.log_prob(fa[idx]) - flogp[idx])
                surrogate = torch.minimum(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
                policy_loss = -(surrogate * w_act).sum() / w_act.sum().clamp(min=1)
                value_loss = (((value - fret[idx]) ** 2) * w_val).sum() / w_val.sum().clamp(min=1)
                entropy = (dist.entropy() * w_act).sum() / w_act.sum().clamp(min=1)
                loss = policy_loss + 0.5 * value_loss - args.entropy * (1.0 - frac) * entropy
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimiser.step()
                stats += torch.stack((policy_loss.detach(), value_loss.detach(), entropy.detach(),
                                      ((ratio - 1).abs() > args.clip).float().mean()))
        stats /= args.epochs * args.minibatches

        update += 1
        gained = int(trains.sum().item())
        done_steps += gained
        seconds = time.time() - started
        row = {"update": update, "steps": done_steps, "steps_per_s": round(gained / seconds),
               "frames_per_s": round(n * T / seconds), "lr": lr, "policy_loss": stats[0].item(),
               "value_loss": stats[1].item(), "entropy": stats[2].item(), "clip_fraction": stats[3].item()}
        rounds = tally[:4].sum().item()
        if rounds:
            row.update(league_rounds=int(rounds), league_win=tally[0].item() / rounds, league_loss=tally[1].item() / rounds,
                       league_double=tally[2].item() / rounds, league_draw=tally[3].item() / rounds,
                       league_frames=tally[4].item() / rounds)
        every = tally_all[:3].sum().item()
        if every:
            row.update(rounds=int(every), decided=tally_all[0].item() / every, double=tally_all[1].item() / every,
                       draw=tally_all[2].item() / every, frames=tally_all[3].item() / every)
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        tally.zero_()
        tally_all.zero_()

        if update % args.snapshot_every == 0 or (not pool and update >= 1):
            pool.append({k: v.detach().clone() for k, v in policy.state_dict().items()})
            pool = pool[-args.pool:]
        if update % args.save_every == 0 or done_steps >= args.steps:
            torch.save({"policy": policy.state_dict(), "optimiser": optimiser.state_dict(), "pool": pool,
                        "steps": done_steps, "update": update, "config": policy.config, "args": vars(args)}, checkpoint)
            torch.save({"policy": policy.state_dict(), "config": policy.config, "steps": done_steps},
                       out / f"policy-{done_steps // 1_000_000:06d}m.pt")
    log.close()


if __name__ == "__main__":
    main()
