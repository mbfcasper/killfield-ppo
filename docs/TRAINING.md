# How T1.0 was trained

T1.0 is the end of one line of networks. Each version below started from the one before it, either by resuming that
run's full state (weights, optimiser, league) or from its weights with a fresh optimiser. Decision counts are
cumulative from R3.0; a decision is one button choice of one learning tank in one frame.

## The lineage

| Version | Starts from | What it changed | Handed on at |
|---|---|---|---|
| R2.0 | nothing | trained from scratch by imitation (`src/timit.py`): the recorded buttons of Neon 3, Neon 3 aggressive, Hybrid and V6N in 8,412 arena record files, about 224 million training rows; the value heads learn the round results | |
| R2.1 | R2.0 | PPO league with frozen R1.1 and Neon 3 / Neon 3 aggressive as fixed rivals (run on CPU workers beside the GPU simulation) | 2.0B, later a frozen rival |
| R3.0 | R2.0 | PPO league without any other player's bot: self-play, 8 snapshot slots, frozen R2.1 and R2.0 | 1.07B |
| T0.0 | R3.0 at 1.07B | observation contract 2 (`src/tobs.py`); network widened from 1088 to 2176 units and from 5 + 4 to 6 + 5 blocks by `src/widen.py` (new weights start at zero, so the outputs are unchanged) | 1.243B |
| T0.1 | T0.0's run state | a 20B-decision schedule: learning rate 8e-5 decaying to 1.5e-5, entropy 0.004 | 1.331B |
| T0.2 | T0.1 at 1.331B | gated LayerNorm in every block (`widen.py --gated-norm`, gates at zero, same outputs): 115,205,519 parameters; fresh optimiser and league (frozen R2.1, R2.0, R3.0) | 5.205B |
| T0.3 | T0.2 at 5.205B | four GPUs; T0.2 at 5.20B joins the frozen rivals | 9.195B |
| T0.4 | T0.3's run state | minibatch 16,384 per GPU, in two accumulated chunks | 9.458B |
| T0.5 | T0.4's run state | asynchronous ranks: each GPU collects its own environments and runs its own PPO update, then pushes its weight change to the shared policy | 15.025B |
| T0.6 | T0.5 at 15.025B | rewards for double KO (-0.30), late wins (0.85) and undecided rounds (-0.5); 5 % of rounds start from trap states harvested from T0.5's self-play (`src/ttrapbank.py`); T0.5's EMA as a frozen anchor | 20.71B |
| T0.7 | T0.6 at 20.71B | observation contract 3 (maze topology inputs, `src/ttopo.py`, added by `widen.py --topology` with zero columns), 192-frame rollouts | dropped: fell behind T0.6 |
| T0.8 | T0.6 at 20.71B (contract 3) | T0.7's recipe with a lower learning rate | 22.75B, its EMA a frozen rival |
| T0.9 | T0.6 at 20.71B (contract 3) | T0.8's EMA as a fourth frozen rival, lambda 0.985; later 8 GPUs | 29.49B |
| **T1.0** | T0.9 at 29.49B | the topology inputs cut out again (back to contract 2, `scripts/t1.0-run/t09-to-t10.py`), after an ablation found they did not change the strength; everything else continues | **34.67B**, the last save that survived |

The topology inputs were removed because, with them replaced by their training mean, T0.9 played as well as before
(win minus loss +0.4 points, 95 % interval -2.8 to +3.6, against the T0.5 parent and T0.8).

The runs used rented machines with 2 to 8 GPUs (RTX 4090, RTX 5090 and RTX 5080), from 2026-11-24 to 2026-11-29.

## The T1.0 run

`scripts/t1.0-run/switch-t10.sh` stopped T0.9 right after a save, converted that save with `t09-to-t10.py --check`,
checked that the result loads as a resume would (`t10-load-check.py`), and started the watchdog
`start-t06.sh single` (settings in `T0.6.env`) on the new run folder. The watchdog restarts the trainer after a crash
and passes:

```bash
torchrun --nnodes=1 --nproc_per_node=8 src/tppo2.py --out runs/T1.0 --save-every 15 --compile \
    --resume --rollout 192 --lam .985 --minibatch 32768 --snapshot-every 96 --steps 50000000000 \
    --lr 3.0e-5 --lr-steps 5e10 --entropy .0020 --entropy-min .20 --lr 6.5e-5
```

`--resume` reads every other argument from the saved run state, which T1.0 took over from T0.9 (the run's first
arguments are the `initial` array in `start-t06.sh`: gamma 0.999, `--net root`, `--envs 4096`, target KL 0.010,
gradient clip 1.0, value coefficient 0.25, `--double-ko -.30 --late-win .85 --undecided -.5`, `--outcome-head public`,
`--league .50 --pool 5`, the frozen rivals, the trap-state options and `--milestone-every 2e8`). The last `--lr` wins:
the watchdog sets the base rate to 8.125e-6 per rank times 8 ranks. The environment variables `KF_*` in `T0.6.env`
switch on the CUDA frame kernels, the asynchronous ranks (`KF_ASYNC_RANKS=1`, staleness `8:24` for T1.0), bf16 rivals
and compile.

Settings changed while the run was going are read from `runs/T1.0/overrides.json` at every update. For T1.0 it held:

```json
{"entropy": 0.0028, "double_ko": -0.35, "undecided": -0.55, "lr": 6.5e-05, "entropy_min": 0.43}
```

`t09-ending.py` lowered `lr` there to 5.2e-5 at 34.0B and to 4.2e-5 at 35.5B (after the 34.67B save). The run would
have stopped at 38.05B; the rented host went offline at about 35.6B, and the newest save that had been uploaded is
the 34.67B milestone published here.

What you need besides this repository to run it again:

- a maze dump: `node src/dump_engine.mjs mazes --wasm kf_engine.wasm --seeds 1000000-1049999 --out mazes50k.jsonl`
  (the engine WebAssembly file from the Killfield repository);
- a starting checkpoint with its run state (T1.0's file holds the policy, the EMA and the counters, not the optimiser
  or the league); to train from T1.0 start a new run with `--init-from killfield-T1.0-34.67B.pt` and the `initial`
  arguments;
- the frozen rivals and the trap bank, which are not published; leave them out or use your own;
- GPUs with CUDA, PyTorch and CuPy (the CUDA kernels in `src/tkern.py` are compiled at start-up).

`python3 src/tppo2.py --smoke` runs a short check on the CPU.

## The log

`logs/T1.0-log.jsonl` has one row per PPO update of the T1.0 run, 29.50B to 35.07B decisions (the rows after the
34.67B save are of weights that were lost). Useful fields: `learner_decisions`, `losses`, `lr`, `rollout_entropy`,
`approx_kl`, `rivals` (per rival: `results` = wins, losses, double KOs, undecided rounds for this update, from
rank 0) and `results_seat0`. Rival paths in it are the rented machine's.
