# Adapting the Killfield networks

A guide for taking this code and these checkpoints further: running a version as a bot, training on from it,
changing the game, adding opponents and shipping a smaller model. Each instruction is marked:

- **[checked]**: run for this release on a CPU-only Linux test machine (Python 3.13, PyTorch CPU, Node 22.24),
  December 2026;
- **[record]**: how it was done during training, taken from the run records and the scripts in this repository, not
  run again for this release;
- **[not verified]**: what the code says, not run by anyone in this form.

No GPU was available for the checks. Nothing marked [checked] says anything about speed on a GPU.

## 0. Setup

```bash
python3 -m venv venv && venv/bin/pip install torch numpy        # + cupy-cuda12x on a CUDA machine
curl -L -o kf_engine.wasm https://raw.githubusercontent.com/Cichlider/killfield/0ccc4ab/viewer/kf_engine.wasm
```

- Node 22 or newer runs the `.mjs` tools. [checked]
- `kf_engine.wasm` is the game engine. `src/tsim.py` is a port of its commit `0ccc4ab`, and the file there is
  byte-identical to the one on the Killfield repository's `main` as of 2026-12-14. [checked]
- The checkpoints and bot builds are release assets, one release per version, and the opponents, trap bank and maze
  dump of the T0.x runs are in the release `league-inputs` (`models/README.md` lists them all).

## 1. Run a version as a bot

### 1.1 Which observation contract a version reads

| Versions | Contract | Network | Loading with this code |
|---|---|---|---|
| R0.0 to R3.0 | 1 | 24.5M parameters | migrate first (1.2) |
| T0.0 to T0.6, T1.0 | 2 | 115.2M | as it is |
| T0.7, T0.8, T0.9 | 3 (adds maze topology inputs) | 115.2M | as it is; set `KF_OBS_VERSION=3` wherever observations are built |

### 1.2 Load a checkpoint in PyTorch

```python
import sys, torch
sys.path.insert(0, "src")
import tppo2

state = torch.load("killfield-T1.0-34.67B.pt", map_location="cpu", weights_only=False, mmap=True)
net = tppo2.model_from(state, "cpu", prefer_ema=True)   # the EMA; prefer_ema=False gives the raw policy
```

- **[checked]** This loads T1.0 (115,205,519 parameters), T0.6 and T0.8 (contract 3, 115,231,631 parameters).
- **Contract 1 (the R versions).** `model_from` refuses them ("Observation contract version mismatch"). Migrate them
  first; the network computes the same function on the new contract, whose added inputs start with zero weights:

  ```bash
  python3 src/widen.py killfield-R2.1-2.001B.pt R2.1-v2.pt --migrate-only
  ```

  [checked] for R1.0 and R2.1; both then load, with 24,496,772 parameters.
- `weights_only=False` unpickles the file, which can run code. Load only files whose SHA-256 matches the release's
  `SHA256SUMS`.

The network reads observations from `src/tfeat2.py` (`FeatureState(sim).observe(sim)`) on a `src/tsim.py`
`TensorSim`, and returns logits over the 18 buttons (`tobs.ACTIONS`), a value, the outcome heads and auxiliary
heads (`src/tnet.py`, `Network.forward`).

### 1.3 Play two checkpoints in the training simulation

```bash
node src/dump_engine.mjs mazes --wasm kf_engine.wasm --seeds 2000000-2001999 --out eval-mazes.jsonl
python3 src/teval.py killfield-T1.0-34.67B.pt --mazes eval-mazes.jsonl --device cuda \
    --opponent T0.6=killfield-T0.6-20.709B.pt --rounds 2000 --envs 1000 --out result.json
```

- The mazes dump is [checked] (200 mazes).
- Round `g` is played on maze row `g // 2`, with the evaluated network in seat `g % 2`. So two evaluations with the
  same arguments are paired by maze and seat.
- The opponent must read the same contract as the evaluated network. Use `--greedy` for argmax play and
  `--move-mode joint:0.25` for the browser bot's sampling.
- A round still undecided after `--cap` frames (default 900) counts as undecided.
- The features are slow on a CPU (seconds per frame), so use `--device cuda`.

[checked] as a functional test on a CPU: T1.0 against T0.6, `--rounds 4 --envs 4 --cap 150 --device cpu`, finished
in 219 s and wrote its result file. The 150-frame cap left most rounds undecided, so it says nothing about strength.

### 1.4 Play exported browser bots against each other in Node

The release zips (`kfbot-*.zip`) hold exported bots: `bot.mjs`, `kfbot.wasm`, `kfnet.bin` and `kfnet.json`.
`scripts/play_wasm.mjs` plays two of them on the engine, headless:

```bash
unzip kfbot-T1.0-34.7B-int8bf16.zip && unzip kfbot-T0.5-15.0B-int8.zip
node scripts/play_wasm.mjs --engine kf_engine.wasm --left kfbot-T1.0-34.7B-int8bf16 \
    --right kfbot-T0.5-15.0B-int8 --seeds 1-100 --rounds 1 --temperature 0.25 --search
```

[checked], 16 rounds in all:
- T1.0 bf16 against T1.0 int8 + bf16;
- T1.0 int8 + bf16 against the T0.5 build, whose older `bot.mjs` works with the script.

In the 8-round run that counted them, both bots had 0 observer desyncs: their own copy of the game always matched
the engine. Mean time per decision on that CPU: 34 ms (bf16), 22-24 ms (int8 + bf16), 22-23 ms (T0.5 int8).

The bot module's own interface, for use in other code (`src/kfbot.mjs`):

- `createBot({seat, rngSeed, temperature, argmax, settle, safety})` returns a bot.
- `bot.act(ctx)` takes the public frame and returns a button from 0 to 17. The frame `ctx` is
  `{round, frame, mazeW, mazeH, walls, tanks: [{x, y, rotation, alive}] x 2, bullets: [{x, y}], seat, frozen}`, read
  from the engine's render buffer as `scripts/play_wasm.mjs` does.
- The bot keeps its own copy of the game, so it must see every frame, including frames where it is frozen or dead.
- `settle` and `safety` together are search step 1.
- In a page, `pagePolicy(renderBuffer, seat)` wraps the same bot and reads its settings from the URL (`?kf-temp=T`,
  `?kf-search=0|1`).

### 1.5 Export a checkpoint as a browser bot

```bash
node src/dump_engine.mjs traces --wasm kf_engine.wasm --seeds 500000-500049 --frames 900 --out traces.jsonl
python3 src/kfexport.py killfield-T1.0-34.67B.pt out/ --dtype bfloat16 --heads --version T1.0-34.7B \
    --traces traces.jsonl --samples 32
bash src/build_kfbot.sh out/kfbot.wasm         # Linux: wasi-sdk at $WASI_SDK_PATH (default /opt/wasi-sdk), rustc
python3 tests/test_net.py out/kfbot.wasm out/  # PyTorch against WebAssembly on the reference frames
```

- `kfexport.py` writes `kfnet.bin` and `kfnet.json`, plus `reference.json` when `--traces` is given. [checked] The
  command above rebuilt the released T1.0 bf16 `kfnet.bin` byte for byte (SHA-256 `73cfa682...`), with an
  identical `kfnet.json`.
- `--dtype` is `float16`, `float32`, `bfloat16` or `int8`. `--int8-profile FILE` gives each layer its own int8 mode,
  or bf16. `scripts/export/mix_from_bf16.py` turns a bf16 export into the int8 + bf16 mix of the T1.0 release.
  [record]
- `tests/test_net.py` compares the WebAssembly logits, outcome and value with PyTorch on the reference frames.
  [checked] on the re-export above with the released `kfbot.wasm`: argmax 128/128, mean KL 1.4e-5 on 32 fresh
  reference frames.
- `build_kfbot.sh` was [not verified] here: the test machine had no wasi-sdk. The release WASM files were built
  with it, some on Linux and some on Windows. `KF_WASM_CONTRACT=3` builds for contract-3 networks (the T0.8 and
  T0.9 bots).
- Contract-3 networks need a contract-3 `kfbot.wasm`. T1.0 and T0.5 / T0.6 use contract 2.

`src/build_kfbot_page.mjs` adds bots to a packaged single-file Killfield page that you supply; no page is included.

## 2. Continue training

### 2.1 From a published checkpoint

The published files hold the weights, the EMA and the decision counter, not the optimiser or the league. So
continue with `--init-from`: a fresh world, league and optimiser, with the weights, the EMA and the decision count
(and so the learning-rate schedule) carried over. `--resume --out RUN` needs a run folder with its `last.pt`
(3-6 GB, with the optimiser and league), and none is published.

A one-machine start, from the arguments the T0.6 to T1.0 runs used (`scripts/t1.0-run/start-t06.sh`, array
`initial`):

```bash
node src/dump_engine.mjs mazes --wasm kf_engine.wasm --seeds 1000000-1049999 --out mazes50k.jsonl
torchrun --nproc_per_node=NGPU src/tppo2.py --out runs/T1.0-next --init-from killfield-T1.0-34.67B.pt \
    --device cuda --mazes mazes50k.jsonl --net root --seed 7 --compile \
    --envs 4096 --sim-batch 4096 --forward-batch 4096 --rollout 192 --epochs 1 --minibatch 32768 \
    --stats-rows 65536 --gamma .999 --lam .985 --init-warmup 15 --warmup-ramp 25 \
    --steps 40e9 --lr 5.2e-5 --lr-steps 50e9 --lr-floor .15 --target-kl .010 --grad-clip 1.0 --value-coef .25 \
    --entropy .0028 --entropy-min .43 --entropy-floor .45 --double-ko -.35 --late-win .85 --undecided -.55 \
    --outcome-head public --league .50 --pool 5 --snapshot-every 96 --pfsp-floor .08 --milestone-every 2e8 \
    --save-every 15 --rival T0.6-ema.pt
```

With `--lr 5.2e-5 --lr-steps 50e9` the rate starts at 5.2e-5 x (1 - 34.67/50) = 1.6e-5, T1.0's own rate at its last
save. This exact command is [not verified]: no GPU was available. `python3 src/tppo2.py --smoke` (a tiny network, 32
environments, on the CPU) runs [checked] and is the quickest test that the trainer works on a machine.

- **Set the learning rate on purpose.** The rate applied is `lr * max(lr_floor, 1 - decisions / lr_steps)`, and
  T1.0's counter starts at 34.67B. With `--lr-steps` near the counter the rate sits at the floor; with a much larger
  `--lr-steps` it jumps back up. Restarting a converged run at a high rate made every branch worse (R2.x). [record]
- **Warm-up.** `--init-warmup N` first trains every head but the policy, with both trunks frozen, for N updates.
  `--warmup-ramp M` then raises the policy's learning rate over M updates. [record]
- **Rivals.** A `--rival` file plays with its `policy` weights and must be on the learner's contract (or converted,
  see 3.3). To use a checkpoint's EMA, cut it out as `start-t06.sh` does:
  `s = torch.load(path, ...); torch.save(dict(config=s["config"], contract_version=s["contract_version"],
  policy=s["ema"]), "T0.6-ema.pt")`. [record]
- **T1.0's own league.** The `league-inputs` release has T1.0's four frozen opponents (contract 3), its trap bank
  and its maze dump. To train as T1.0 did, set `KF_OBS_VERSION=3` (the contract-2 learner reads the first columns of
  each contract-3 observation) and pass `--rival R2.1-v3.pt --rival T0.2-v3.pt --rival T0.5-parent-ema-v3.pt
  --rival T0.8-ema-v3.pt --trap-bank T0.6-traps.pt --trap-source mixed --trap-share .05 --mazes mazes50k.jsonl`
  (the trap options in full are in `scripts/t1.0-run/start-t06.sh`). [record]
- **Pruning.** `--keep-policies N` keeps the newest N policy files in a single-process run; under `torchrun` prune
  the run folder yourself.
- **Trap starts.** `--trap-bank` (a file from `src/ttrapbank.py`) and `--trap-source file|online|mixed`
  (`--trap-share .05`) start some rounds from harvested dangerous states. `online` needs no file. Leave them out to
  start every round normally.
- **Live changes.** A run reads `RUN/overrides.json` at every update. Its keys are `entropy`, `entropy_min`, `lr`,
  `lr_floor`, `target_kl`, `league`, `pfsp_floor`, `double_ko`, `undecided`, `grad_clip`, `trap_share` and
  `trap_online_share` (`OVERRIDABLE` in `tppo2.py`). T1.0's entropy, rewards and learning-rate cuts were set this
  way. [record]

### 2.2 What a run needs [record]

| Run | Machine | Environments | Speed | Memory |
|---|---|---|---|---|
| R0.0 (24M) | 1 x A100 80 GB (Colab) | | 30,500 decisions/s; 130,000 rollout decisions/s after the fused frame kernels | |
| T0.2 (115M) | 2 x RTX 4090 | 16,384 per GPU | 66,600 decisions/s, 42 s per update (rollout not compiled) | 21-22 of 24 GB per GPU |
| T0.5 (115M) | 4 x RTX 4090 | asynchronous ranks | about 180,000 decisions/s compiled; about 65,000 without `--compile` and the rollout graph | |
| T0.6-T1.0 (115M) | 4 x RTX 4090, then 8 x RTX 5080 (16 GB) | 4,096 per GPU, 192-frame rollouts | T1.0: about 6B decisions in about 6 hours on 8 GPUs | about 12 GB per rank (`KF_CUDA_MEM_GB=15` cap) |

- **Disk.** A `policy-*.pt` or milestone is 0.92 GB for the 115M network, and a run's `last.pt` 3-6 GB; prune old
  policy files during a long run.
- **Asynchronous ranks** (`KF_ASYNC_RANKS=1`). Each GPU runs its own PPO update and pushes `(local - base) / n` to a
  shared master. In this mode T0.9 continued from a three-rank save on eight GPUs ("resume: 3 ranks saved, 8 ranks
  now"), with the GPU order chosen so that the saved ranks found the devices their tensors were saved on, and the
  watchdog set the base learning rate per rank (`T06_LR_PER_RANK` times the ranks) to keep the step per decision.
  A synchronous run (T0.3) could not resume on another number of GPUs.

### 2.3 Settings that had to change per machine [record]

The T0.6-T1.0 runs set these in `scripts/t1.0-run/T0.6.env`, each with a comment.

- **`--compile`.** Keep it on: without it T0.5 fell from about 180,000 to about 65,000 decisions/s.
  `KF_COMPILE_TRIES=999` stops the watchdog from ever dropping it after crashes, and
  `TORCHINDUCTOR_COMPILE_THREADS=1` is set too.
- **`KF_FRAME=kernel`.** Runs the whole environment frame as fused CUDA kernels (CuPy, compiled at start-up). Build
  them once before a long run: the first start compiles every kernel.
- **`KF_GRAD_CHUNKS=8`.** Splits each 32,768-row minibatch into chunks to fit the memory.
- **`KF_CUDA_MEM_GB`.** Caps each rank's memory.
- **`KF_EMPTY_CACHE=0`.** Keeps the allocator cache between updates.
- **`KF_ROLLOUT_GRAPH`.** The rollout CUDA graph; it was off on the shared-GPU machines.
- **GPU and CPU pinning.** `KF_RANK_GPUS` gives each rank its physical GPU index. `KF_RANK_CPUS` gives each rank the
  CPUs on its GPU's NUMA node (`scripts/t1.0-run/rankcpus.sh`). On one shared-GPU provider `CUDA_VISIBLE_DEVICES`
  was ignored, hence the physical indices.
- **`KF_OBS_VERSION`.** The contract the features are built for. It must match the learner, or `tppo2.py` stops with
  "Set KF_OBS_VERSION to the contract of the migrated learner".
- **`KF_BF16_RIVALS=1`.** Runs frozen rivals in bf16.
- **`KF_BANK_CPU=1`.** Builds the trap bank on the CPU.
- **The rest.** `KF_ASYNC_STALENESS` and the other `KF_*` switches are read in `src/tppo2.py`; grep for the name.

## 3. Adapt to a changed game

### 3.1 Where each part lives

| Part | Files | Notes |
|---|---|---|
| Rules and physics | `src/tsim.py` (batched PyTorch), `src/tkern.py` + `src/kphys.h` (fused CUDA frame and the scalar physics shared with the WASM bot), `src/jsim.py` (JAX) | `tsim.py` is a port of the engine's `game.rs`; the constants (frame rate, speeds, bullet lifetime, maze size up to 12 x 10) are at its top |
| Mazes | `src/dump_engine.mjs mazes` writes them from the engine; `tsim.MazeBank` loads them | the simulation does not generate mazes itself |
| Action space | `tobs.ACTIONS = 18`, `MOVES = 9`, `SHOTS = 5`; `TensorSim.step(actions)`: `actions // 2` is the move (3 x throttle + turn), `actions % 2` is fire; the actor head `tnet.Network.actor` | the engine's own encoding, as `kf_set_hybrid_action` takes it |
| Observation | `src/tobs.py` (sizes and indices, one version per contract), `src/tfeat2.py` (tensor features), `src/ttopo.py` (contract 3), `src/tkern.py` (the same features as kernels), `src/kfbot_feat.h` and `src/kfbot.c` (the WASM bot) | `build_kfbot.sh` generates the bot's feature kernels from `tkern.py`'s host code, so the two share one source |
| Reward | `terminal()` in `src/tppo2.py` with `--win`, `--late-win`, `--win-seconds`, `--loss`, `--double-ko`, `--undecided`, `--cap` | a win is worth `--win` within `--win-seconds`, falling to `--late-win` (log-time) at the cap |
| Network | `src/tnet.py` (presets in `PRESETS`; T1.0 is `root`) | input widths come from `tobs.widths(contract)` |

### 3.2 What has to change together

- **A rule change.** Change `tsim.py`, `tkern.py` / `kphys.h` (training uses the fused kernels with
  `KF_FRAME=kernel`), and the bot's physics in `kphys.h` / `kfbot.c`. Then check all three against the new engine
  (3.4). The bot replays the game itself from the public frames and counts desyncs; a physics mismatch shows there
  first.
- **New or changed inputs.** Add a new contract version in `tobs.py` rather than editing an old one. A comment in
  `tfeat2.py` says the column order is "also the checkpoint/export ABI. Append new entries only."
  - Implement the inputs in `tfeat2.py`, in the kernels and in the bot.
  - Carry trained networks over with `src/widen.py`. It adds input columns with zero weights, so the outputs do not
    change; this is how contract 2 became 3 (`--topology`) and 1 became 2 (`--migrate-only`).
  - `scripts/t1.0-run/t09-to-t10.py` shows the reverse: cutting input columns out of the policy, the EMA and the
    Adam state.
- **A different action set.** This touches `tobs.ACTIONS` / `MOVES` / `SHOTS`, the step decoding in `tsim.py` and the
  kernels, the actor and move/fire heads in `tnet.py`, `tquant.py` / `kfexport.py` (head sizes in the export
  format) and `kfbot.c`. A trained network's actor head cannot be carried over without new rows.
- **A different reward.** Change the flags (or `overrides.json` while running). A new kind of outcome means editing
  `terminal()` and the outcome head (four results: win, loss, double KO, undecided).

### 3.3 Converting networks between contracts

```bash
python3 src/widen.py OLD.pt NEW-v2.pt --migrate-only                      # contract 1 -> 2  [checked]
python3 src/widen.py V2.pt V3.pt --topology                                # contract 2 -> 3  [record]
python3 scripts/t1.0-run/t09-to-t10.py RUN_T09 RUN_T10 --check               # contract 3 -> 2, a run folder  [record]
```

`widen.py --width/--seat-blocks/--pair-blocks` grows a network without changing its function (how the 24M R3.0
became the 115M T0.0), and `--gated-norm` adds zero-gated LayerNorms (T0.2). [record]

### 3.4 Checking parity after a change

```bash
node src/dump_engine.mjs traces --wasm kf_engine.wasm --seeds 500000-500199 --frames 900 --out traces.jsonl
python3 tests/parity.py traces.jsonl --dtype float64 --device cpu      # the simulation against the engine
python3 tests/test_net.py kfbot.wasm EXPORT_DIR                        # the WASM bot against PyTorch
```

- `parity.py` replays random-button traces through `tsim.py`. It compares tank poses, alive flags, bullets and the
  scoring frame after every step.
- [checked]: 50 traces and 5,767 frames, 0 diverged, largest deviation 3e-5 px.
- In float32 a few traces drift through rounding (6 of 200 in the record), so judge the physics in float64.
- The development repository had more tests (features, kernels, network, trainer, quantisation); they are not
  part of this release. Write equivalent checks for what you change.

## 4. New opponents and leagues

- **Frozen networks.** Add `--rival FILE`, one per network, on the learner's contract. `--league S` is the share of
  environments that play the league instead of self-play. `--pool N` keeps N snapshot slots, refreshed every
  `--snapshot-every` updates, and `--pfsp-floor` sets the minimum sampling weight of a rival in prioritised
  fictitious self-play. The log reports wins, losses, double KOs and undecided rounds per rival. [record]
- **Hand-written GPU bots.** `--heuristic-rival fable,astra,gemini` adds the three search bots of
  `src/theur*.py` / `src/kheur*.h` as permanent rivals. [record, R1.x]
- **Bots that run in JavaScript.** Run them on CPU workers beside the GPU simulation:
  - `--neon-workers N --neon-dir DIR` uses `src/tcpurival.py` and `src/neon_pool.mjs`;
  - `--wheel-workers N --wheel-dir DIR` uses `src/twheel.py` and `src/wheel_pool.mjs`.

  Both read bots out of a packaged Killfield page unpacked by `src/unpack_page.mjs`; no such page is included. To add
  your own JavaScript bot, follow `neon_pool.mjs`: a Node worker that receives binary frames on stdin and answers
  with buttons. [record]
- **Float precision against CPU bots.** A bot that keeps its own float64 copy of the game desynced against the
  float32 simulation in a third of its rounds. `KF_NEON_EXACT=1` mirrors those lanes in float64 on the CPU.
  [record]
- **Evaluation.** Use `teval.py --opponent NAME=FILE` (1.3) for networks and `scripts/play_wasm.mjs` (1.4) for
  exported bots.

## 5. Export a smaller or faster model

- **bf16.** All large matrices in bfloat16, float32 activations. Free for T1.0, which trained under bf16 autocast:
  argmax 128/128, KL 8.8e-6. [record]
- **int8 + bf16.** Per-row int8 for most matrices, keeping the most sensitive ones in bf16 (`--int8-profile`, or
  `scripts/export/mix_from_bf16.py`). For T1.0, all-int8 reached argmax 122/128 and KL 1.4e-2; keeping seat.0,
  seat.2.a, pair.0, pair.2.a and the actor in bf16 gave 128/128 and KL 6.9e-4, with a 136 MB file instead of
  231 MB. [record]
- **Quantisation-aware training.** `src/tquant.py` (the integer format) and `src/kfquant.py` (fake quantisation
  matching the WASM arithmetic, for QAT and `teval.py --fake-quant`). [record]
- **Distillation.** `src/tdistill.py` distils a large network into a smaller root (on-policy DAgger, then an int8 QAT
  phase). A 24.5M student of T1.0 was started, but its result was not kept. [record]
- **Time per decision.** The game allows 40-50 ms. Measured in Node on one core of a Xeon E5-1620 v2:
  - a T1.0 forward takes 27.8 ms in bf16 and 19.9 ms in int8 + bf16;
  - a whole decision with step 1 took 22.8 ms and 16.9 ms on average.

  A recent desktop core is faster: the bf16 bot averaged 14-16 ms per decision on a laptop core. [record]
- **Several cores in a browser.**
  - `src/kfbot.mjs` runs each bot in its own Web Worker.
  - With `--split` (`build_kfbot_page.mjs`), a helper Worker computes half the rows of every large matrix. This
    needs WebAssembly JSPI (Chromium 137+); without it the bot stays on one core.
  - Shared memory (`SharedArrayBuffer`) would need a cross-origin isolated page (COOP / COEP headers), which a page
    opened as a file is not.

  [record]

## 6. Known pitfalls [record]

- **Contracts.** A checkpoint, its rivals, `KF_OBS_VERSION` and the `kfbot.wasm` build must all agree on the
  observation contract (1.1).
- **The learning-rate schedule** follows the decision counter, which `--init-from` carries over (2.1).
- **Shared or rented GPUs.**
  - One provider's GPU-sharing proxy crashed every CUDA process now and then. Save often (T1.0 saved every 15
    updates, a few minutes) and keep a watchdog (`start-t06.sh`).
  - Do not start other CUDA processes beside a run on such a host.
  - A run in a RAM disk (`/dev/shm`) is lost with the machine. Copy saves to disk (`backup-shm.sh`) and upload a full
    resume bundle mid-run, not only milestones. T1.0's last 0.9B decisions were lost this way.
- **The first start of a configuration compiles** the CUDA kernels and `torch.compile` graphs. Do it once before
  leaving a run alone; a run that restarts from scratch pays it again.
- **CPU evaluation is slow.** The tensor features take seconds per frame on a CPU, so `teval.py` belongs on a GPU.
- **The engine moves on.** `tsim.py` follows commit `0ccc4ab`. Rerun `tests/parity.py` against the engine you play
  on.
- **League results are not a test set.** The training league samples at temperature 1, against rivals it trains
  against. Judge a version on fresh, paired seeds against fixed opponents (`teval.py`, `play_wasm.mjs`).
