# Killfield T1.0 and its line of PPO networks

T1.0 is a neural-network bot for [Killfield](https://github.com/Cichlider/killfield), a 1v1 browser tank duel: two
tanks in a maze of at most 12 x 10 cells, bullets that ricochet off the walls and kill either tank, one decision per
frame at 25 frames per second, 18 buttons (move or turn, with or without fire). T1.0 is a policy and value network of
about 115 million parameters, trained with PPO entirely on the GPU, against itself and a league of earlier networks,
for 34.67 billion decisions.

This repository holds T1.0 and every earlier version of its line (R0.0 to T0.9) as release assets, with their
training logs and browser-bot builds, and the full source used to train, export and run them:

- a batched simulation of the Killfield engine in PyTorch with CUDA kernels (`src/tsim.py`, `src/tkern.py`),
- the observation features, including exact bullet forecasts and dodge and shot tables (`src/tfeat2.py`, `src/tobs.py`),
- the network (`src/tnet.py`, preset `root`),
- the PPO trainer with a snapshot league, asynchronous multi-GPU ranks and trap-state starts (`src/tppo2.py`),
- the export to bf16 or int8 and the C / WebAssembly bot that runs the network in a browser (`src/kfexport.py`,
  `src/kfbot.c`, `src/kfbot.mjs`),
- the launch scripts exactly as they ran T1.0 (`scripts/t1.0-run/`) and the training log (`logs/T1.0-log.jsonl`),
- a Node script that plays exported bots against each other on the engine (`scripts/play_wasm.mjs`) and the parity
  tests (`tests/`).

**`models/README.md`** lists every version with its parent, training, machine and results. **`ADAPTING.md`** is
the guide for taking the code and the checkpoints further: running each version as a bot, training on, changing the
game, adding opponents, exporting smaller models, and the known pitfalls.

Released under the GNU General Public License, version 2 (`LICENSE`). See `THIRD_PARTY.md` for the engine's MIT
license and for where T1.0's lineage starts.

## Downloads

T1.0's files are assets of the [`T1.0` release](../../releases/tag/T1.0) (each is larger than git can hold). Every
other version has a release of its own name (`models/README.md`). Each release also holds the intermediate saves of
its run, and the release [`league-inputs`](../../releases/tag/league-inputs) has the frozen opponents, the trap bank
and the maze dump of the T0.x runs. T1.0's own files:

| File | What it is | Size | SHA-256 |
|---|---|---|---|
| `killfield-T1.0-34.67B.pt` | the PyTorch checkpoint: raw policy and EMA weights, network config, decision counter (the training run's `milestone-34674.544304m.pt`) | 922 MB | `0baa0078f8cbae676e11a2caf4f864f874a33c951786acbd6826dea357f95f77` |
| `kfbot-T1.0-34.7B-bf16.zip` | the browser bot: `kfnet.bin` (the EMA, large matrices in bfloat16, 231 MB), `kfbot.wasm`, `kfnet.json`, `bot.mjs`, the parity reference | 187 MB | `f510885fa587d3d8073522dbe46423da1cf92f1aa06e95d94d012546fb8c5e17` |
| `kfbot-T1.0-34.7B-int8bf16.zip` | the same EMA with 94.7M of its 114.9M matrix weights in int8 and the five most sensitive matrices in bfloat16 (`kfnet.bin` 136 MB); faster on a slow CPU | 109 MB | `2de1971f177cb377d146164469d21792d607dc7708c487b8b4beab5beb6f08a6` |
| `kfbot-T1.0-33.6B-bf16.zip` | an earlier bf16 bot, of the 33.64B milestone (that checkpoint was not kept) | 187 MB | see `SHA256SUMS` |
| `T1.0-log.jsonl` | the training log (the same file as `logs/T1.0-log.jsonl`) | 6.8 MB | see `SHA256SUMS` |
| `killfield-T1.0-milestone-*.pt`, `killfield-T1.0-policy-29.620B.pt` | six intermediate saves of the run, 29.62B to 34.42B | 922 MB each | see `SHA256SUMS` |

`SHA256SUMS` in the release lists the same hashes.

The EMA weights are T1.0. The raw policy is the network that was being trained at that moment.

## Load T1.0 in PyTorch

```python
import sys, torch
sys.path.insert(0, "src")
import tppo2

state = torch.load("killfield-T1.0-34.67B.pt", map_location="cpu", weights_only=False, mmap=True)
net = tppo2.model_from(state, "cpu", prefer_ema=True)    # tnet.Network, observation contract 2
print(state["decisions"], sum(p.numel() for p in net.parameters()))
```

The network reads the observations built by `src/tfeat2.py` from a `src/tsim.py` simulation (the contract is in
`src/tobs.py`) and returns logits over the 18 buttons, a value and the outcome heads. The R versions read an older
contract and need one conversion first; `ADAPTING.md` (section 1) covers every version. `weights_only=False` unpickles
the file: load only a copy whose SHA-256 matches the table above.

To play T1.0 against another checkpoint in the training simulation (both seats on the same mazes):

```bash
node src/dump_engine.mjs mazes --wasm kf_engine.wasm --seeds 2000000-2001999 --out eval-mazes.jsonl
python3 src/teval.py killfield-T1.0-34.67B.pt --mazes eval-mazes.jsonl --device cuda \
    --opponent OTHER=other-checkpoint.pt --rounds 2000 --out result.json
```

`kf_engine.wasm` is the engine built from the Killfield repository. The features are slow on a CPU; use a GPU.

## Run T1.0 in a browser or in Node

`src/kfexport.py` writes the network as `kfnet.bin` (`--dtype bfloat16` for the bf16 bot) and `src/build_kfbot.sh`
builds `kfbot.wasm` (Linux, wasi-sdk, Rust's `wasm32-unknown-unknown` target). The release zips contain both, built
from an earlier commit of this source, as they were tested; `bot.mjs` in each zip is the matching earlier version of
`src/kfbot.mjs` (the current one adds Web Workers and a two-Worker forward). The bot module loads the two files from
its own folder:

- `createBot({seat, rngSeed, temperature})` makes one bot; `pagePolicy(renderBuffer, seat)` makes a bot that reads the
  engine's render buffer (`kf_render_ptr` / `kf_render_len`) each frame and returns one of the 18 buttons from `act()`,
  which the caller gives to the engine with `kf_set_hybrid_action`.
- Temperature 0.25 was the default in our pages; 0 plays the most likely button; `?kf-temp=T` sets it in a page.
- Search step 1 (an exact settlement solver and a safety veto, `src/kfbot_search.h`) is on with `settle` and `safety`.

`src/build_kfbot_page.mjs` packages the bot into a self-contained Killfield page. It patches a page you supply; no
page is included here.

Measured in Node on one core of a Xeon E5-1620 v2 (an old server CPU): a bf16 forward takes 27.8 ms and an
int8 + bf16 forward 19.9 ms; whole decisions with step 1 took 22.8 ms and 16.9 ms on average. Parity of the exports
against PyTorch (32 reference frames, 128 rows of logits): bf16 argmax 128/128, mean KL 8.8e-6; int8 + bf16 argmax
128/128, mean KL 6.9e-4.

## How T1.0 was trained

T1.0 continues T0.9 at its 29.49B-decision save, with the two topology input groups of observation contract 3 cut
out (contract 2, `scripts/t1.0-run/t09-to-t10.py`). It kept T0.9's worlds, league, trap bank and optimiser state.

| | |
|---|---|
| Network | `tnet` preset `root`: width 2176, 6 seat blocks and 5 pair blocks with gated LayerNorm, bullet width 128, maze width 64; about 115.2M parameters |
| Algorithm | PPO, gamma 0.999, lambda 0.985, 192-frame rollouts, minibatch 32,768, one epoch, target KL 0.010, gradient clip 1.0, value coefficient 0.25, bf16 autocast |
| Rewards | loss -1; a win is worth 1 early in a round and less as the round goes on, down to 0.85 at the frame cap; double KO -0.35; undecided at the cap -0.55 |
| League | half of the environments play the league: 5 snapshot slots (one every 96 updates) and 4 frozen earlier networks (T0.5's EMA, T0.8's EMA, R2.1, T0.2); 5 % of rounds start from harvested trap states |
| Hardware | 8 x RTX 5080 (rented), one asynchronous PPO rank per GPU, 4,096 environments each (32,768 in all) |
| Learning rate | base 6.5e-5, cut to 5.2e-5 at 34.0B; the rate applied is the base times a linear decay over 5e10 decisions (floor 0.15 of the base) |
| Run | 2026-11-29 00:09 to 06:25 UTC, 29.49B to about 35.6B decisions, when the rented host went offline; the last save that survived is 34.67B |

A decision is one button choice of one learning tank in one frame. The 34.67B count runs through the whole lineage
from R3.0 (which started from an imitation network, see `THIRD_PARTY.md`): about five days of training on rented
machines with 2 to 8 GPUs (RTX 4090, RTX 5090, RTX 5080), 2026-11-24 to 2026-11-29. The lineage, each run's recipe
and the exact T1.0 command are in `docs/TRAINING.md`.

## Results

**Training league, the 0.4B decisions before the 34.67B save** (`logs/T1.0-log.jsonl`, rank 0's rounds, the training
policy sampling at temperature 1):

| Opponent | Rounds | Win | Loss | Double KO | Undecided |
|---|---|---|---|---|---|
| T0.5 parent (EMA, 15.0B) | 4,180 | 48.4 % | 28.1 % | 20.9 % | 2.6 % |
| T0.8 (EMA, 22.75B) | 4,954 | 41.9 % | 31.5 % | 19.5 % | 7.2 % |
| R2.1 | 1,660 | 68.9 % | 13.3 % | 17.2 % | 0.5 % |
| T0.2 | 2,205 | 66.0 % | 16.8 % | 16.1 % | 1.2 % |

**Against Neon 3**, the bot this line was built to beat (another player's 2.4M-parameter network, not included):
only a small check was run with T1.0 itself. The bf16 browser bot at temperature 0.25 with step 1 won 19 of 24 rounds
against Neon 3 and Neon 3 aggressive (6 mazes x both seats x 1 round each, in Node; 19 wins, 4 losses, 1 double KO).
Its predecessors were measured over 1,000 rounds per opponent (int8 browser bots, step 1 on): T0.5 (15.0B) won
68.7 % against Neon 3 and 74.3 % against Neon 3 aggressive, T0.8 (22.75B) 69.2 % and 71.8 %. In the training league
above, T1.0 wins more than it loses against both of them.

## Layout

```
README.md  ADAPTING.md  LICENSE  THIRD_PARTY.md
models/              one card per version (models/<version>/README.md) and the index (models/README.md)
src/                 all source in one flat folder (imports are flat): see src/README.md
scripts/play_wasm.mjs  two exported bots against each other on the engine, in Node
scripts/export/      mix_from_bf16.py: the int8 + bf16 export of the T1.0 release
scripts/t1.0-run/    the launch scripts of the T1.0 run, as they ran (see its README.md)
tests/               parity.py (simulation against the engine), test_net.py (WebAssembly bot against PyTorch)
docs/TRAINING.md     the lineage from R2.0 to T1.0 and the recipe of every run
logs/T1.0-log.jsonl  one row per PPO update of the T1.0 run (29.50B to 35.07B decisions)
```

Comments in the source refer to design notes (`tasks/...`) of the development repository; those notes are not part of
this release.
