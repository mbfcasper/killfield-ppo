# src/

All the source in one flat folder; the Python modules import each other by bare name, so run them with `src/` on the
path (`python3 src/tppo2.py ...` from the repository root does that). Python 3 with PyTorch (CUDA), CuPy and NumPy
for training; Node 22+ for the `.mjs` tools.

## Used to train and run T1.0

| File | What it does |
|---|---|
| `tsim.py` | the Killfield duel as a batched simulation: N rounds at once on one device (PyTorch); a port of the engine's `game.rs` |
| `tkern.py`, `kphys.h` | the whole environment frame as fused CUDA kernels (compiled with CuPy at start-up), and the scalar physics they share with the browser bot |
| `tobs.py` | the observation contract: every size and index the features and the networks agree on (T1.0 reads contract 2) |
| `tfeat2.py` | the observations: public state, exact bullet forecasts, held-button dodge and shot tables |
| `ttopo.py` | the maze topology inputs of contract 3 (used by T0.7 to T0.9, cut from T1.0) |
| `tnet.py` | the networks; T1.0 is preset `root` (pooled bullet and maze encoders, seat and pair blocks, actor, critic and outcome heads) |
| `tppo2.py` | the PPO trainer: snapshot league with frozen rivals, asynchronous multi-GPU ranks, trap-state starts, EMA, milestones; `--smoke` runs a short CPU check |
| `ttrapbank.py` | harvests and restores the trap states that 5 % of training rounds start from |
| `widen.py` | grows a network without changing its function (wider, deeper, gated LayerNorm, new input columns) |
| `teval.py` | plays one checkpoint against others in the training simulation, paired by maze and seat |
| `kfexport.py` | exports a checkpoint's EMA (or policy) as `kfnet.bin` + `kfnet.json` in float16, bfloat16 or int8, with a parity reference |
| `tquant.py`, `kfquant.py` | quantisation-aware training and fake quantisation matching the browser's int8 arithmetic |
| `kfbot.c`, `kfbot_net.h`, `kfbot_feat.h`, `kfbot_search.h` | the bot in C for WebAssembly: features, the network forward, search step 1 (settlement solver and safety veto) and the matrix search |
| `build_kfbot.sh` | builds `kfbot.wasm` (Linux, wasi-sdk, Rust) |
| `kfbot.mjs` | the bot module for Node and browsers (one WebAssembly instance per seat, optional Web Workers) |
| `dump_engine.mjs`, `engine_maze.mjs` | maze dumps and reference traces from the engine WebAssembly file |

## Earlier stages and experiments

| File | What it does |
|---|---|
| `timit.py` | supervised (imitation) training from recorded games: how R1.0 and R2.0 began |
| `tfeat.py`, `tppo.py` | the first, small feature set and trainer (superseded by `tfeat2.py` and `tppo2.py`) |
| `theur.py`, `kheur.h`; `theur_astra.py`, `kheur_astra.h`; `theur_gemini.py`, `kheur_gemini.h` | three hand-written search bots (Fable, Astra, Gemini) on the GPU and in C, used as early rivals and teachers |
| `tdistill.py` | distillation of a large network into a smaller one, with an int8 QAT phase |
| `tsearch.py` | a play-time matrix search on the GPU simulator, for measuring its headroom |
| `tleaf.py`, `tleafdata.py`, `tleafeval.py` | data, fitting and evaluation of search leaf value models |
| `jsim.py`, `jfeat.py`, `jnet.py`, `jppo.py` | a JAX port of the simulation, features, networks and trainer (for TPUs) |

## Tools that need other players' bots (not included)

These drive bots that exist only inside packaged Killfield pages made by other players; they take such a page (or the
files unpacked from it) as an argument, and nothing from those pages is in this repository.

| File | What it does |
|---|---|
| `unpack_page.mjs` | unpacks a packaged page into plain files without running it |
| `arena.mjs`, `arena_hooks.mjs` | headless arena: plays two of the page's bots, or our bot (`x-NAME` with `--ext-dir`), as the page's Watch mode does |
| `run_matrix.mjs`, `summarize.mjs` | many pairings in parallel, both seat orders, then win / loss / double-KO tables |
| `tcpurival.py`, `neon_pool.mjs` | a page's network bot as a CPU opponent beside the GPU simulation (training and `teval.py`) |
| `twheel.py`, `wheel_pool.mjs`, `wheel_trace.mjs` | the same for another page's bot, and its engine traces |
| `build_kfbot_page.mjs` | adds our bot to a packaged page as a selectable controller |
