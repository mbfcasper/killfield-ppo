# Third-party material and provenance

The code in this repository and the T1.0 weights are released under the GNU General Public License, version 2
(`LICENSE`). This file lists what they build on that comes from other people, and what is deliberately not included.

## The Killfield engine (MIT)

Killfield is a browser game by Cichlider: <https://github.com/Cichlider/killfield>. Its engine is Rust compiled to
WebAssembly. `src/tsim.py` is a port of the engine's `engine/src/game.rs` at commit `0ccc4ab` to batched PyTorch
tensors, `src/jsim.py` is a port of `src/tsim.py` to JAX, and `src/kphys.h` holds the same button physics as scalar C
for the CUDA kernels and the WebAssembly bot. These files reproduce the engine's rules and arithmetic; the engine's
source is used here under its MIT license:

```
MIT License

Copyright (c) 2026 Cichlider

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Killfield is itself an unofficial reimplementation of the mechanics of the game *Tank Trouble*. Neither Killfield nor
this repository is affiliated with or endorsed by the owner of *Tank Trouble*, and nothing here grants any right in
that game, its name or its assets.

## The prebuilt WebAssembly bot

`kfbot.wasm` in the release assets is built from `src/kfbot.c` and its headers by `src/build_kfbot.sh`. It statically
links wasi-libc from the WASI SDK (MIT and Apache-2.0 with the LLVM exception; its malloc is dlmalloc, public domain)
and the Rust `compiler-builtins` runtime (MIT or Apache-2.0). Those parts stay under their own licenses.

## Not included

Other people's bots and networks are not part of this repository or its release, and are not covered by its license:

- **Neon 1, 1.5, 2, 3 and 3 aggressive, C9, Prism 2, V6N, V6S and WheelBot.** These ship only inside packaged
  Killfield pages made by other players. Several tools here drive them as opponents (`src/arena.mjs`,
  `src/unpack_page.mjs`, `src/run_matrix.mjs`, `src/neon_pool.mjs`, `src/tcpurival.py`, `src/wheel_pool.mjs`,
  `src/twheel.py`, `src/build_kfbot_page.mjs`); they read such a page from a path you give them, and nothing from those
  pages is stored here.
- **Hybrid, Hybrid Night2 and Anchor V3.** These networks are in the public Killfield repository (`viewer/assets/`);
  get them from there.
- **The engine WebAssembly file** (`kf_engine.wasm`); build or copy it from the Killfield repository.

## Where the weights come from

No published checkpoint contains weights copied from another player's bot. Two of the earliest versions learned
from other bots' behaviour:

- **R1.0** was trained by imitation of recorded button presses: of our own three GPU search bots (Fable, Astra and
  Gemini, in `src/`) and of Neon 3, Neon 3 aggressive and Hybrid.
- **R2.0** is described below.

Both files name their teachers in their metadata (keys `lineage` and `teacher_weights`).

The published R1.1 and R2.1 to R2.5 played Neon 3 (and from R2.1 on Neon 3 aggressive) as fixed opponents during
training, driven by `src/tcpurival.py` from a page that is not included.

### T1.0's line

T1.0 has no weights copied from another bot: its architecture (about 115 million parameters) has no counterpart among
them. Its lineage does start from other bots' behaviour, which you should know if you build on it:

1. **R2.0** was trained from scratch by imitation: it learned to predict the recorded button presses of Neon 3,
   Neon 3 aggressive, Hybrid and V6N, taken from 8,412 files of recorded arena games (`src/timit.py`).
2. **R3.0** started from R2.0 and was trained by PPO in a league of itself, its snapshots and frozen R2.1 and R2.0
   (R2.1 is an R2.0 descendant that had trained against Neon 3 as a fixed opponent). No other player's bot took part.
3. **T0.0** is R3.0 at 1.07 billion decisions, widened to the 115-million-parameter network. From there to T1.0 every
   run is PPO against itself, its snapshots and our own frozen earlier networks; see `docs/TRAINING.md`.
