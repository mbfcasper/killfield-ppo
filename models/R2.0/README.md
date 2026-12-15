# R2.0

| | |
|---|---|
| Parent | none (from scratch) |
| Decisions at the published save | imitation |
| Machine | 4 x RTX 5090 |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | Imitation of 8,412 recorded arena game files (teachers Neon 3, Neon 3 aggressive, Hybrid, V6N), 224 million training rows (about two passes). |
| Imitation source | Imitation of recorded button presses. Teachers: other players' bots Neon 3, Neon 3 aggressive, Hybrid and V6N (8,412 recorded game files). No teacher's weights are in this file; its metadata names the teachers (`lineage`, `teacher_weights`). R3.0, and through it T0.0 to T1.0, start from R2.0. |
| Results | Held-out agreement: Neon 3 83.3 %, Neon 3 aggressive 82.0 %, Hybrid 79.9 %, V6N 73.5 %. |

Files are assets of the GitHub release `R2.0`:

| File | What it is | Size |
|---|---|---|
| `killfield-R2.0.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `R2.0.pt`) | 196 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
