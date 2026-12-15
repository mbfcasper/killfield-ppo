# R1.0

| | |
|---|---|
| Parent | none (from scratch) |
| Decisions at the published save | imitation |
| Machine | 4 x RTX 5090 |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | Imitation (`src/timit.py`), 10 million rows: the buttons of our three GPU heuristic bots (Fable, Astra, Gemini) and of Neon 3, Neon 3 aggressive and Hybrid in recorded games; the value heads learn the results. |
| Results | Held-out agreement with each teacher: Hybrid 78.0 %, Fable 76.6 %, Neon 3 75.4 %, Neon 3 aggressive 74.8 %, Gemini 66.7 %, Astra 51.2 %. |

Files are assets of the GitHub release `R1.0`:

| File | What it is | Size |
|---|---|---|
| `killfield-R1.0.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `R1.0.pt`) | 196 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
