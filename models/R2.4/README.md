# R2.4

| | |
|---|---|
| Parent | R2.1 |
| Decisions at the published save | 2.481B |
| Machine | 1 x RTX 5090 |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | R2.1's rewards with more Neon 3 environments (3,072). |
| Results | Against Neon 3: 18.9 % wins, 47.5 % losses. |

Files are assets of the GitHub release `R2.4`:

| File | What it is | Size |
|---|---|---|
| `killfield-R2.4-2.481B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `R2.4-2480.7M.pt`) | 196 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
