# R2.3

| | |
|---|---|
| Parent | R2.1 |
| Decisions at the published save | 2.707B |
| Machine | 1 x RTX 5090 |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | R2.1 with defensive rewards: double KO -0.8, loss -1.2, late win 0.9, undecided -0.1. |
| Results | Against Neon 3: 2.2 % wins, 55.4 % losses; the policy entropy collapsed to 0.18. |

Files are assets of the GitHub release `R2.3`:

| File | What it is | Size |
|---|---|---|
| `killfield-R2.3-2.707B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `R2.3-2706.9M.pt`) | 196 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
