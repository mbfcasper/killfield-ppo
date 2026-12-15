# R2.2

| | |
|---|---|
| Parent | R2.1 |
| Decisions at the published save | 2.659B |
| Machine | 1 x RTX 5090 |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | R2.1 with aggressive rewards: full win reward only within 5 s, late win 0.2, undecided -1, double KO -0.05, gamma 0.995. One of four overnight branches. |
| Results | Against Neon 3, last 40 updates: 10.0 % wins, 53.4 % losses (worse than R2.1). |

Files are assets of the GitHub release `R2.2`:

| File | What it is | Size |
|---|---|---|
| `killfield-R2.2-2.659B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `R2.2-2658.7M.pt`) | 196 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
