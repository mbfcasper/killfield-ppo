# R3.0

| | |
|---|---|
| Parent | R2.0 |
| Decisions at the published save | 1.066B |
| Machine | 2 x RTX 4090 |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | PPO league without any other player's bot: self-play, 8 snapshot slots, frozen R2.1 and R2.0; learning rate 1.5e-4 decaying, entropy 0.004, double KO -0.2. Stopped at 1.07B to grow T0.0 from it. |
| Results | Training league, end of run: R2.0 68.1 % wins / 15.9 % losses / 15.4 % double KOs; R2.1 29.6 / 45.4 / 24.1. |

Files are assets of the GitHub release `R3.0`:

| File | What it is | Size |
|---|---|---|
| `killfield-R3.0-1.066B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-1065.754502m.pt`) | 196 MB |
| 4 intermediate saves | `killfield-R3.0-milestone-0.267B.pt`, `killfield-R3.0-milestone-0.620B.pt`, `killfield-R3.0-milestone-0.885B.pt`, `killfield-R3.0-milestone-1.066B.pt`: weights and EMA saved during the run (training files `milestone-267.074576m.pt` and so on) | 0.2-0.9 GB each |
| `R3.0-log.jsonl` | one row per PPO update of the run | 1.0 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
