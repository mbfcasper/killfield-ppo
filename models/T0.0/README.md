# T0.0

| | |
|---|---|
| Parent | R3.0 at 1.07B |
| Decisions at the published save | 1.243B |
| Machine | 2 x RTX 4090 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 2 |
| Training | Observation contract 2; R3.0 widened to 115M parameters (width 1088 to 2176, 5 + 4 to 6 + 5 blocks) by `src/widen.py` without changing its outputs; league of self-play, snapshots and frozen R2.1, R2.0, R3.0. |
| Results | Training league, end of run: R2.1 31.3 % wins / 41.9 % losses / 26.2 % double KOs; R3.0 39.1 / 34.5 / 25.4; R2.0 69.8 / 13.9 / 16.0. |

Files are assets of the GitHub release `T0.0`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.0-1.243B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-1242.760765m.pt`) | 921 MB |
| 1 intermediate saves | `killfield-T0.0-milestone-1.243B.pt`: weights and EMA saved during the run (training files `milestone-1242.760765m.pt` and so on) | 0.2-0.9 GB each |
| `T0.0-log.jsonl` | one row per PPO update of the run | 0.1 MB |

Loading: load the file as it is, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
