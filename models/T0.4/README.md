# T0.4

| | |
|---|---|
| Parent | T0.3 (resumed) |
| Decisions at the published save | 9.458B |
| Machine | 4 x RTX 4090 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 2 |
| Training | T0.3 resumed with minibatches of 16,384 rows per GPU (two accumulated chunks). |
| Results | Training league, end of run: T0.2 51.0 / 28.4 / 19.7; R2.1 59.6 / 19.6 / 20.6; R3.0 65.4 / 16.1 / 17.7; R2.0 83.0 / 7.1 / 9.9. |

Files are assets of the GitHub release `T0.4`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.4-9.458B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-9457.946451m.pt`) | 922 MB |
| 2 intermediate saves | `killfield-T0.4-milestone-9.283B.pt`, `killfield-T0.4-milestone-9.458B.pt`: weights and EMA saved during the run (training files `milestone-9283.148764m.pt` and so on) | 0.2-0.9 GB each |
| `T0.4-log.jsonl` | one row per PPO update of the run | 5.0 MB |

Loading: load the file as it is, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
