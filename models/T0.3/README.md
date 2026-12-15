# T0.3

| | |
|---|---|
| Parent | T0.2 at 5.205B |
| Decisions at the published save | 9.195B |
| Machine | 4 x RTX 5090 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 2 |
| Training | T0.2's algorithm on four GPUs (65,536 environments), 40B budget; T0.2 at 5.20B joins the frozen rivals. |
| Results | Training league, end of run: T0.2 49.1 / 29.4 / 20.6; R2.1 57.4 / 20.6 / 21.7; R3.0 63.9 / 16.8 / 18.5; R2.0 81.8 / 7.1 / 11.0. |

Files are assets of the GitHub release `T0.3`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.3-9.195B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-9195.11704m.pt`) | 922 MB |
| 4 intermediate saves | `killfield-T0.3-milestone-5.477B.pt`, `killfield-T0.3-milestone-8.670B.pt`, `killfield-T0.3-milestone-8.843B.pt`, `killfield-T0.3-milestone-9.018B.pt`: weights and EMA saved during the run (training files `milestone-5476.943407m.pt` and so on) | 0.2-0.9 GB each |
| `T0.3-log.jsonl` | one row per PPO update of the run | 4.4 MB |

Loading: load the file as it is, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
