# T0.7

| | |
|---|---|
| Parent | T0.6 at 20.71B |
| Decisions at the published save | 21.796B |
| Machine | 4 x RTX 4090 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 3 |
| Training | Observation contract 3 (maze topology inputs added with zero weights), 192-frame rollouts. Dropped: it fell behind T0.6. |
| Results | Training league, end of run: T0.5 parent 40.8 / 33.7 / 22.8; T0.2 59.3 / 20.7 / 18.3; R2.1 66.3 / 14.7 / 18.6. Against T0.6 win minus loss fell from +2.5 early to -4.5. |

Files are assets of the GitHub release `T0.7`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.7-21.796B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-21795.81242m.pt`) | 922 MB |
| 4 intermediate saves | `killfield-T0.7-milestone-20.809B.pt`, `killfield-T0.7-milestone-21.209B.pt`, `killfield-T0.7-milestone-21.402B.pt`, `killfield-T0.7-milestone-21.612B.pt`: weights and EMA saved during the run (training files `milestone-20808.782088m.pt` and so on) | 0.2-0.9 GB each |
| `T0.7-log.jsonl` | one row per PPO update of the run | 3.1 MB |

Loading: load the file as it is (set `KF_OBS_VERSION=3` wherever its observations are built: `teval.py`, training), then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
