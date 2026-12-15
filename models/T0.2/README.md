# T0.2

| | |
|---|---|
| Parent | T0.1 at 1.331B |
| Decisions at the published save | 5.205B |
| Machine | 2 x RTX 4090 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 2 |
| Training | A zero-gated LayerNorm in every residual block (`widen.py --gated-norm`, same outputs): 115,205,519 parameters; fresh optimiser and league. |
| Results | Training league, end of run: R2.1 52.0 / 24.7 / 23.0; R3.0 58.7 / 20.7 / 20.1; R2.0 79.4 / 8.7 / 11.9. |

Files are assets of the GitHub release `T0.2`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.2-5.205B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-5204.650896m.pt`) | 922 MB |
| 4 intermediate saves | `killfield-T0.2-milestone-3.049B.pt`, `killfield-T0.2-milestone-4.843B.pt`, `killfield-T0.2-milestone-5.024B.pt`, `killfield-T0.2-milestone-5.205B.pt`: weights and EMA saved during the run (training files `milestone-3049.359706m.pt` and so on) | 0.2-0.9 GB each |
| `T0.2-log.jsonl` | one row per PPO update of the run | 3.7 MB |

Loading: load the file as it is, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
