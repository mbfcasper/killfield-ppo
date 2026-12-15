# T0.1

| | |
|---|---|
| Parent | T0.0 (resumed) |
| Decisions at the published save | 1.331B |
| Machine | 2 x RTX 4090 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 2 |
| Training | T0.0's run resumed with a 20B-decision schedule: learning rate 8e-5 decaying to 1.5e-5, entropy 0.004. |
| Results | Training league, end of run: R2.1 33.4 / 40.0 / 26.0; R3.0 41.6 / 32.8 / 24.3; R2.0 69.8 / 13.1 / 16.7. |

Files are assets of the GitHub release `T0.1`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.1-1.331B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-1330.621907m.pt`) | 921 MB |
| `T0.1-log.jsonl` | one row per PPO update of the run | 0.2 MB |

Loading: load the file as it is, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
