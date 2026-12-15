# T0.6

| | |
|---|---|
| Parent | T0.5 at 15.025B |
| Decisions at the published save | 20.709B |
| Machine | 4 x RTX 4090 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 2 |
| Training | New rewards (double KO -0.30, late win 0.85, undecided -0.5), 128-frame rollouts, 5 % of rounds from harvested trap states, T0.5's EMA as a frozen anchor. |
| Results | Training league, end of run: T0.5 parent 44.0 / 30.2 / 22.7; T0.2 61.3 / 19.9 / 17.6; R2.1 67.5 / 13.2 / 18.6. |

Files are assets of the GitHub release `T0.6`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.6-20.709B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-20708.656751m.pt`) | 922 MB |
| 4 intermediate saves | `killfield-T0.6-milestone-15.208B.pt`, `killfield-T0.6-milestone-20.242B.pt`, `killfield-T0.6-milestone-20.431B.pt`, `killfield-T0.6-milestone-20.615B.pt`: weights and EMA saved during the run (training files `milestone-15208.278991m.pt` and so on) | 0.2-0.9 GB each |
| `T0.6-log.jsonl` | one row per PPO update of the run | 11.2 MB |
| `kfbot-T0.6-20.7B-bf16.zip` | browser bot: bf16 export of the EMA (parity argmax 128/128, KL 6.8e-6) (`bot.mjs`, `kfbot.wasm`, `kfnet.bin`, `kfnet.json`) | see release |

Loading: load the file as it is, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
