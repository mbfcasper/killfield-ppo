# T1.0

| | |
|---|---|
| Parent | T0.9 at 29.49B |
| Decisions at the published save | 34.675B |
| Machine | 8 x RTX 5080 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 2 |
| Training | T0.9 with the topology inputs cut out (back to contract 2); everything else continued. See `docs/TRAINING.md`. |
| Results | Training league before the 34.67B save: T0.5 parent 48.4 / 28.1 / 20.9; T0.8 41.9 / 31.5 / 19.5; R2.1 68.9 / 13.3 / 17.2; T0.2 66.0 / 16.8 / 16.1. Browser bot (bf16, temperature 0.25, step 1) against Neon 3 and Neon 3 aggressive: 19 wins, 4 losses, 1 double KO in 24 rounds. |

Files are assets of the GitHub release `T1.0`:

| File | What it is | Size |
|---|---|---|
| `killfield-T1.0-34.67B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `milestone-34674.544304m.pt`) | 922 MB |
| 6 intermediate saves | `killfield-T1.0-policy-29.620B.pt`, `killfield-T1.0-milestone-29.620B.pt`, `killfield-T1.0-milestone-32.076B.pt`, `killfield-T1.0-milestone-33.896B.pt`, `killfield-T1.0-milestone-34.282B.pt`, `killfield-T1.0-milestone-34.415B.pt`: weights and EMA saved during the run (training files `policy-29620.343264m.pt` and so on) | 0.2-0.9 GB each |
| `T1.0-log.jsonl` | one row per PPO update of the run | 6.8 MB |
| `kfbot-T1.0-34.7B-bf16.zip` | browser bot: bf16 export of the final EMA (`bot.mjs`, `kfbot.wasm`, `kfnet.bin`, `kfnet.json`) | see release |
| `kfbot-T1.0-34.7B-int8bf16.zip` | browser bot: int8 + bf16 export of the final EMA (`bot.mjs`, `kfbot.wasm`, `kfnet.bin`, `kfnet.json`) | see release |
| `kfbot-T1.0-33.6B-bf16.zip` | browser bot: an earlier bf16 export, of the 33.64B milestone (that checkpoint was not kept) (`bot.mjs`, `kfbot.wasm`, `kfnet.bin`, `kfnet.json`) | see release |

Loading: load the file as it is, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
