# T0.8

| | |
|---|---|
| Parent | T0.6 at 20.71B (contract 3) |
| Decisions at the published save | 22.751B |
| Machine | 4 x RTX 4090 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 3 |
| Training | T0.7's recipe with a lower learning rate (base 4.0e-5). |
| Results | Training league, end of run: T0.5 parent 42.7 / 31.0 / 22.5; T0.2 62.4 / 19.2 / 16.9; R2.1 68.9 / 13.5 / 17.0. Browser bot round 1 (int8, step 1), 1,000 rounds each: Neon 3 69.2 / 13.3 / 17.5, Neon 3 aggressive 71.8 / 12.8 / 15.4. Round 2 (precision profile, step 1): Neon 3 67.4 % wins, aggressive 73.1 %; against a corridor-camping bot 99.0 %. |

Files are assets of the GitHub release `T0.8`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.8-22.751B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-22750.871779m.pt`) | 922 MB |
| 4 intermediate saves | `killfield-T0.8-milestone-20.810B.pt`, `killfield-T0.8-milestone-22.202B.pt`, `killfield-T0.8-milestone-22.409B.pt`, `killfield-T0.8-milestone-22.607B.pt`: weights and EMA saved during the run (training files `milestone-20809.621494m.pt` and so on) | 0.2-0.9 GB each |
| `T0.8-log.jsonl` | one row per PPO update of the run | 5.4 MB |
| `kfbot-T0.8-22.75B-int8-r1.zip` | browser bot: round 1: plain int8 export, contract-3 WASM (`bot.mjs`, `kfbot.wasm`, `kfnet.bin`, `kfnet.json`) | see release |
| `kfbot-T0.8-22.75B-int8-r2.zip` | browser bot: round 2: int8 with the precision profile (pair.2.a in float32) (`bot.mjs`, `kfbot.wasm`, `kfnet.bin`, `kfnet.json`) | see release |

Loading: load the file as it is (set `KF_OBS_VERSION=3` wherever its observations are built: `teval.py`, training), then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
