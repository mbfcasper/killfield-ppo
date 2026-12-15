# T0.9

| | |
|---|---|
| Parent | T0.6 at 20.71B (contract 3) |
| Decisions at the published save | 29.492B |
| Machine | 4 x RTX 4090, then 8 x RTX 5080 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 3 |
| Training | T0.8's EMA as a fourth frozen rival, lambda 0.985, base learning rate 3.0e-5; moved to eight GPUs at 24.69B. |
| Results | Training league, end of run: T0.8 41.0 / 34.1 / 17.9; T0.5 parent 46.4 / 29.1 / 21.8; T0.2 64.1 / 19.5 / 15.1; R2.1 69.8 / 12.4 / 16.9. Browser bot at 24.69B (int8, step 1) against corridor campers: 98.4 % and 98.2 % wins (about 1,600 rounds each). |

Files are assets of the GitHub release `T0.9`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.9-29.492B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-29492.029441m.pt`) | 922 MB |
| `killfield-T0.9-24.690B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-24690.499072m.pt`) | 922 MB |
| 5 intermediate saves | `killfield-T0.9-milestone-20.813B.pt`, `killfield-T0.9-milestone-28.071B.pt`, `killfield-T0.9-milestone-29.104B.pt`, `killfield-T0.9-milestone-29.231B.pt`, `killfield-T0.9-milestone-29.492B.pt`: weights and EMA saved during the run (training files `milestone-20812.510357m.pt` and so on) | 0.2-0.9 GB each |
| `T0.9-log.jsonl` | one row per PPO update of the run | 16.6 MB |
| `kfbot-T0.9-24.69B-int8.zip` | browser bot: int8 with the precision profile, from the 24.69B save (`bot.mjs`, `kfbot.wasm`, `kfnet.bin`, `kfnet.json`) | see release |

`killfield-T0.9-24.690B.pt` is the save the browser bot was built from. The browser bot's `kfnet.json` says `"version": "T0.8"`, a label copied from T0.8's build script; its `checkpoint_sha256` is the 24.69B save's (`be1807e9...`).

Loading: load the file as it is (set `KF_OBS_VERSION=3` wherever its observations are built: `teval.py`, training), then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
