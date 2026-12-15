# T0.5

| | |
|---|---|
| Parent | T0.4 (resumed) |
| Decisions at the published save | 15.025B |
| Machine | 4 x RTX 4090 |
| Network | `tnet` preset `root`, 115.2M parameters, observation contract 2 |
| Training | Asynchronous ranks: each GPU collects its own environments, runs its own PPO update and pushes its weight change to a shared master. |
| Results | Training league, end of run: T0.2 58.1 / 23.2 / 18.1; R2.1 66.0 / 15.7 / 17.9; R3.0 71.1 / 13.1 / 15.5. Browser bot (int8, search step 1), 1,000 rounds per opponent: Neon 3 68.7 % wins / 13.6 % losses / 17.7 % double KOs, Neon 3 aggressive 74.3 / 11.3 / 14.4. |

Files are assets of the GitHub release `T0.5`:

| File | What it is | Size |
|---|---|---|
| `killfield-T0.5-15.025B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-15024.819892m.pt`) | 922 MB |
| 4 intermediate saves | `killfield-T0.5-milestone-9.634B.pt`, `killfield-T0.5-milestone-14.619B.pt`, `killfield-T0.5-milestone-14.800B.pt`, `killfield-T0.5-milestone-15.025B.pt`: weights and EMA saved during the run (training files `milestone-9634.327752m.pt` and so on) | 0.2-0.9 GB each |
| `T0.5-log.jsonl` | one row per PPO update of the run | 14.3 MB |
| `kfbot-T0.5-15.0B-int8.zip` | browser bot: int8 export of the EMA, contract-2 WASM, search step 1 (`bot.mjs`, `kfbot.wasm`, `kfnet.bin`, `kfnet.json`) | see release |

Loading: load the file as it is, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
