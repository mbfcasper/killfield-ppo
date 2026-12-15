# R1.1

| | |
|---|---|
| Parent | R1.0 |
| Decisions at the published save | 0.400B |
| Machine | 4 x RTX 5090 |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | PPO league with fixed rivals Fable, Astra and Gemini (GPU) and Neon 3 (CPU workers), plus snapshots. |
| Results | Training league at 0.40B: wins against Gemini 76.9 %, Astra 70.5 %, Fable 59.2 %; against Neon 3 8.6 % wins, 76.9 % losses (919 rounds; 32 % of the Neon rounds were lost to simulation desyncs, fixed later by a float64 mirror). |

Files are assets of the GitHub release `R1.1`:

| File | What it is | Size |
|---|---|---|
| `killfield-R1.1-0.400B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `R1.1-400.3M.pt`) | 196 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
