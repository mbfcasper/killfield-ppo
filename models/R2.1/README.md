# R2.1

| | |
|---|---|
| Parent | R2.0 |
| Decisions at the published save | 2.001B |
| Machine | 4 x RTX 5090 |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | PPO league for 2B decisions, 65,536 environments; fixed rivals R1.1 and Neon 3 / Neon 3 aggressive (CPU workers with a float64 mirror of their lanes), plus snapshots. |
| Results | Training league, last 40 updates: against Neon 3 (+ aggressive) 47.0 % wins, 28.3 % losses, 24.5 % double KOs (24,705 rounds); against R1.1 50.9 % wins, 23.0 % losses. |

Files are assets of the GitHub release `R2.1`:

| File | What it is | Size |
|---|---|---|
| `killfield-R2.1-2.001B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `R2.1-2001.4M.pt`) | 196 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
