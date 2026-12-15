# R2.5

| | |
|---|---|
| Parent | R2.1 |
| Decisions at the published save | 2.491B (R2.5), 2.615B (R2.5b) |
| Machine | 1 x RTX 5090 |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | R2.1's settings; every 2 hours it restarted from its own newest policy with the newest R2.2, R2.3 and R2.4 added as fixed rivals. R2.5b is the same run's later branch. |
| Results | Against Neon 3: 30.5 % (R2.5) and 32.1 % (R2.5b) wins, 41-44 % losses. R2.5b won 73.9 % against R2.3, 58.7 % against R2.2 and 41.6 % against R2.4. |

Files are assets of the GitHub release `R2.5`:

| File | What it is | Size |
|---|---|---|
| `killfield-R2.5-2.491B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `R2.5-2491.4M.pt`) | 196 MB |
| `killfield-R2.5b-2.615B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `R2.5b-2614.6M.pt`) | 196 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
