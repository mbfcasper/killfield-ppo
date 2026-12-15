# R0.0

| | |
|---|---|
| Parent | none (from scratch) |
| Decisions at the published save | 0.135B |
| Machine | Colab, one A100 80 GB |
| Network | `tnet` preset `root`, 24.5M parameters, observation contract 1 |
| Training | PPO self-play with a snapshot league in the GPU simulation, the first run of `src/tppo2.py`; planned for 2B decisions. Published: the last save copied off the Colab session. |
| Results | None recorded. |

Files are assets of the GitHub release `R0.0`:

| File | What it is | Size |
|---|---|---|
| `killfield-R0.0-0.135B.pt` | checkpoint: raw policy, EMA, config, decision counter (training file `policy-134.938254m.pt (local copy)`) | 196 MB |

Loading: migrate it with `python3 src/widen.py IN.pt OUT.pt --migrate-only`, then call `tppo2.model_from(state, "cpu", prefer_ema=True)` (`ADAPTING.md`, section 1). The SHA-256 of every file is in the release's `SHA256SUMS`.
