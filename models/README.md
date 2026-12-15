# Model versions

Every Killfield network of this line, by version. Two families:

- **R**: the 24.5M-parameter root network on observation contract 1, from the first PPO run to R3.0.
- **T**: the 115M-parameter network grown from R3.0, on contract 2 (T0.0 to T0.6, T1.0) or contract 3 (T0.7 to T0.9).

A version's minor number counts the networks trained from the same base.

Each published version has a folder here with its card (parent, training, machine, results, files), and a GitHub
release with the same name holding its checkpoint, the intermediate saves of its run, its training log and its
browser-bot builds where they exist, with a `SHA256SUMS` file.
"Decisions" counts button choices of learning tanks, cumulative from R3.0 for the T family and from each run's start
for the R family.

| Version | Parent | Decisions | Machine | Contract | Checkpoints (+ intermediate saves) | Browser bot |
|---|---|---|---|---|---|---|
| [R0.0](R0.0/README.md) | none (from scratch) | 0.135B | Colab, one A100 80 GB | 1 | 1 |  |
| [R1.0](R1.0/README.md) | none (from scratch) | imitation | 4 x RTX 5090 | 1 | 1 |  |
| [R1.1](R1.1/README.md) | R1.0 | 0.400B | 4 x RTX 5090 | 1 | 1 |  |
| [R2.0](R2.0/README.md) | none (from scratch) | imitation | 4 x RTX 5090 | 1 | 1 |  |
| [R2.1](R2.1/README.md) | R2.0 | 2.001B | 4 x RTX 5090 | 1 | 1 |  |
| [R2.2](R2.2/README.md) | R2.1 | 2.659B | 1 x RTX 5090 | 1 | 1 |  |
| [R2.3](R2.3/README.md) | R2.1 | 2.707B | 1 x RTX 5090 | 1 | 1 |  |
| [R2.4](R2.4/README.md) | R2.1 | 2.481B | 1 x RTX 5090 | 1 | 1 |  |
| [R2.5](R2.5/README.md) | R2.1 | 2.491B (R2.5), 2.615B (R2.5b) | 1 x RTX 5090 | 1 | 2 |  |
| [R3.0](R3.0/README.md) | R2.0 | 1.066B | 2 x RTX 4090 | 1 | 1 + 4 |  |
| [T0.0](T0.0/README.md) | R3.0 at 1.07B | 1.243B | 2 x RTX 4090 | 2 | 1 + 1 |  |
| [T0.1](T0.1/README.md) | T0.0 (resumed) | 1.331B | 2 x RTX 4090 | 2 | 1 |  |
| [T0.2](T0.2/README.md) | T0.1 at 1.331B | 5.205B | 2 x RTX 4090 | 2 | 1 + 4 |  |
| [T0.3](T0.3/README.md) | T0.2 at 5.205B | 9.195B | 4 x RTX 5090 | 2 | 1 + 4 |  |
| [T0.4](T0.4/README.md) | T0.3 (resumed) | 9.458B | 4 x RTX 4090 | 2 | 1 + 2 |  |
| [T0.5](T0.5/README.md) | T0.4 (resumed) | 15.025B | 4 x RTX 4090 | 2 | 1 + 4 | yes |
| [T0.6](T0.6/README.md) | T0.5 at 15.025B | 20.709B | 4 x RTX 4090 | 2 | 1 + 4 | yes |
| [T0.7](T0.7/README.md) | T0.6 at 20.71B | 21.796B | 4 x RTX 4090 | 3 | 1 + 4 |  |
| [T0.8](T0.8/README.md) | T0.6 at 20.71B (contract 3) | 22.751B | 4 x RTX 4090 | 3 | 1 + 4 | yes |
| [T0.9](T0.9/README.md) | T0.6 at 20.71B (contract 3) | 29.492B | 4 x RTX 4090, then 8 x RTX 5080 | 3 | 2 + 5 | yes |
| [T1.0](T1.0/README.md) | T0.9 at 29.49B | 34.675B | 8 x RTX 5080 | 2 | 1 + 6 | yes |

The lineage to T1.0 is R2.0 → R3.0 → T0.0 → T0.1 → T0.2 → T0.3 → T0.4 → T0.5 → T0.6 → T0.9 → T1.0 (T0.7 and T0.8
branched from T0.6 and stopped; T0.8's EMA became one of T0.9's frozen rivals). `docs/TRAINING.md` describes it.

Results are plain rates (wins / losses / double KOs, in %) from the training league at the end of each run unless the
card says otherwise. League results come from the training policy sampling at temperature 1, against rivals it is
trained against: they show progress, not strength against new opponents.

## League inputs (release `league-inputs`)

What the T0.x runs used besides a starting checkpoint, all our own: the frozen opponents, converted to the
observation contract the runs read, the trap bank and the maze dump.

| File | What it is |
|---|---|
| `R2.0-v2.pt`, `R2.1-v2.pt`, `R3.0-for-T0.0-v2.pt` | R2.0, R2.1 and R3.0 (at 1.07B) migrated to contract 2: the frozen opponents of T0.0 to T0.5 (R2.1-v2 also of T0.6) |
| `R2.1-v3.pt`, `T0.2-v3.pt`, `T0.5-parent-ema-v3.pt`, `T0.8-ema-v3.pt` | R2.1, T0.2 (5.20B), T0.5's EMA (15.0B) and T0.8's EMA (22.75B) on contract 3: the frozen opponents of T0.7 to T1.0 |
| `T0.6-v3-init.pt` | T0.6 at 20.71B converted to contract 3: the starting point of T0.7, T0.8 and T0.9 |
| `T0.6-traps.pt` | the 20,000 trap states harvested from T0.5's self-play that 5 % of T0.6-T1.0's rounds started from |
| `mazes50k.jsonl` | the maze dump of engine seeds 1000000-1049999 the runs trained on (`src/dump_engine.mjs mazes`) |
| `traces-v3.jsonl` | the recorded traces used to check the contract-3 conversion |

T1.0 itself (contract 2) trained with `KF_OBS_VERSION=3`: it reads the first columns of each contract-3 observation,
so it can play the contract-3 opponents. `ADAPTING.md` (sections 2 and 4) shows how to use these files.

## Versions without published weights

| Version | What it was | Why there is no file |
|---|---|---|
| R1.2 | R1.1 continued with Neon 3 kinds as rivals | stopped during start-up, before its first update |
| R1.3 | a fresh PPO run from R1.0 | stopped during start-up, before its first update |
| R2.6 | R2.1 resumed toward 10B decisions | stopped at start-up: restoring the Neon workers' action history failed |
| R2.7 | R2.1 at 2.0B with a new learning-rate schedule, toward 10B | no weights were uploaded; the machine was deleted |
| R2.8 | R2.7's flags with a lower entropy bonus | weights lost with the machine |
| R2.9 | a planned branch of R2.1 without Neon | never run |
| T1.1 | a planned continuation of T1.0 to 39.9B | never started |

Other builds not published:

- A 24.5M student distilled from T1.0 (`src/tdistill.py`): its result was not kept.
- The two-core (split) and search-step-2 browser builds: they exist only inside packaged pages that also contain
  other players' bots. Rebuild them from `src/` with `build_kfbot_page.mjs --split` or `--matrix`.
