# The T1.0 run's scripts

These are the scripts that started and ran T1.0 on a rented machine with 8 x RTX 5080, as they ran, with three kinds
of change only:

- the paths to these scripts point at this folder;
- the Hugging Face upload target is empty (`HF_REPO` in `T0.6.env`; set it to your own dataset to upload milestones);
- comments that recorded who decided what are now neutral notes with dates.

They expect the repository at
`/root/kf/game-t06` and runs, models and data under `/root/kf` (variable `K`), and they are written for that machine:
several workarounds in `start-t06.sh` (probing each card's capacity, helper ranks, skip lists) exist because earlier
runs shared GPUs through a provider's proxy. See `docs/TRAINING.md` for what the run did.

| File | What it does |
|---|---|
| `switch-t10.sh` | stops T0.9 after its next save, converts it to T1.0, checks the result and starts T1.0's watchdog, ending script and backup loop; restarts T0.9 if the conversion fails |
| `t09-to-t10.py` | cuts the topology input columns (contract 3 to contract 2) out of the policy, the EMA and the Adam state of a T0.9 save; `--check` compares the cut layers with the originals |
| `t10-load-check.py` | loads the converted save the way the trainer's resume does and checks the optimiser, the league and the input columns |
| `start-t06.sh` | the watchdog: picks healthy GPUs, pins each rank to the CPUs near its GPU, runs `torchrun ... src/tppo2.py`, and restarts it after a crash |
| `T0.6.env` | the settings `start-t06.sh` reads (run name, rollout, learning rate, entropy, trap starts, the `KF_*` switches) |
| `rankcpus.sh` | the CPUs local to each GPU, for the rank pinning |
| `t09-ending.py` | lowers the learning rate at set decision counts through `overrides.json` and stops the run after its first save past the end |
| `backup-shm.sh` | every 30 minutes, copies the newest save from the RAM disk where the run lived to the machine's disk |
