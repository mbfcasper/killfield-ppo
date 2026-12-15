"""The end of T0.9 (the user, 2026-11-28: about 10B more, then stop; Neon's earlier cooling, plan-t09-ending.md).

    setsid nohup python3 t09-ending.py > /root/kf/runs/t09-ending.log 2>&1 < /dev/null &

Every 30 s it reads the newest learner_decisions in <run>/log.jsonl and
  - lowers the base "lr" in <run>/overrides.json to 5.2e-5 at 34.0B, 4.2e-5 at 35.5B and 3.2e-5 at 36.8B (only ever
    down, so a restart of this script or of the trainer repeats nothing), keeping every other key;
  - before the 34.0B cut, adds the newest milestone (the last weights before the cooling) to
    <runs>/.hf-protected.json, which hfprune.py keeps;
  - from 38.05B on, waits for the next committed save (last.pt replaced), then stops the watchdog and the trainer the
    way stop-after-save.sh does and writes "== T0.9 ended" to <run>.log. The check-ins must not restart it after that.
Process patterns use [x] so they never match this script.
"""
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone

RUN = os.environ.get("RUN", "/root/kf/runs/T0.9")
HF_FOLDER = os.environ.get("HF_FOLDER", "models/2026-11-28/T0.9")
STEPS = [(34.0e9, 5.2e-5), (35.5e9, 4.2e-5), (36.8e9, 3.2e-5)]
STOP = 38.05e9
# A wall-clock deadline (ISO time, e.g. 2026-11-29T08:40:00Z): stop after the first save past it even below STOP. The
# user, 2026-11-28 20:3x Los Angeles: about 5 hours of box time left, so T1.0 must end with time to upload its bundle.
STOP_BY = os.environ.get("STOP_BY")
STOP_BY = datetime.fromisoformat(STOP_BY.replace("Z", "+00:00")).timestamp() if STOP_BY else None
RUNS = os.path.dirname(RUN)


def log(text):
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} {text}", flush=True)


def decisions():
    path = f"{RUN}/log.jsonl"
    if not os.path.exists(path):  # a run folder just converted (T1.0) has no rows before its first update
        return 0
    with open(path, "rb") as f:
        f.seek(max(os.path.getsize(path) - 400_000, 0))
        lines = f.read().decode(errors="replace").splitlines()
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if "learner_decisions" in row:
            return row["learner_decisions"]
    return 0


def overrides():
    with open(f"{RUN}/overrides.json") as f:
        return json.load(f)


def set_override(key, value):
    data = overrides()
    data[key] = value
    tmp = f"{RUN}/.overrides.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, f"{RUN}/overrides.json")
    log(f"overrides.json now {json.dumps(data)}")


def protect(name):
    path = f"{RUNS}/.hf-protected.json"
    try:
        with open(path) as f:
            kept = json.load(f)
    except (OSError, ValueError):
        kept = []
    entry = f"{HF_FOLDER}/{name}"
    if entry not in kept:
        kept.append(entry)
        with open(path, "w") as f:
            json.dump(kept, f, indent=1)
        log(f"protected on Hugging Face: {entry}")


def newest_milestone():
    found = [(float(m.group(1)), n) for n in os.listdir(RUN) if (m := re.match(r"^milestone-([\d.]+)m\.pt$", n))]
    return max(found)[1] if found else None


def pids(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def stop():
    for p in pids("start-t06.s[h] single"):
        subprocess.run(["kill", "-TERM", str(p)])
        subprocess.run(["pkill", "-P", str(p), "-x", "sleep"])
    trainer = f"src/tppo[2].py --out {RUN} "
    for _ in range(60):
        if not pids(trainer):
            break
        time.sleep(2)
    for p in pids(trainer):
        subprocess.run(["kill", "-9", str(p)])
    with open(f"{RUN}.log", "a") as f:
        f.write(f"== {os.path.basename(RUN)} ended {datetime.now(timezone.utc):%c} UTC after its first save at or above "
                f"{STOP / 1e9:g}B (plan-t09-ending.md); do not restart\n")
    log("stopped")


def main():
    log(f"start: lr steps {STEPS}, stop after the first save at or above {STOP / 1e9:g}B"
        + (f" or after {datetime.fromtimestamp(STOP_BY, timezone.utc):%Y-%m-%d %H:%M} UTC" if STOP_BY else ""))
    while True:
        d = decisions()
        for threshold, lr in STEPS:
            if d >= threshold and overrides().get("lr", 1.0) > lr * 1.0001:
                if threshold == STEPS[0][0] and (name := newest_milestone()):
                    protect(name)
                log(f"{d / 1e9:.3f}B: lr {lr:g}")
                set_override("lr", lr)
        if d >= STOP or (STOP_BY is not None and time.time() >= STOP_BY):
            last = f"{RUN}/last.pt"
            before = (os.stat(last).st_ino, os.stat(last).st_mtime)
            log(f"{d / 1e9:.3f}B: waiting for the next save")
            while (os.stat(last).st_ino, os.stat(last).st_mtime) == before:
                time.sleep(3)
            log("new save")
            time.sleep(40)
            stop()
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
