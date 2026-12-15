#!/bin/bash
# On a box whose disk is too small for the run (2026-11-28: vast, 8 x RTX 5080, 32 GB disk, 125 GB /dev/shm), the run
# folder lives in /dev/shm and is lost if the container restarts. Every 30 minutes this copies the latest committed save
# (last.pt, its checkpoint-* folder, the league slots and the small files) to the disk, so a restart loses at most that.
# Run it with setsid; it keeps one copy only (the disk holds about one save next to the models and data).
#   setsid -f bash backup-shm.sh > /root/kf/backup.log 2>&1 < /dev/null      (RUN_NAME=T1.0 for T1.0; default T0.9)
set -u
NAME=${RUN_NAME:-T0.9}
R=/root/kf/runs/$NAME
D=/root/kf/backup/$NAME
F=/dev/shm/kf-freeze
BUNDLE_RUNS=/root/kf/hf/models/2026-11-28/T0.9-resume/runs
EVERY=${EVERY:-1800}
committed() {  # the newest checkpoint folder whose shared.pt has been published as last.pt
    for d in $(ls -dt "$R"/checkpoint-* 2> /dev/null); do
        [[ -e $d/shared.pt ]] || { echo "$d"; return; }
    done
}
while true; do
    sleep "$EVERY"
    [[ -f $R/last.pt ]] || continue
    rm -rf "$F"; mkdir -p "$F"
    gen=$(committed)
    ln "$R/last.pt" "$F/last.pt" 2> /dev/null || { echo "$(date -u) no last.pt"; continue; }
    [[ -n $gen && $(committed) == "$gen" ]] || { echo "$(date -u) a save was being published, retry later"; continue; }
    cp -al "$gen" "$F/" && cp -al "$R/.async-snapshots" "$F/" || { echo "$(date -u) freeze failed"; continue; }
    policy=$(cat "$gen/policy-file" 2> /dev/null)
    [[ -n $policy && -f $R/$policy ]] && ln "$R/$policy" "$F/"
    for f in log.jsonl overrides.json grow-every traps-rank-*.jsonl; do [[ -e $R/$f ]] && cp -p "$R/$f" "$F/"; done
    cp -p "/root/kf/runs/$NAME.log" "$F/$NAME.log" 2> /dev/null || true
    # One copy fits: drop the previous one, of any run (T0.9's when T1.0 takes over), and the downloaded bundle's run
    # files before writing the new one.
    rm -rf /root/kf/backup/T[0-9]* "$BUNDLE_RUNS"
    mkdir -p "$(dirname "$D")"
    if cp -a "$F" "$D.tmp" && mv "$D.tmp" "$D"; then
        echo "$(date -u) backup $(basename "$gen") $policy $(du -sh "$D" | cut -f1), disk $(df -h /root | tail -1 | awk '{print $4}') free"
    else
        echo "$(date -u) backup FAILED"; rm -rf "$D.tmp"
    fi
    rm -rf "$F"
done
