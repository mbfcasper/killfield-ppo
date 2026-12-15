#!/bin/bash
# T0.9 -> T1.0 on the vast 8 x RTX 5080 box (the user, 2026-11-28 16:0x Los Angeles: drop the two topology input groups,
# keep training as T1.0, the ending of plan-t09-ending.md moves to T1.0).
#   setsid -f bash switch-t10.sh > /root/kf/runs/switch-t10.log 2>&1 < /dev/null
# 1. stop T0.9's ending script; 2. wait for T0.9's next save, then stop its watchdog and trainer (stop-after-save.sh);
# 3. convert the committed save with t09-to-t10.py (--check) and load it with t10-load-check.py; 4. start the watchdog
# as T1.0 with T0.9's settings, the ending script on T1.0 and the backup loop on T1.0. If 3 fails, T0.9 starts again
# unchanged. Process patterns use [x] so they never match this script.
set -u
K=/root/kf
M=$K/game-t06/scripts/t1.0-run
SRC=$K/runs/T0.9
DST=$K/runs/T1.0
HF_PREFIX=models/2026-11-29/T1.0
log() { echo "$(date -u +%T) $*"; }

watchdog() {  # $1 = run name
    cd $K/game-t06 && GAME=$K/game-t06 T06_NAME=$1 T06_GPUS=0,2,3,1,4,5,6,7 T06_LR_PER_RANK=8.125e-6 \
        KF_ASYNC_STALENESS=8:24 T06_SNAPSHOT_EVERY=96 SAVE_EVERY=15 \
        setsid -f bash scripts/t1.0-run/start-t06.sh single > $K/runs/start-${1,,}.out 2>&1 < /dev/null
}
ending() {  # $1 = run folder, $2 = HF folder, $3 = log
    cd $M && RUN=$1 HF_FOLDER=$2 setsid -f python3 t09-ending.py >> $3 2>&1 < /dev/null
}

[[ -e $DST ]] && { log "$DST exists; nothing done"; exit 1; }
for p in $(pgrep -f "t09-ending.p[y]"); do kill "$p"; done
log "T0.9 ending script stopped"

before=$(stat -c %i:%Y $SRC/last.pt)
log "waiting for T0.9's next save (last.pt $before)"
while [[ "$(stat -c %i:%Y $SRC/last.pt)" == "$before" ]]; do sleep 3; done
log "new save"; sleep 40
for p in $(pgrep -f "start-t06.s[h] single"); do kill -TERM "$p"; pkill -P "$p" -x sleep; done
for i in $(seq 1 90); do pgrep -f "src/tppo[2].py --out $SRC " > /dev/null || break; sleep 2; done
for p in $(pgrep -f "src/tppo[2].py --out $SRC "); do kill -9 "$p"; done
sleep 5
log "T0.9 stopped at last.pt $(stat -c %i:%Y $SRC/last.pt)"

cd $K/game-t06
export KF_OBS_VERSION=3 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
if python3 $M/t09-to-t10.py $SRC $DST --hf-prefix $HF_PREFIX --check && python3 $M/t10-load-check.py $DST/last.pt; then
    echo "== T0.9 stopped $(date -u) at its save of $(stat -c %y $SRC/last.pt | cut -c1-19); continues as T1.0 in $DST (topology inputs dropped, switch-t10.sh); do not restart T0.9" >> $K/runs/T0.9.log
    watchdog T1.0
    log "T1.0 watchdog started"
    ending $DST $HF_PREFIX $K/runs/t10-ending.log
    log "T1.0 ending script started"
    for p in $(pgrep -f "backup-shm.s[h]"); do kill "$p"; pkill -P "$p" -x sleep; done
    RUN_NAME=T1.0 setsid -f bash $M/backup-shm.sh >> $K/backup.log 2>&1 < /dev/null
    log "backup loop now on T1.0"
else
    log "conversion FAILED; starting T0.9 again"
    rm -rf "$DST"
    watchdog T0.9
    ending $SRC models/2026-11-28/T0.9 $K/runs/t09-ending.log
    exit 1
fi
log done
