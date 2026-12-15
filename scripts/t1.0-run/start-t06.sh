#!/usr/bin/env bash
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "${T06_ENV:-$here/T0.6.env}"
mode=${1:-single}
lanes= snapshot=384
case "$mode" in
    split)
        bash "$here/start-t06.sh" arm-a & a=$!
        bash "$here/start-t06.sh" arm-b & b=$!
        trap 'kill -TERM "$a" "$b" 2>/dev/null || true' INT TERM
        rc=0
        wait "$a" || rc=$?
        wait "$b" || rc=$?
        exit "$rc" ;;
    # single: rollout, lambda, lanes and snapshot cadence from T0.6.env (192 frames x 4,096 lanes from 2026-11-27).
    single) name=${T06_NAME:-T0.6}; gpus=${T06_GPUS:-0,1,2,3}; port=29760; horizon=${T06_HORIZON:-128}; lam=${T06_LAM:-.99}
            lanes=${T06_LANES:-} snapshot=${T06_SNAPSHOT_EVERY:-384} ;;
    arm-a)  name=T0.6-A;   gpus=0,1;     port=29761; horizon=64;  lam=.985 ;;
    arm-b)  name=T0.6-B;   gpus=2,3;     port=29762; horizon=128; lam=.99 ;;
    smoke)  name=T0.6-smoke-$TRAP_SOURCE-g$KF_ROLLOUT_GRAPH; gpus=0,1,2,3; port=29763; horizon=128; lam=.99 ;;
    *) echo "usage: bash start-t06.sh {single|split|smoke}" >&2; exit 2 ;;
esac
if [[ ${2:-} == --layout ]]; then
    echo "$K/runs/$name $gpus $port $horizon $lam"
    exit 0
fi
cd "$GAME"
IFS=, read -ra devices <<< "$gpus"
out=$K/runs/$name
mkdir -p "$out"
exec 9>"$out/watch.lock"
flock -n 9 || { echo "$name already has a watchdog" >&2; exit 1; }
gpu_fds=()
for gpu in "${devices[@]}"; do
    exec {gpu_lock}>"$K/runs/.t06-gpu-$gpu.lock"
    flock -n "$gpu_lock" || { echo "GPU $gpu is claimed by another T0.6 arm" >&2; exit 1; }
    gpu_fds+=("$gpu_lock")
done

# rankcpus.sh reports physical GPU locality. Divide overlapping NUMA masks
# once across all four ranks, then select the requested physical GPU entries.
locality=$(sh scripts/t1.0-run/rankcpus.sh)
export KF_RANK_CPUS
rank_cpus() {
python3 - "$locality" "$1" <<'PY'
import os
import sys

allowed = os.sched_getaffinity(0)
local = [{int(c) for c in s.split(",") if c} & allowed or allowed for s in sys.argv[1].split(";")]
if not local:
    raise ValueError("No physical GPUs")
groups = [[] for _ in local]
for cpu in sorted(allowed, key=lambda c: (sum(c in group for group in local), c)):
    candidates = [i for i, group in enumerate(local) if cpu in group]
    if candidates:
        groups[min(candidates, key=lambda i: len(groups[i]))].append(cpu)
if not all(groups):
    raise ValueError("Insufficient CPU affinity for disjoint rank masks")
print(";".join(",".join(map(str, groups[int(i)])) for i in sys.argv[2].split(",")))
PY
}

# The GPUs of $gpus that can hold a rank right now. The shared-GPU proxy can hand most of a card to a neighbour
# (GPU 1 offered 5.89 GiB on 2026-11-27 16:24 and its rank ran out of memory before the first save), so every
# (re)start asks each card for its capacity and leaves out the ones under KF_MIN_GPU_GB. A rank needs about 12 GiB
# at 192 frames x 4,096 lanes. The caller supplies only unoccupied cards.
# The proxy ignores CUDA_VISIBLE_DEVICES (2026-11-27 17:50 UTC: with 0,2,3 visible, cuda:1 was still the 6 GiB
# physical GPU 1, and with 2 visible, cuda:0 was physical GPU 0), so cards are probed and chosen by physical index
# with everything visible; the trainer gets them through KF_RANK_GPUS (ranks) and KF_HELPER_GPU (a helper).
healthy_gpus() {
env -u CUDA_VISIBLE_DEVICES python3 - "$1" "${KF_MIN_GPU_GB:-13}" <<'PY'
import sys
import torch
cards, need = sys.argv[1].split(","), float(sys.argv[2])
good = []
for card in cards:
    try:
        free, total = torch.cuda.mem_get_info(int(card))
    except Exception as exc:  # a card the proxy refuses entirely
        print(f"GPU {card}: {type(exc).__name__}", file=sys.stderr)
        continue
    print(f"GPU {card}: capacity {total / 2**30:.1f} GiB, free {free / 2**30:.1f} GiB", file=sys.stderr)
    if total / 2**30 >= need:
        good.append(card)
print(",".join(good))
PY
}
lanes=${lanes:-$((524288 / horizon))}
read -ra rivals <<< "$RIVALS"
trap_args=(--trap-source "$TRAP_SOURCE" --trap-share "$TRAP_SHARE"
           --trap-scan-every "$TRAP_SCAN_EVERY" --trap-scan-lanes "$TRAP_SCAN_LANES"
           --trap-bank-size "$TRAP_BANK_SIZE" --trap-per-round 2 --trap-online-min "$TRAP_ONLINE_MIN"
           --trap-online-ramp "$TRAP_ONLINE_RAMP" --trap-online-share "$TRAP_ONLINE_SHARE")
inputs=("$INIT" "$MAZES" "${rivals[@]}")
if [[ $TRAP_SOURCE != online ]]; then
    inputs+=("$TRAP_BANK")
    trap_args+=(--trap-bank "$TRAP_BANK")
    # The user, 2026-11-27: seed the online bank with the harvested states (mixed mode).
    [[ ${TRAP_PRELOAD:-1} == 1 ]] && trap_args+=(--trap-preload)
fi
for path in "${inputs[@]}"; do
    [[ -r "$path" ]] || { echo "Missing input $path" >&2; exit 1; }
done
# ANCHOR: a ready frozen parent (the v3 run passes T0.5's widened EMA); otherwise it is cut from INIT's EMA.
anchor=${ANCHOR:-$out/T0.5-parent-ema.pt}
parent_steps=$(PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" python3 - "$INIT" "$anchor" "${ANCHOR:+given}" <<'PY'
from pathlib import Path
import sys
import torch
s = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)
if not s.get("ema") or not s.get("policy") or "entropy_decay_steps" not in s:
    raise ValueError("The parent save needs raw policy, EMA and entropy counter")
anchor = Path(sys.argv[2])
if sys.argv[3:] == ["given"]:
    if not anchor.is_file():
        raise ValueError(f"ANCHOR {anchor} is missing")
elif not (anchor.parent / "last.pt").exists() or not anchor.exists():
    tmp = anchor.with_suffix(".tmp")
    torch.save(dict(config=s["config"], contract_version=s["contract_version"], policy=s["ema"]), tmp)
    tmp.replace(anchor)
print(int(s["decisions"]))
PY
)
budget=${T06_STEPS:-40000000000}
if [[ $mode == smoke ]]; then
    budget=$((parent_steps + 80000000))
    SAVE_EVERY=1
    HF_REPO=
fi
common=(--out "$out" --save-every "$SAVE_EVERY" --compile)
initial=(--init-from "$INIT" --device cuda --mazes "$MAZES" --net root --seed 406
         --envs "$lanes" --sim-batch "$lanes" --forward-batch "$lanes" --rollout "$horizon"
         --epochs 1 --minibatch 32768 --stats-rows 65536 --gamma .999 --lam "$lam"
         --init-warmup "${T06_WARMUP:-15}" --warmup-ramp "${T06_RAMP:-40}" --steps "$budget" --lr "${T06_LR:-7e-5}" --lr-steps "${T06_LR_STEPS:-4e10}" --lr-floor .15
         --target-kl .010 --grad-clip 1.0 --value-coef .25 --entropy "${T06_ENTROPY:-.0036}" --entropy-min "${T06_ENTROPY_MIN:-.12}" --entropy-floor .45
         --double-ko -.30 --late-win .85 --undecided -.5 --outcome-head public --league .50 --pool 5
         --snapshot-every "$snapshot" --pfsp-floor .08 --rival-stream --rival-cache 1024 --rival "$anchor"
         --milestone-every 2e8 "${trap_args[@]}")
for rival in "${rivals[@]}"; do initial+=(--rival "$rival"); done
if [[ -n "$HF_REPO" ]]; then initial+=(--hf-repo "$HF_REPO" --hf-prefix "$HF_BASE/$name"); fi

# A running watchdog and its torchrun keep their loaded code. Deploy the trainer
# and this watchdog together at the next natural restart. Only the new master
# creates helper slots, and its first new last.pt supplies the helper settings.
exec >>"$K/runs/$name.log" 2>&1
echo "$(date -u) $name GPUs $gpus port $port graph $KF_ROLLOUT_GRAPH"
failures=0
pid=
declare -A helper_pids streak had_helper helper_at start_crash
grow_every=${KF_GROW_EVERY:-1800}
[[ $grow_every =~ ^[1-9][0-9]*$ ]] || { echo "KF_GROW_EVERY must be positive" >&2; exit 2; }
# Seconds between spare-card probes, read again before every probe: "$out/grow-every" (a positive integer) overrides
# KF_GROW_EVERY without restarting the watchdog, which would restart training.
probe_interval() {
    local v
    v=$(cat "$out/grow-every" 2>/dev/null || true)
    if [[ $v =~ ^[1-9][0-9]*$ ]]; then echo "$v"; else echo "$grow_every"; fi
}
stop_helper() {
    local gpu=$1 child=${helper_pids[$1]} limit=$((SECONDS + 10))
    kill -TERM "$child" 2>/dev/null || true
    kill -TERM -- "-$child" 2>/dev/null || true
    while kill -0 -- "-$child" 2>/dev/null && (( SECONDS < limit )); do sleep .2; done
    kill -KILL -- "-$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
    unset 'helper_pids[$gpu]'
    rm -f "$out/helper-$gpu.pid"
}
stop_helpers() {
    local gpu lock holder fd limit
    for gpu in "${!helper_pids[@]}"; do stop_helper "$gpu"; done
    # Also drain standalone helpers and survivors of an earlier watchdog. A
    # recycled PID cannot own the recorded open file in the departed process.
    for gpu in "${devices[@]}"; do
        lock=$out/helper-$gpu.lock
        [[ -f $lock ]] || continue
        limit=$((SECONDS + 10))
        while ! flock -n "$lock" true; do
            if read -r holder fd < "$lock" && [[ $holder =~ ^[0-9]+$ && $fd =~ ^[0-9]+$ ]] &&
                [[ /proc/$holder/fd/$fd -ef $lock ]]; then
                if (( SECONDS < limit )); then kill -TERM "$holder" 2>/dev/null || true
                else kill -KILL "$holder" 2>/dev/null || true; fi
            fi
            sleep .2
        done
    done
}
cleanup() {
    trap '' TERM INT
    stop_helpers
    if [[ -n "$pid" ]]; then kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" || true; fi
}
stop() { exit 143; }
trap cleanup EXIT
trap stop TERM INT
probe_card() (
    # Manual --helpers use the same lease. Hold it across the capacity probe.
    exec {guard}>>"$out/helper-$1.lock"
    flock -n "$guard" || exit 1
    healthy_gpus "$1"
)
probe_spares() {
    local gpu good cpus latest child
    for gpu in "${devices[@]}"; do
        [[ ,$use, != *,"$gpu",* ]] || continue
        child=${helper_pids[$gpu]:-}
        if [[ -n $child ]]; then
            if kill -0 "$child" 2>/dev/null; then continue; fi
            stop_helper "$gpu"
            streak[$gpu]=0
        fi
        # Cards listed in "$out/no-probe-gpus" are never probed: each probe opens a CUDA context, and on 2026-11-27/28
        # the proxy exited seconds after probes of GPU 1, which a co-tenant held down to 2.9 GiB (21:58, 23:19, 00:44).
        if [[ -f $out/no-probe-gpus ]] && grep -qxF "$gpu" <(tr -c '0-9\n' '\n' < "$out/no-probe-gpus"); then
            continue
        fi
        good=$(probe_card "$gpu") || good=
        if [[ $good != "$gpu" ]]; then streak[$gpu]=0; continue; fi
        streak[$gpu]=$(( ${streak[$gpu]:-0} + 1 ))
        (( streak[$gpu] >= 2 )) || continue
        latest=$(stat -c %i:%Y "$out/last.pt" 2>/dev/null || true)
        [[ -n $latest && $latest != "$generation" ]] || continue
        kill -0 "$pid" 2>/dev/null || return 0
        cpus=$(rank_cpus "$gpu")
        echo "$(date -u) starting helper on GPU $gpu, CPUs $cpus"
        # Defer a stop across fork + registration so EXIT always owns the new group.
        stopping=0
        trap 'stopping=1' TERM INT
        (
            exec 9>&-
            for fd in "${gpu_fds[@]}"; do exec {fd}>&-; done
            unset CUDA_VISIBLE_DEVICES KF_RANK_GPUS
            export KF_HELPER_GPU="$gpu" KF_RANK_CPUS="$cpus" KF_WATCHDOG_PID="$$"
            exec setsid taskset -c "$cpus" python3 src/tppo2.py --resume --helper --out "$out"
        ) &
        helper_pids[$gpu]=$!
        had_helper[$gpu]=1
        helper_at[$gpu]=$SECONDS
        echo "${helper_pids[$gpu]}" > "$out/helper-$gpu.pid"
        trap stop TERM INT
        (( ! stopping )) || stop
        streak[$gpu]=0
    done
}
while true; do
    stop_helpers
    # A save is a new inode and mtime: the filesystem recycles inode numbers, so the inode alone missed the 10:12 UTC
    # save on 2026-11-27 and counted two failures in a row.
    generation=$(stat -c %i:%Y "$out/last.pt" 2>/dev/null || true)
    # A resume takes the saved arguments; the structural ones are passed again so a restart keeps the current recipe
    # (the 128 -> 192 switch on 2026-11-27 would otherwise fall back to 128 on the first crash before a save).
    if [[ -n "$generation" ]]; then
        args=(--resume --rollout "$horizon" --lam "$lam" --minibatch 32768 --snapshot-every "$snapshot"
              --steps "$budget" --lr "${T06_LR:-7e-5}" --lr-steps "${T06_LR_STEPS:-4e10}"
              --entropy "${T06_ENTROPY:-.0036}" --entropy-min "${T06_ENTROPY_MIN:-.12}")
    else
        args=("${initial[@]}")
    fi
    # Recheck capacity on natural restarts. last.pt owns the saved layout.
    # "$out/skip-gpus" (e.g. "3") keeps cards out of the regular ranks: saves are collective, so one rank on a card a
    # co-tenant starves of compute (GPU 3 on 2026-11-27 22:0x UTC, 140-250 s per update) stalls the whole run at every
    # save. Such a card can still join as a helper, which takes part in no collective.
    skip=
    [[ -f $out/skip-gpus ]] && skip=$(tr -c '0-9\n' '\n' < "$out/skip-gpus" | grep . || true)
    candidates=$(tr , '\n' <<< "$gpus" | grep -vxF -f <(printf '%s\n' $skip | grep . || true) | paste -sd, - || true)
    [[ -n $skip ]] && echo "$(date -u) skipping GPUs $(echo $skip) for regular ranks ($out/skip-gpus)"
    use=$(healthy_gpus "$candidates")
    IFS=, read -ra cards <<< "$use"
    need=${KF_MIN_GPUS:-3}
    echo "$(date -u) healthy GPUs: ${use:-none}; ranks needed $need"
    if (( ${#cards[@]} < need )); then
        echo "$(date -u) waiting 5 minutes for $need healthy GPUs"
        sleep 300
        continue
    fi
    use=$(IFS=,; echo "${cards[*]}")
    # Each push adds weight / n of a rank's delta, so the step per decision falls as 1 / n. With T06_LR_PER_RANK set,
    # the base learning rate is that value times the number of regular ranks of this start, which keeps the step per
    # decision the same on 2, 3 or 4 cards (the user, 2026-11-28: T0.9 on three cards; 1.5e-5 x 2 = 3.0e-5 is T0.6's
    # step per decision). The last --lr on the command line wins.
    if [[ -n ${T06_LR_PER_RANK:-} ]]; then
        rank_lr=$(awk -v a="$T06_LR_PER_RANK" -v n="${#cards[@]}" 'BEGIN { printf "%.4g", a * n }')
        args+=(--lr "$rank_lr")
        echo "$(date -u) base learning rate $rank_lr for ${#cards[@]} ranks (T06_LR_PER_RANK $T06_LR_PER_RANK)"
    fi
    unset CUDA_VISIBLE_DEVICES
    export KF_RANK_GPUS="$use"
    KF_RANK_CPUS=$(rank_cpus "$use")
    echo "${#cards[@]}" > "$out/ranks"
    echo "$(date -u) start on GPUs $use (${#cards[@]} ranks), CPUs $KF_RANK_CPUS"
    stopping=0
    trap 'stopping=1' TERM INT
    setsid torchrun --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port="$port" \
        --nproc_per_node="${#cards[@]}" src/tppo2.py "${common[@]}" "${args[@]}" &
    pid=$!
    trap stop TERM INT
    (( ! stopping )) || stop
    streak=()
    join_pending=1
    if [[ ${KF_ASYNC_RANKS:-0} == 1 ]] && (( ${#cards[@]} < ${#devices[@]} )); then
        next_probe=$((SECONDS + $(probe_interval)))
        while kill -0 "$pid" 2>/dev/null; do
            for gpu in "${!helper_pids[@]}"; do
                if ! kill -0 "${helper_pids[$gpu]}" 2>/dev/null; then
                    stop_helper "$gpu"
                    streak[$gpu]=0
                fi
            done
            # After a (re)start, bring back the cards that had a helper before (and those listed in "$out/helper-gpus")
            # as soon as the new master has published a save: one healthy probe is enough for them, instead of two
            # probes ten minutes apart (the user, 2026-11-28: GPU 3 should come back by itself after a proxy exit).
            if (( join_pending )); then
                latest=$(stat -c %i:%Y "$out/last.pt" 2>/dev/null || true)
                if [[ -n $latest && $latest != "$generation" ]]; then
                    join_pending=0
                    for gpu in "${!had_helper[@]}" $([[ -f $out/helper-gpus ]] && tr -c '0-9\n' '\n' < "$out/helper-gpus"); do
                        [[ -n $gpu && -z ${start_crash[$gpu]:-} ]] && streak[$gpu]=1
                    done
                    probe_spares
                    next_probe=$((SECONDS + $(probe_interval)))
                fi
            fi
            if (( SECONDS >= next_probe )); then
                probe_spares
                next_probe=$((SECONDS + $(probe_interval)))
            fi
            sleep 1 & wait "$!"
        done
    fi
    rc=0
    wait "$pid" || rc=$?
    pid=
    # A helper started under two minutes before the exit is suspect: 2 of the 4 helper starts on GPU 3 on 2026-11-28
    # (00:23:58, 03:12:58 UTC) were followed by a proxy exit within 10 s. Such a card skips the fast rejoin once and comes
    # back by the normal two probes, so a card that keeps killing the proxy cannot restart the run every few minutes.
    for gpu in "${!helper_at[@]}"; do
        if (( SECONDS - helper_at[$gpu] < 120 )); then
            start_crash[$gpu]=1
            echo "$(date -u) helper on GPU $gpu started $((SECONDS - helper_at[$gpu])) s before this exit; no fast rejoin for it"
        else
            unset 'start_crash[$gpu]'
        fi
    done
    helper_at=()
    stop_helpers
    (( rc != 0 )) || break
    latest=$(stat -c %i:%Y "$out/last.pt" 2>/dev/null || true)
    if [[ "$generation" == "$latest" ]]; then failures=$((failures + 1)); else failures=1; fi
    echo "$(date -u) exit $rc, failures since save $failures"
    # Unlimited restarts (the user, 2026-11-27: "看门狗无限次重启"); compile stays on for every one. KF_MAX_FAILS > 0
    # still caps them (the smoke uses 1). After three failures without a new save, wait 5 minutes between tries.
    if (( ${KF_MAX_FAILS:-0} > 0 && failures >= KF_MAX_FAILS )); then exit "$rc"; fi
    if (( failures >= 3 )); then sleep 300; else sleep 30; fi
done
if [[ $mode == smoke ]]; then
    python3 - "$out" "$parent_steps" "$TRAP_SOURCE" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
with (out / "log.jsonl").open() as stream:
    logs = [json.loads(line) for line in stream]
    final = logs[-1]
ranks = int((out / "ranks").read_text())
assert (ranks == 1 or final.get("event") == "async_final") and (out / "last.pt").is_file()
assert len(final["rank_pushes"]) == ranks and min(final["rank_pushes"]) > 0
cohorts = final["global_by_start"]
rows = [row for group in cohorts.values() for row in group.values()]
assert sum(row["learner_decisions"] for row in rows) == final["learner_decisions"] - int(sys.argv[2])
assert sum(sum(row["results"]) for row in rows) == final["rounds"]
for name in ("fresh", "trap_start"):
    assert sum(sum(row["results"]) for row in cohorts[name].values()) > 0, name
for rank in range(ranks):
    if rank:
        with (out / f"traps-rank-{rank}.jsonl").open() as stream:
            reports = [json.loads(line) for line in stream]
    else:
        reports = [row["trap_curriculum"] for row in logs if "trap_curriculum" in row]
    assert reports, rank
    sources = ("file", "online") if sys.argv[3] == "mixed" else (sys.argv[3],)
    for source in sources:
        assert sum(r[source]["samples"] for r in reports) > 0, (rank, source)
    last = reports[-1]
    print("rank", rank, "final scan seconds / rollout fraction", last["scan_seconds"], last["scan_fraction"],
          "peak fraction", max(r["scan_fraction"] for r in reports), "bank bytes", last["online"]["allocated_bytes"],
          "fill by kind", last["online"]["kinds"])
print("Smoke passed", out, final["rank_pushes"])
PY
fi
