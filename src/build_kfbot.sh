#!/usr/bin/env bash
# Run on Linux with wasi-sdk and the project's CPU torch environment.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
out=${1:-kfbot.wasm}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
flags=()
fast=0
export KF_WASM_CONTRACT=${KF_WASM_CONTRACT:-2}
case "$KF_WASM_CONTRACT" in 2|3) ;; *) echo "expected KF_WASM_CONTRACT=2 or 3" >&2; exit 2;; esac
for option in "${@:2}"; do
    case "$option" in
        --test) flags+=(-DKFBOT_TEST) ;;
        --fast) flags+=(-DKFBOT_FAST); fast=1 ;;
        *) echo "unknown build option: $option" >&2; exit 2 ;;
    esac
done
# Use Rust's bare-Wasm target math (the engine's target), including its
# compiler-builtins archive, ahead of WASI libc. No JS Math imports.
cat > "$tmp/math.rs" <<'RS'
#[no_mangle] pub extern "C" fn r21_sin(x: f64) -> f64 { x.sin() }
#[no_mangle] pub extern "C" fn r21_cos(x: f64) -> f64 { x.cos() }
#[no_mangle] pub extern "C" fn r21_hypot(x: f64,y: f64) -> f64 { x.hypot(y) }
RS
rustc --target wasm32-unknown-unknown --crate-name r21_math --crate-type staticlib \
    -C panic=abort -C opt-level=3 "$tmp/math.rs" -o "$tmp/libmath.a"
PYTHONPATH="$src" python3 - "$tmp/kfbot_kernels.h" "$fast" <<'PY'
from pathlib import Path
import sys
import tkern as k
import os
import tobs

# Reuse exactly the host f64 kernels of tfeat2, including the cache and masks.
# Only the temporary header is generated. The normal training build is untouched.
header = """#include <math.h>
extern double r21_sin(double), r21_cos(double), r21_hypot(double,double);
#define sin r21_sin
#define cos r21_cos
#define hypot r21_hypot
""" + f"#define KF_CONTRACT {os.environ['KF_WASM_CONTRACT']}\n" + k._source("double", False)
# A dodge-table prefix has live arithmetic until it first calls wall
# separation or sliding. Record this while producing the existing ghosts.
import re
tank = re.search(r"^KF_INLINE kf_contact kf_tank_step\(.*?^\}", header, re.M | re.S)[0]
ghost = tank.replace("kf_tank_step(", "kf_ghost_step(int *exact,")
for call in ("kf_separate(p, hull, base, v)", "kf_careful(m, v, move, turn, base, display, &contact)"):
    if ghost.count(call) != 1:
        raise ValueError("changed ghost wall path")
    ghost = ghost.replace(call, "{ *exact=0; " + call + "; }")
entry = "KF_INLINE void kf_rollout_one("
step = "kf_contact flags = kf_tank_step(&m, &pose, move, 1, 0);"
if header.count(entry) != 1 or header.count(step) != 1:
    raise ValueError("changed ghost rollout")
header = header.replace(entry, "static int exact_ghost_ticks[2*KF_MOVES];\n" + ghost + "\n" + entry)
header = header.replace("int first_hit = KF_HORIZON + 1, first_contact = 0;",
                        "int first_hit = KF_HORIZON + 1, first_contact = 0;\n"
                        "    int exact=1; exact_ghost_ticks[ghost]=KF_HORIZON;")
header = header.replace(step, "kf_contact flags = kf_ghost_step(&exact,&m,&pose,move,1,0);\n"
                        "            if (!exact && exact_ghost_ticks[ghost]>=t) exact_ghost_ticks[ghost]=t-1;")
frame = k._frame_source("double", False)
if sys.argv[2] == "1":
    header += "\nstatic kf_basis ghost_hull[2*KF_MOVES*(KF_HORIZON+1)];\n"
    for expression, cached in (
        ("kf_hull(KF_READ(scale[e]),KF_READ(ghost_rot[off+t]))", "ghost_hull[off+t]"),
        ("kf_hull(m.scale,KF_READ(ghost_rot[j]))", "ghost_hull[j]"),
    ):
        if frame.count(expression) != 1:
            raise ValueError(f"changed ghost hull lookup: {expression}")
        frame = frame.replace(expression, cached)
header += frame
pub, rel = tobs.widths(int(os.environ["KF_WASM_CONTRACT"]))
header += f"\n#define KFBOT_OBS_PUB {pub}\n#define KFBOT_OBS_REL {rel}\n"
# The observer follows Rust's multiplication order in separation and sliding.
# Keep the training kernels' own order for counterfactuals and feature tests.
physics = Path(k.__file__).with_name("kphys.h").read_text()
names = ("kf_separate", "kf_careful", "kf_tank_step", "kf_frame_step")
for name in names:
    body = re.search(r"^KF_INLINE [^\n]+ " + name + r"\(.*?^\}", physics, re.M | re.S)[0]
    if name == "kf_separate":
        body = body.replace("(kf_real)ring / 5", "(base * ring) / 5").replace(
            "radius * base, diag = (radius * diagonal) * base", "radius, diag = diagonal * radius")
    if name == "kf_careful":
        body = body.replace("0.30 * normal / remaining", "0.30 * (normal / remaining)")
    for old in names:
        body = body.replace(old + "(", old + "_live(")
    header += "\n" + body + "\n"
    if name == "kf_frame_step":
        step = "kf_bullet_step(m, &b->p)"
        if body.count(step) != 1:
            raise ValueError("changed live bullet advance")
        search_frame = body.replace("kf_frame_step_live(", "kf_matrix_frame(").replace(
            step, "matrix_bullet(m,r,s)")
        Path(sys.argv[1]).with_name("kfbot_search_frame.h").write_text(search_frame)
aliases = {
    "shot": {"table": "shots"}, "dodge": {"table": "dodge"},
    "obs_rays": {"distance": "rays"}, "history": {"fired": "recent"},
    "seat": {"impact": "times"},
}
for name in ("rebuild", "forecast", "history", "shot", "dodge", "survival", "obs_rays", "bullets", "seat"):
    args = [aliases.get(name, {}).get(v, v) for _, v in k._signature(name)]
    header += f"\n#define RUN_{name}(n,w) frame_{name}((n),(w)," + ",".join(f"f.{a}" for a in args) + ")\n"
    if name in ("survival", "rebuild"):
        header += f"#define ROW_{name}(i) one_{name}((i),0," + ",".join(f"f.{a}" for a in args) + ")\n"
Path(sys.argv[1]).write_text(header)
PY
"${WASI_SDK_PATH:-/opt/wasi-sdk}/bin/clang" -O3 -std=c11 -msimd128 -fno-fast-math -ffp-contract=off \
    -mexec-model=reactor -I"$tmp" -Wl,--export-memory -Wl,-z,stack-size=2097152 -Wl,--max-memory=1610612736 \
    ${flags[@]+"${flags[@]}"} "$src/kfbot.c" "$tmp/libmath.a" -lm -o "$out"

