"""Fused frame physics. CUDA computes in float32 for either caller storage dtype.
Host C uses the requested reference precision. CuPy and host C load on demand.
"""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import weakref

import torch

import tobs as O
from tsim import FRAMES_FROZEN, MAX_H, MAX_W


# The caller owns the arrays for the whole launch. The same pointer ABI is used
# by the device entry point and the host loop. Torch bool occupies one byte.
_INPUTS = ("scale", "half_t", "gx", "gy", "wall_bands", "tx", "ty", "trot", "alive", "frozen", "end_count")
_OUTPUTS = ("out_x", "out_y", "out_rot", "stopped", "contact")
_PARAMS = """
    const kf_storage *scale, const kf_storage *half_t, const kf_storage *gx, const kf_storage *gy,
    const unsigned char *wall_bands, const kf_storage *tx, const kf_storage *ty, const kf_storage *trot,
    const unsigned char *alive, const unsigned char *frozen, const long long *end_count,
    kf_storage *out_x, kf_storage *out_y, kf_storage *out_rot, long long *stopped, unsigned char *contact
"""
_MAZE = """
    const int stride = 2 * KF_MAX_H + 3;
    const kf_storage *xs = gx + e*(KF_MAX_W+1), *ys = gy + e*(KF_MAX_H+1);
    kf_maze m;
#if KF_WIDE_IO
    /* CUDA with float64 caller storage: narrow grid lines once per work item. */
    kf_real local_x[KF_MAX_W+1], local_y[KF_MAX_H+1];
    for (int i=0; i<=KF_MAX_W; ++i) local_x[i]=KF_READ(xs[i]);
    for (int j=0; j<=KF_MAX_H; ++j) local_y[j]=KF_READ(ys[j]);
    m.gx = local_x;
    m.gy = local_y;
#else
    m.gx = xs;
    m.gy = ys;
#endif
    m.bands = wall_bands + (long long)e*(2*KF_MAX_W+3)*stride;
    m.max_x = KF_MAX_W;
    m.max_y = KF_MAX_H;
    m.stride = stride;
    m.scale = KF_READ(scale[e]);
    m.half = KF_READ(half_t[e]);
"""
_ROLLOUT = """
    int tank = ghost / KF_MOVES, e = tank / 2, move = ghost % KF_MOVES;
""" + _MAZE + """
    kf_pose pose = {KF_READ(tx[tank]), KF_READ(ty[tank]), KF_READ(trot[tank])};
    /* _moving_frames: teardown decrements end_count before motion. */
    int limit = KF_HORIZON;
    if (!alive[tank] || frozen[e]) limit = 0;
    else if (!alive[tank ^ 1]) {
        long long ticks = end_count[e] - KF_FROZEN - 1;
        limit = ticks < 0 ? 0 : (ticks < KF_HORIZON ? (int)ticks : KF_HORIZON);
    }
    long long base = (long long)ghost * (KF_HORIZON + 1);
    kf_storage stored_x=tx[tank], stored_y=ty[tank], stored_rot=trot[tank];
    out_x[base]=stored_x; out_y[base]=stored_y; out_rot[base]=stored_rot;
    int first_hit = KF_HORIZON + 1, first_contact = 0;
    for (int t = 1; t <= KF_HORIZON; ++t) {
        if (t <= limit) {
            kf_pose old = pose;
            kf_contact flags = kf_tank_step(&m, &pose, move, 1, 0);
            stored_x=pose.x; stored_y=pose.y; stored_rot=pose.rot;
            if (flags.hit && first_hit > KF_HORIZON) first_hit = t;
            if (t == 1) first_contact = flags.hit || flags.slide;
            /* At a fixed point the next held-button step has the same pose
               and flags. Only first-hit and frame-one contact are observable. */
            if (pose.x == old.x && pose.y == old.y && pose.rot == old.rot) limit = t;
        }
        out_x[base+t]=stored_x; out_y[base+t]=stored_y; out_rot[base+t]=stored_rot;
    }
    stopped[ghost] = first_hit;
    contact[ghost] = (unsigned char)first_contact;
"""


def _precision(real, cuda):
    """The ABI follows tensor storage; native CUDA arithmetic is always float."""
    if real not in ("float", "double"):
        raise ValueError("real must be float or double")
    return (f"#define KF_REAL {'float' if cuda else real}\n"
            f"typedef {real} kf_storage;\n#define KF_WIDE_IO {int(cuda and real == 'double')}\n"
            "#define KF_READ(value) ((KF_REAL)(value))\n")


def _source(real, cuda):
    defines = (_precision(real, cuda) + f"#define KF_MOVES {O.MOVES}\n#define KF_HORIZON {O.HORIZON}\n"
               f"#define KF_MAX_W {MAX_W}\n#define KF_MAX_H {MAX_H}\n#define KF_FROZEN {FRAMES_FROZEN}\n")
    header = Path(__file__).with_name("kphys.h").read_text(encoding="utf-8")
    one = f"KF_INLINE void kf_rollout_one(int ghost, {_PARAMS}) {{\n{_ROLLOUT}\n}}\n"
    arguments = ", ".join((*_INPUTS, *_OUTPUTS))
    if cuda:
        entry = (f'extern "C" __global__ void kf_ghosts(int n, {_PARAMS}) {{\n'
                 f"    int g = blockIdx.x * blockDim.x + threadIdx.x;\n"
                 f"    if (g < n * 2 * KF_MOVES) kf_rollout_one(g, {arguments});\n}}\n")
    else:
        entry = (f"void kf_ghosts(int n, {_PARAMS}) {{\n"
                 f"    for (int g = 0; g < n * 2 * KF_MOVES; ++g) kf_rollout_one(g, {arguments});\n}}\n")
    return defines + header + "\n" + one + entry


def _input_shapes(n):
    return ((n,), (n,), (n, MAX_W + 1), (n, MAX_H + 1), (n, 2*MAX_W + 3, 2*MAX_H + 3),
            (n, 2), (n, 2), (n, 2), (n, 2), (n,), (n,))


def _real(dtype):
    if dtype == torch.float32:
        return "float"
    if dtype == torch.float64:
        return "double"
    raise TypeError(f"unsupported ghost physics dtype {dtype}")


@lru_cache(maxsize=1)
def _cupy():
    try:
        import cupy
    except ImportError:
        return None
    return cupy


def cupy_available():
    return _cupy() is not None


@lru_cache(maxsize=None)
def _raw_kernel(real):
    # CuPy caches the compiled function per device. Its disk cache can also
    # service subsequent processes. Do not contract transform/add operations.
    return _cupy().RawKernel(_source(real, cuda=True), "kf_ghosts",
                             options=("--std=c++17", "--fmad=false"), backend="nvrtc")


@lru_cache(maxsize=64)
def _cupy_context(index, handle):
    cp = _cupy()
    return cp.cuda.Device(index), cp.cuda.ExternalStream(handle, device_id=index)


_wrappers = {}


def _cupy_args(tensors, stream, trim):
    views = []
    for v in tensors:
        # DLPack's detached export owns the storage. Evict it when the actual
        # Torch argument dies, including transient action and output tensors.
        key = (id(v), stream.cuda_stream)
        entry = _wrappers.get(key) if trim else None
        if entry is None or entry[0]() is not v or entry[1].data.ptr != v.data_ptr():
            raw = v.detach()
            if v.dtype == torch.bool:
                raw = raw.view(torch.uint8)
            view = _cupy().from_dlpack(raw)
            if trim:
                owner = weakref.ref(v, lambda _, k=key: _wrappers.pop(k, None))
                _wrappers[key] = (owner, view)
        else:
            view = entry[1]
        views.append(view)
        v.record_stream(stream)
    return views


def _launch_context(cp, index, handle, trim):
    if trim:
        return _cupy_context(index, handle)
    return cp.cuda.Device(index), cp.cuda.ExternalStream(handle, device_id=index)


def ghost_rollouts_kernel(sim, scratch=None):
    """Launch on the simulation device and current Torch stream, with zero-copy DLPack views."""
    from tfeat2 import Ghosts
    cp = _cupy()
    device = sim.tx.device  # concrete device index even if sim.device is just "cuda"
    if cp is None or device.type != "cuda":
        raise RuntimeError("KF_GHOSTS=kernel needs CuPy and a CUDA simulation")
    real = _real(sim.dtype)
    shape = (sim.n, 2, O.MOVES)
    inputs = [getattr(sim, name) for name in _INPUTS]
    # RawKernel takes plain pointers. Reject a malformed/non-contiguous view
    # before handing it to CUDA. These are metadata checks, with no device read.
    types = (sim.dtype,)*4 + (torch.bool,) + (sim.dtype,)*3 + (torch.bool, torch.bool, torch.int64)
    for name, v, dims, dtype in zip(_INPUTS, inputs, _input_shapes(sim.n), types):
        if v.device != device or v.dtype != dtype or v.shape != dims or not v.is_contiguous():
            raise ValueError(f"expected contiguous {name}{dims} on {device} with dtype {dtype}")
    outputs = None if scratch is None else scratch.get("ghosts")
    if outputs is None:
        outputs = [torch.empty((*shape, O.HORIZON + 1), dtype=sim.dtype, device=device) for _ in range(3)]
        outputs.extend((torch.empty(shape, device=device, dtype=torch.int64),
                        torch.empty(shape, device=device, dtype=torch.bool)))
        if scratch is not None:
            scratch["ghosts"] = outputs
    ghosts = sim.n * 2 * O.MOVES
    if ghosts:
        stream = torch.cuda.current_stream(device)
        trim = os.environ.get("KF_TRIM_LAUNCHES") == "1"
        dev, external = _launch_context(cp, device.index, stream.cuda_stream, trim)
        with dev, external:
            views = _cupy_args((*inputs, *outputs), stream, trim)
            _raw_kernel(real)(((ghosts + 127) // 128,), (128,), (cp.int32(sim.n), *views))
    return Ghosts(*outputs)


@lru_cache(maxsize=2)
def load_host(real="double"):
    """Compile once and return rollout(scale, half_t, gx, gy, wall_bands, tx, ty,
    trot, alive, frozen, end_count). Arguments are contiguous NumPy arrays in
    TensorSim layout. Results are NumPy (x, y, rot, stopped, contact) in Ghosts layout.
    """
    import numpy as np

    source = _source(real, cuda=False)
    with tempfile.TemporaryDirectory(prefix="killfield-kphys-", ignore_cleanup_errors=True) as tmp:
        c = Path(tmp, "ghosts.c")
        lib = Path(tmp, "ghosts.so")
        c.write_text(source, encoding="utf-8")
        subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-std=c99", "-O3", "-shared", "-fPIC",
                        "-fno-fast-math", "-ffp-contract=off", str(c), "-lm", "-o", str(lib)], check=True)
        function = ctypes.CDLL(str(lib)).kf_ghosts
    # POSIX keeps the loaded mapping alive after unlink; the ctypes function
    # keeps its CDLL alive. No persistent compiler output or cache is needed.
    dt = np.float64 if real == "double" else np.float32
    types = (dt,)*4 + (np.bool_,) + (dt,)*3 + (np.bool_, np.bool_, np.int64)
    buffer_types = (*types, dt, dt, dt, np.int64, np.bool_)
    function.argtypes = [ctypes.c_int, *(np.ctypeslib.ndpointer(dtype=t, flags=("C_CONTIGUOUS", "ALIGNED"))
                                        for t in buffer_types)]
    function.restype = None

    def rollout(*inputs):
        if len(inputs) != len(_INPUTS):
            raise TypeError(f"expected NumPy arrays {', '.join(_INPUTS)}")
        n = len(inputs[0])
        for name, v, dims in zip(_INPUTS, inputs, _input_shapes(n)):
            if v.shape != dims:
                raise ValueError(f"expected {name}{dims}, got {v.shape}")
        shape = (n, 2, O.MOVES)
        outputs = tuple(np.empty((*shape, O.HORIZON + 1), dtype=dt) for _ in range(3)) + (
            np.empty(shape, dtype=np.int64), np.empty(shape, dtype=np.bool_))
        function(n, *inputs, *outputs)
        return outputs

    return rollout


def ghost_rollouts_host(sim):
    """Explicit serial C fallback. CPU arrays share storage; a CUDA caller requests host transfers."""
    from tfeat2 import Ghosts
    rollout = load_host(_real(sim.dtype))
    arrays = [getattr(sim, name).detach().cpu().contiguous().numpy() for name in _INPUTS]
    return Ghosts(*(torch.from_numpy(v).to(sim.tx.device) for v in rollout(*arrays)))


# The pointer signatures below drive both the typed CUDA entry points and the
# ctypes CPU oracle. Each body owns exactly one output row (or slot or move).
_GEOMETRY = """
R scale half_t gx gy
B wall_bands
"""
_BULLETS = """
R bx by bvx bvy
B b_active b_bounced
I b_owner b_life b_id
"""
_POSE = "R tx ty trot\n"
_GHOST = "R ghost_x ghost_y ghost_rot\n"
_CLOCK = "B alive frozen\nI end_count\n"
_FORECAST = """
R raw_x raw_y vx vy x y
B raw_event raw_bounced bounced event hittable
I ids
"""
_STEP = _GEOMETRY + _POSE + _CLOCK + _BULLETS + """
I actions bullet_depth frame winner fired
B trigger_released hit_something wall_sliding b_just scored
"""
_STEP_LOAD = "int e = unit;\n" + _MAZE + """
    kf_round r;
    r.depth = bullet_depth[e]; r.frame = frame[e]; r.end_count = end_count[e];
    r.frozen = frozen[e]; r.winner = (int)winner[e];
    for (int i=0; i<2; ++i) {
        int a = 2*e+i;
        kf_tank t = {{KF_READ(tx[a]),KF_READ(ty[a]),KF_READ(trot[a])}, alive[a],trigger_released[a],
                     (int)fired[a],hit_something[a],wall_sliding[a]};
        r.tanks[i] = t;
    }
    for (int i=0; i<KF_SLOTS; ++i) {
        int a = e*KF_SLOTS+i;
        kf_slot b = {{KF_READ(bx[a]),KF_READ(by[a]),KF_READ(bvx[a]),KF_READ(bvy[a]),b_bounced[a]},b_active[a],
                     b_just[a],(int)b_owner[a],(int)b_life[a],b_id[a]};
        r.slots[i] = b;
    }
"""
_STEP_STORE = """
    frame[e] = r.frame; end_count[e] = r.end_count; frozen[e] = r.frozen;
    winner[e] = r.winner; bullet_depth[e] = r.depth;
    for (int i=0; i<2; ++i) {
        int a = 2*e+i;
        kf_tank t = r.tanks[i];
        /* Preserve untouched wide storage on inactive/frozen frames. */
        if (!KF_WIDE_IO || (alive[a] && !r.frozen)) {
            tx[a]=t.pose.x; ty[a]=t.pose.y; trot[a]=t.pose.rot;
        }
        alive[a]=t.alive; trigger_released[a]=t.released; fired[a]=t.fired;
        hit_something[a]=t.hit; wall_sliding[a]=t.slide;
    }
    for (int i=0; i<KF_SLOTS; ++i) {
        int a = e*KF_SLOTS+i;
        kf_slot b = r.slots[i];
        if (!KF_WIDE_IO || (!r.frozen && b_active[a] && !b_just[a]) ||
            (!b_active[a] && b.active) || b.id!=b_id[a]) {
            bx[a]=b.p.x; by[a]=b.p.y; bvx[a]=b.p.vx; bvy[a]=b.p.vy;
        }
        b_bounced[a]=b.p.bounced; b_active[a]=b.active; b_just[a]=b.just;
        b_owner[a]=b.owner; b_life[a]=b.life; b_id[a]=b.id;
    }
"""


def _step_body(continuous="0", events="0"):
    return (_STEP_LOAD + f"scored[e] = kf_frame_step(&m, &r, actions + 2*e, {continuous}, {events});\n"
            + _STEP_STORE)


_PRE_STEP = _GEOMETRY + _POSE + _BULLETS + """
I fired bullet_depth
B b_just trigger_released alive frozen fire_now snapped continuous
F rotation
"""
_PRE_STEP_BODY = "int e = unit;\n" + _MAZE + """
    for (int seat = 0; seat < KF_SEATS; ++seat) {
        int a = 2*e + seat;
        continuous[a] = !!isfinite(rotation[a]);
        snapped[a] = 0;
        if (frozen[e] || !alive[a] || (!fire_now[a] && !continuous[a])) continue;
        kf_pose pose = {KF_READ(tx[a]), KF_READ(ty[a]), KF_READ(trot[a])};
        if (fire_now[a]) {
            if (kf_can_fire(trigger_released[a], fired[a])) {
                int base = e * KF_SLOTS, s = 0;
                while (s < KF_SLOTS && b_active[base+s]) ++s;
                int j = base + (s == KF_SLOTS ? 0 : s);
                kf_slot shot = kf_new_shot(&m, pose, seat, ++bullet_depth[e], 0);
                bx[j]=shot.p.x; by[j]=shot.p.y; bvx[j]=shot.p.vx; bvy[j]=shot.p.vy;
                b_active[j]=shot.active; b_just[j]=shot.just; b_bounced[j]=shot.p.bounced;
                b_owner[j]=shot.owner; b_life[j]=shot.life; b_id[j]=shot.id;
                ++fired[a];
            }
            /* The browser releases even when the press could not fire. */
            trigger_released[a] = 1;
        }
        if (continuous[a]) {
            kf_real target = kf_norm((kf_real)rotation[a]);
            if (kf_snap_clear(&m, pose, target)) {
                trot[a] = target;
                snapped[a] = 1;
            }
        }
    }
"""

_LIMIT = """
    int limit = KF_HORIZON;
    if (frozen[e]) limit = 0;
    else if (!(alive[2*e] && alive[2*e+1]))
        limit = (int)kf_clamp((kf_real)(end_count[e]-KF_SCORE_AT-1),0,KF_HORIZON);
"""

# Both trajectory caches are checkpoint state. Read the old head before the
# forward shift, and project raw ticks onto the current settlement clock.
_CACHE = _GEOMETRY + _CLOCK + _BULLETS + _FORECAST + "B projected_alive newborn\nU signs\nI rows\n"
def _cache_body(reset):
    preamble = """
    int i = unit % KF_SLOTS, e = (int)rows[unit / KF_SLOTS], s = e*KF_SLOTS+i;
    long long off = (long long)s*(KF_FORECAST+1);
    """
    return preamble + _MAZE + _LIMIT.replace("KF_HORIZON", "KF_FORECAST") + """
    int birth = b_active[s] && (RESET || ids[s] != b_id[s]);
    newborn[unit] = birth;
    if (birth) {
        kf_projectile p = {KF_READ(bx[s]),KF_READ(by[s]),KF_READ(bvx[s]),KF_READ(bvy[s]),b_bounced[s]};
        for (int t=0; t<=KF_FORECAST; ++t) {
            int events = t ? kf_bullet_step(&m,&p) : 0;
            signs[off+t]=(p.vx<0) | ((p.vy<0)<<1);
            raw_x[off+t]=p.x; raw_y[off+t]=p.y;
            raw_bounced[off+t]=p.bounced; raw_event[off+t]=events!=0;
        }
        vx[s]=p.vx; vy[s]=p.vy;
    } else if (!RESET && !frozen[e]) {
        long long end = off + KF_FORECAST;
        kf_projectile p = {KF_READ(raw_x[end]),KF_READ(raw_y[end]),KF_READ(vx[s]),KF_READ(vy[s]),raw_bounced[end]};
        int events = kf_bullet_step(&m,&p);
        for (int t=0; t<KF_FORECAST; ++t) {
            signs[off+t]=signs[off+t+1];
            raw_x[off+t]=raw_x[off+t+1]; raw_y[off+t]=raw_y[off+t+1];
            raw_bounced[off+t]=raw_bounced[off+t+1]; raw_event[off+t]=raw_event[off+t+1];
        }
        signs[end]=(p.vx<0) | ((p.vy<0)<<1);
        raw_x[end]=p.x; raw_y[end]=p.y; raw_bounced[end]=p.bounced; raw_event[end]=events!=0;
        vx[s]=p.vx; vy[s]=p.vy;
    }
    for (int t=0; t<=KF_FORECAST; ++t) {
        int elapsed = t < limit ? t : limit, moving = t>0 && elapsed==t;
        x[off+t]=raw_x[off+elapsed]; y[off+t]=raw_y[off+elapsed];
        bounced[off+t]=raw_bounced[off+elapsed]; event[off+t]=moving && raw_event[off+t];
        projected_alive[off+t]=b_active[s] && elapsed<b_life[s];
        hittable[off+t]=b_active[s] && moving && elapsed<=b_life[s];
    }
    ids[s]=b_active[s] ? b_id[s] : -1;
    """.replace("RESET", "1" if reset else "0")


_DODGE = _GHOST + """
R scale x y table
B bounced hittable
I stopped b_owner b_id first bits
"""
_DODGE_BODY = """
    int tank=unit/KF_MOVES, e=tank/2, seat=tank%2;
    long long off=(long long)unit*(KF_HORIZON+1);
    int earliest=KF_HORIZON+1, mask=0, own_hit=0;
    long long oldest=0;
    kf_real clearance=4*KF_READ(scale[e]);
    for (int t=1; t<=KF_HORIZON; ++t) {
        kf_real px=KF_READ(ghost_x[off+t]), py=KF_READ(ghost_y[off+t]);
        kf_basis hull=kf_hull(KF_READ(scale[e]),KF_READ(ghost_rot[off+t]));
        for (int i=0; i<KF_SLOTS; ++i) {
            int slot=e*KF_SLOTS+i, own=b_owner[slot]==seat;
            long long j=(long long)slot*(KF_FORECAST+1)+t;
            if (!hittable[j] || (own && !bounced[j])) continue;
            kf_real dx=KF_READ(x[j])-px, dy=KF_READ(y[j])-py, gap=kf_hypot(dx,dy);
            if (gap<clearance) clearance=gap;
            if (!(mask & (1<<i)) && kf_point_in_shape(dx,dy,hull)) {
                mask |= 1<<i;
                if (t<earliest || (t==earliest && b_id[slot]<oldest)) {
                    earliest=t; oldest=b_id[slot]; own_hit=own;
                }
            }
        }
    }
    if (!width) first[unit]=earliest;
    bits[unit]=mask;
    table[4*unit]=kf_time_feature(earliest);
    table[4*unit+1]=clearance/(4*KF_READ(scale[e]));
    table[4*unit+2]=(kf_real)own_hit;
    table[4*unit+3]=kf_time_feature((int)stopped[unit]);
"""

_SHOT = _GEOMETRY + _GHOST + _CLOCK + """
B b_active
I b_owner b_life turns releases times
R table
"""
_SHOT_BODY = """
    int shot=unit%KF_SHOTS, tank=unit/KF_SHOTS, e=tank/2, other=tank^1;
    int release=(int)releases[shot], turn=(int)turns[shot];
    int move=4+(turn>0)-(turn<0);
    long long at=((long long)tank*KF_MOVES+move)*(KF_HORIZON+1)+release;
    kf_pose shooter={KF_READ(ghost_x[at]),KF_READ(ghost_y[at]),KF_READ(ghost_rot[at])};
""" + _MAZE + _LIMIT + """
    kf_projectile p=kf_muzzle(&m,shooter);
    kf_basis stationary=kf_hull(m.scale,shooter.rot);
    int impact[KF_MOVES], first=KF_HORIZON+1, self=KF_HORIZON+1;
    int bounces=0, before_hit=0;
    for (int i=0;i<KF_MOVES;++i) impact[i]=KF_HORIZON+1;
    for (int t=release+1;t<=limit;++t) {
        int events=kf_bullet_step(&m,&p);
        bounces+=events;
        if (first>t && self>t) before_hit=bounces;
        if (self>t && p.bounced && kf_point_in_shape(p.x-shooter.x,p.y-shooter.y,stationary)) self=t;
        for (int i=0;i<KF_MOVES;++i) {
            if (impact[i]<=t) continue;
            long long j=((long long)other*KF_MOVES+i)*(KF_HORIZON+1)+t;
            if (kf_point_in_shape(p.x-KF_READ(ghost_x[j]),p.y-KF_READ(ghost_y[j]),kf_hull(m.scale,KF_READ(ghost_rot[j])))) {
                impact[i]=t;
                if (t<first) first=t;
            }
        }
    }
    int ammo=0;
    for (int i=0;i<KF_SLOTS;++i) {
        int s=e*KF_SLOTS+i;
        ammo+=b_active[s] && b_owner[s]==tank%2 && b_life[s]>release-1;
    }
    kf_storage *row=table+(long long)unit*(KF_MOVES+4);
    for (int i=0;i<KF_MOVES;++i) {
        row[i]=impact[i]<=KF_HORIZON;
        times[(long long)unit*KF_MOVES+i]=impact[i];
    }
    row[KF_MOVES]=kf_time_feature(first); row[KF_MOVES+1]=kf_time_feature(self);
    row[KF_MOVES+2]=kf_clamp((kf_real)before_hit/4,0,1); row[KF_MOVES+3]=ammo<KF_AMMO;
"""

# One row per plan: five turn-to-release paths, stationary, current held move.
_SURVIVAL = _GEOMETRY + _CLOCK + _GHOST + """
R x y motion survival
B bounced hittable b_active
I b_owner releases turns
"""
_SURVIVAL_BODY = """
    int plan=unit%(KF_SHOTS+2), tank=unit/(KF_SHOTS+2), e=tank/2;
    survival[unit]=0;
    if (!alive[tank] || frozen[e]) return;
    int occupied=0;
    for (int i=0; i<KF_SLOTS; ++i) occupied |= b_active[e*KF_SLOTS+i];
    if (!occupied) return;
""" + _MAZE + _LIMIT.replace("KF_HORIZON", "KF_FORECAST") + """
    int horizon=KF_FORECAST, stop=0, move=4;
    if (plan<KF_SHOTS) {
        horizon=KF_HORIZON;
        stop=(int)releases[plan];
        move=4+(turns[plan]>0)-(turns[plan]<0);
    } else if (plan==KF_SHOTS+1) {
        const kf_storage *last=motion+(long long)tank*3*KF_HISTORY;
        move+=3*((last[0]>.5)-(last[0]<-.3125))+(last[2]>.5)-(last[2]<-.5);
        stop=KF_HORIZON;
    }
    long long g=((long long)tank*KF_MOVES+move)*(KF_HORIZON+1);
    kf_pose pose={KF_READ(ghost_x[g]),KF_READ(ghost_y[g]),KF_READ(ghost_rot[g])};
    for (int t=1; t<=horizon && t<=limit; ++t) {
        if (t<=stop) {
            pose.x=KF_READ(ghost_x[g+t]); pose.y=KF_READ(ghost_y[g+t]); pose.rot=KF_READ(ghost_rot[g+t]);
        } else if (plan==KF_SHOTS+1) {
            kf_tank_step(&m,&pose,move,1,0);
        }
        kf_basis hull=kf_hull(m.scale,pose.rot);
        for (int i=0; i<KF_SLOTS; ++i) {
            int slot=e*KF_SLOTS+i;
            long long j=(long long)slot*(KF_FORECAST+1)+t;
            if (hittable[j] && (b_owner[slot]!=tank%2 || bounced[j])
                && kf_point_in_shape(KF_READ(x[j])-pose.x,KF_READ(y[j])-pose.y,hull)) {
                survival[unit]=kf_urgency(t,horizon);
                return;
            }
        }
    }
"""

_COUNT = """
    int tank=unit/KF_SLOTS, bit=1<<(unit%KF_SLOTS), count=0;
    for (int i=0;i<KF_MOVES;++i) count+=(bits[tank*KF_MOVES+i]&bit)!=0;
    counts[unit]=count;
"""
_HISTORY = _POSE + """
R scale previous motion ema
I actions action age b_owner
B newborn fired
"""
_HISTORY_BODY = """
    int e=unit/2, seat=unit%2, shot=0;
    for (int i=0;i<KF_SLOTS;++i) {
        int s=e*KF_SLOTS+i;
        shot |= newborn[s] && b_owner[s]==seat;
    }
    kf_storage *old=previous+3*unit, *hist=motion+(long long)unit*KF_HISTORY*3;
    kf_basis b=kf_axes(KF_READ(old[2])-90,1);
    kf_real speed=4*KF_READ(scale[e])/50, dx=(KF_READ(tx[unit])-KF_READ(old[0]))/speed, dy=(KF_READ(ty[unit])-KF_READ(old[1]))/speed;
    for (int k=KF_HISTORY*3-1;k>=3;--k) hist[k]=hist[k-3];
    hist[0]=dx*b.c+dy*b.s; hist[1]=-dx*b.s+dy*b.c; hist[2]=kf_norm(KF_READ(trot[unit])-KF_READ(old[2]))/10;
    const kf_real alpha=KF_C(0.06058693718652421); /* 1-exp(-1/16) */
    kf_storage *avg=ema+3*unit;
    const kf_real sample[3]={KF_READ(hist[0]),kf_abs(KF_READ(hist[2])),(kf_real)(25*shot)};
    for (int k=0;k<3;++k) avg[k]=KF_READ(avg[k])+alpha*(sample[k]-KF_READ(avg[k]));
    old[0]=tx[unit]; old[1]=ty[unit]; old[2]=trot[unit];
    action[unit]=actions[unit]; fired[unit]=shot;
    age[unit]=shot ? 0 : (age[unit]<KF_HORIZON ? age[unit]+1 : KF_HORIZON);
"""
_RAY = "R tx ty gx gy half_t distance\nB hw vw\nI mw mh\n"
_RAY_HELPER = """
KF_INLINE int kf_slab(kf_real pos,kf_real dir,kf_real lo,kf_real hi,kf_real *start,kf_real *end) {
    if (dir==0) return lo<=pos && pos<=hi;
    kf_real a=(lo-pos)/dir,b=(hi-pos)/dir;
    if (b<a) { kf_real tmp=a; a=b; b=tmp; }
    if (a>*start) *start=a;
    if (b<*end) *end=b;
    return *start<=*end;
}
"""
_RAY_ORIGIN = """
    int tank=unit/width,e=tank/2;
    kf_real ox=KF_READ(tx[tank]),oy=KF_READ(ty[tank]),half=KF_READ(half_t[e]);
"""
_RAY_SWEEP = """
    const kf_storage *xs=gx+e*(KF_MAX_W+1), *ys=gy+e*(KF_MAX_H+1);
    kf_real best=KF_INF;
    for (int y=0;y<=mh[e];++y) {
        kf_real t0=0,t1=best;
        if (!kf_slab(oy,vy,KF_READ(ys[y])-half,KF_READ(ys[y])+half,&t0,&t1)) continue;
        for (int x=0;x<mw[e];++x) {
            if (!hw[(e*(KF_MAX_H+1)+y)*KF_MAX_W+x]) continue;
            kf_real a=t0,b=t1;
            if (kf_slab(ox,vx,KF_READ(xs[x])-half,KF_READ(xs[x+1])+half,&a,&b) && a<best) best=a;
        }
    }
    for (int x=0;x<=mw[e];++x) {
        kf_real t0=0,t1=best;
        if (!kf_slab(ox,vx,KF_READ(xs[x])-half,KF_READ(xs[x])+half,&t0,&t1)) continue;
        for (int y=0;y<mh[e];++y) {
            if (!vw[(e*(KF_MAX_W+1)+x)*KF_MAX_H+y]) continue;
            kf_real a=t0,b=t1;
            if (kf_slab(oy,vy,KF_READ(ys[y])-half,KF_READ(ys[y+1])+half,&a,&b) && a<best) best=a;
        }
    }
    distance[unit]=best;
"""

_BUL_OBS = _POSE + _BULLETS + """
R scale x y bullets
B event hittable projected_alive bounced
U signs
I bits
"""
_BUL_OBS_BODY = """
    int tank=unit/KF_SLOTS,i=unit%KF_SLOTS,e=tank/2,s=e*KF_SLOTS+i;
    kf_storage *out=bullets+(long long)unit*KF_BUL;
    if (!b_active[s]) {
        for (int c=0;c<KF_BUL;++c) out[c]=0;
        return;
    }
    long long base=(long long)s*(KF_FORECAST+1);
    kf_basis b=kf_axes(KF_READ(trot[tank])-90,1);
    kf_real size=8*KF_READ(scale[e]),dx=(KF_READ(bx[s])-KF_READ(tx[tank]))/size,dy=(KF_READ(by[s])-KF_READ(ty[tank]))/size;
    out[0]=dx*b.c+dy*b.s; out[1]=-dx*b.s+dy*b.c;
    kf_real speed=kf_hypot(KF_READ(bvx[s]),KF_READ(bvy[s]));
    kf_real tiny=sizeof(kf_real)==sizeof(float) ? (kf_real)0x1p-126f : (kf_real)0x1p-1022;
    if (speed<tiny) speed=tiny;
    dx=KF_READ(bvx[s])/speed; dy=KF_READ(bvy[s])/speed;
    out[2]=dx*b.c+dy*b.s; out[3]=-dx*b.s+dy*b.c;
    out[4]=b_owner[s]==tank%2; out[5]=b_bounced[s]; out[6]=(kf_real)b_life[s]/KF_LIFE;
    int bounce=KF_HORIZON+1;
    for (int player=0;player<2;++player) {
        kf_real gap=KF_INF;
        int at=0,subject=tank^player;
        for (int t=0;t<=KF_HORIZON;++t) {
            long long j=base+t;
            if (!projected_alive[j] && !hittable[j]) continue;
            kf_real d=kf_hypot(KF_READ(x[j])-KF_READ(tx[subject]),KF_READ(y[j])-KF_READ(ty[subject]));
            if (d<gap) { gap=d; at=t; }
            if (t && t<bounce && event[j] && hittable[j]) bounce=t;
        }
        out[7+2*player]=kf_time_feature(at);
        out[8+2*player]=kf_clamp(gap/(4*KF_READ(scale[e])),0,1);
        int count=0;
        for (int move=0;move<KF_MOVES;++move)
            count+=(bits[subject*KF_MOVES+move] & (1<<i))!=0;
        out[11+player]=(kf_real)count/KF_MOVES;
    }
    out[13]=kf_time_feature(bounce);
    for (int k=0;k<2;++k) {
        int t=(int)kf_clamp((kf_real)b_life[s],0,k ? 24 : 8);
        dx=(KF_READ(x[base+t])-KF_READ(tx[tank]))/size; dy=(KF_READ(y[base+t])-KF_READ(ty[tank]))/size;
        out[14+2*k]=dx*b.c+dy*b.s; out[15+2*k]=-dx*b.s+dy*b.c;
    }
    kf_real closest=KF_INF;
    int pass=0;
    for (int t=1;t<=KF_FORECAST;++t) {
        long long j=base+t;
        if (!hittable[j] || (b_owner[s]==tank%2 && !bounced[j])) continue;
        kf_real d=kf_hypot(KF_READ(x[j])-KF_READ(tx[tank]),KF_READ(y[j])-KF_READ(ty[tank]));
        if (d<closest) { closest=d; pass=t; }
    }
    out[18]=pass ? kf_urgency(pass,KF_FORECAST) : 0;
    out[19]=kf_clamp(closest/(4*KF_READ(scale[e])),0,1);
    if (pass) {
        long long j=base+pass;
        dx=(KF_READ(x[j])-KF_READ(tx[tank]))/size; dy=(KF_READ(y[j])-KF_READ(ty[tank]))/size;
        out[20]=dx*b.c+dy*b.s; out[21]=-dx*b.s+dy*b.c;
        dx=kf_abs(KF_READ(bvx[s]))/speed; dy=kf_abs(KF_READ(bvy[s]))/speed;
        if (signs[j]&1) dx=-dx;
        if (signs[j]&2) dy=-dy;
        out[22]=dx*b.c+dy*b.s; out[23]=-dx*b.s+dy*b.c;
    } else {
        for (int c=20;c<24;++c) out[c]=0;
    }
"""

# Public layer uses the exact eager divisions before rotating into a seat's frame.
_SEAT = _POSE + _CLOCK + """
R scale motion ema survival rays dodge shots pub priv rel glob
I mw mh maze_id b_owner frame action age cell impact
B recent trigger_released hit_something wall_sliding b_active b_bounced next_contact hw vw
U paths sides
F depth
"""
_SEAT_BODY = """
    int a=unit,e=a/2,seat=a%2,other=a^1,map=(int)maze_id[e];
    kf_real sc=KF_READ(scale[e]),x=KF_READ(tx[a])/sc,y=KF_READ(ty[a])/sc;
    kf_real floor_x=kf_floor(x),floor_y=kf_floor(y);
    int cx=(int)kf_clamp(floor_x,0,(kf_real)mw[e]-1), cy=(int)kf_clamp(floor_y,0,(kf_real)mh[e]-1);
    int ox=(int)kf_clamp(kf_floor(KF_READ(tx[other])/sc),0,(kf_real)mw[e]-1);
    int oy=(int)kf_clamp(kf_floor(KF_READ(ty[other])/sc),0,(kf_real)mh[e]-1);
    int here=cx*KF_MAX_H+cy,there=ox*KF_MAX_H+oy, cells=KF_MAX_W*KF_MAX_H;
    long long loc=(long long)map*cells+here;
    cell[a]=here;
    kf_basis b=kf_axes(KF_READ(trot[a])-90,1), o=kf_axes(KF_READ(trot[other])-90,1), heading=kf_axes(KF_READ(trot[a]),1);
    kf_real dx=KF_READ(tx[other])-KF_READ(tx[a]),dy=KF_READ(ty[other])-KF_READ(ty[a]),dist=kf_hypot(dx,dy);
    kf_real ux=dist ? dx/dist : 0,uy=dist ? dy/dist : 0;
    kf_storage *p=pub+(long long)a*KF_PUB;
    int own=0,bounced_count=0,total=0;
    for (int i=0;i<KF_SLOTS;++i) {
        int j=e*KF_SLOTS+i;
        if (b_active[j]) {
            ++total;
            if (b_owner[j]==seat) { ++own; bounced_count+=b_bounced[j]; }
        }
    }
    *p++=x-floor_x; *p++=y-floor_y; *p++=heading.s; *p++=heading.c;
    kf_real rem=kf_mod(KF_READ(trot[a]),10); *p++=(rem<0 ? rem+10 : rem)/10;
    *p++=1-(kf_real)own/KF_AMMO; *p++=(kf_real)bounced_count/KF_AMMO;
    *p++=kf_time_feature((int)age[a]); *p++=alive[a];
    for (int i=0;i<3*KF_HISTORY;++i) *p++=kf_clamp(KF_READ(motion[a*3*KF_HISTORY+i]),-2,2);
    for (int i=0;i<KF_RAYS;++i) *p++=kf_clamp(KF_READ(rays[a*(KF_RAYS+1)+i])/(8*sc),0,1);
    const int single[4]={7,1,3,5};
    for (int i=0;i<4;++i) *p++=next_contact[a*KF_MOVES+single[i]];
    *p++=(kf_real)cx/KF_MAX_W; *p++=(kf_real)cy/KF_MAX_H;
    *p++=depth[loc]==depth[loc] ? (kf_real)depth[loc]/5 : 0;
    *p++=(kf_real)sides[loc]/4;
    for (int i=0;i<KF_MOVES*4;++i) *p++=dodge[a*KF_MOVES*4+i];
    for (int i=0;i<KF_SHOTS*(KF_MOVES+4);++i) *p++=shots[a*KF_SHOTS*(KF_MOVES+4)+i];
    for (int i=0;i<KF_SHOTS*KF_MOVES;++i) *p++=kf_urgency((int)impact[a*KF_SHOTS*KF_MOVES+i],KF_HORIZON);
    for (int i=0;i<KF_SHOTS+2;++i) *p++=survival[a*(KF_SHOTS+2)+i];
    *p++=kf_abs(KF_READ(motion[a*3*KF_HISTORY+2]))>KF_C(1.5);
    kf_storage *pr=priv+6*a;
    pr[0]=trigger_released[a]; pr[1]=hit_something[a]; pr[2]=wall_sliding[a];
    pr[3]=(kf_real)(action[a]/6-1); pr[4]=(kf_real)(action[a]%6/2-1); pr[5]=action[a]%2;
    kf_storage *r=rel+KF_REL*a;
    dx/=8*sc; dy/=8*sc;
    r[0]=dx*b.c+dy*b.s; r[1]=-dx*b.s+dy*b.c; r[2]=dist/(12*sc);
    r[3]=-o.c*b.s+o.s*b.c; r[4]=o.c*b.c+o.s*b.s;
    r[5]=ux*o.s-uy*o.c; r[6]=-ux*o.c-uy*o.s;
    int length=paths[loc*cells+there],sx=0,sy=0;
    r[7]=length==255 ? 1 : (kf_real)length/40;
    const int step_x[4]={0,1,0,-1},step_y[4]={-1,0,1,0};
    for (int step=0;step<2;++step) {
        sx=0; sy=0;
        for (int i=0;length!=255 && i<4;++i) {
            int nx=cx+step_x[i],ny=cy+step_y[i];
            if (nx<0 || nx>=mw[e] || ny<0 || ny>=mh[e]) continue;
            /* Same N,E,S,W bits as the cached maze planes, in byte storage. */
            int wall = step_y[i] ? hw[(e*(KF_MAX_H+1)+cy+(i==2))*KF_MAX_W+cx]
                                 : vw[(e*(KF_MAX_W+1)+cx+(i==1))*KF_MAX_H+cy];
            long long nb=(long long)map*cells+nx*KF_MAX_H+ny;
            if (!wall && paths[nb*cells+there]+1==length) {
                sx=step_x[i]; sy=step_y[i]; break;
            }
        }
        int col=step ? 12 : 8;
        r[col]=sx*b.c+sy*b.s; r[col+1]=-sx*b.s+sy*b.c;
        cx+=sx; cy+=sy;
        if (sx || sy) --length;
    }
    for (int k=0;k<3;++k) r[14+k]=ema[other*3+k];
    r[10]=recent[other]; r[11]=KF_READ(rays[a*(KF_RAYS+1)+KF_RAYS])>dist;
    if (!seat) {
        kf_storage *g=glob+6*e;
        g[0]=(kf_real)(end_count[e]>KF_SCORE_AT ? end_count[e]-KF_SCORE_AT : 0)/(KF_END-KF_SCORE_AT);
        g[1]=(kf_real)frame[e]/1000; g[2]=(kf_real)total/KF_SLOTS;
        g[3]=(kf_real)mw[e]/KF_MAX_W; g[4]=(kf_real)mh[e]/KF_MAX_H; g[5]=sc/100;
    }
"""

# For observe the ray kernel generates the directions itself. The other entry
# accepts arbitrary ray vectors, including parallel and zero components.
_RAY_AUTO_BODY = _RAY_ORIGIN + """
    kf_real vx,vy;
    if (unit%width<KF_RAYS) {
        kf_basis b=kf_axes((KF_READ(trot[tank])+(unit%width)*(kf_real)(360.0/KF_RAYS))-90,1);
        vx=b.c; vy=b.s;
    } else {
        vx=KF_READ(tx[tank^1])-ox; vy=KF_READ(ty[tank^1])-oy;
        kf_real d=kf_hypot(vx,vy);
        if (d>0) { vx/=d; vy/=d; }
    }
""" + _RAY_SWEEP

_FRAME = {
    "reset_mask": (_GEOMETRY + _POSE + """
        B done hw vw bank_hw bank_vw alive trigger_released hit_something wall_sliding b_active b_just frozen
        I maze bank_w bank_h mw mh maze_id picks headings fired bullet_depth end_count winner frame
        D bank_scales
    """, """
        int e=unit;
        if (!done[e]) return;
        int m=maze[e], w=bank_w[m], h=bank_h[m];
        maze_id[e]=m; mw[e]=w; mh[e]=h;
        double size=bank_scales[m];
        scale[e]=size; half_t[e]=floor(size/16);
        for (int x=0;x<=KF_MAX_W;++x) gx[e*(KF_MAX_W+1)+x]=floor(x*size);
        for (int y=0;y<=KF_MAX_H;++y) gy[e*(KF_MAX_H+1)+y]=floor(y*size);
        const int rows=(KF_MAX_H+1)*KF_MAX_W, cols=(KF_MAX_W+1)*KF_MAX_H;
        const int stride=2*KF_MAX_H+3, bands=(2*KF_MAX_W+3)*stride;
        for (int j=0;j<bands;++j) wall_bands[e*bands+j]=0;
        for (int j=0;j<rows;++j) {
            int x=j%KF_MAX_W, y=j/KF_MAX_W;
            if ((hw[e*rows+j]=bank_hw[m*rows+j]))
                for (int d=0;d<3;++d) wall_bands[e*bands+(2*x+1+d)*stride+2*y+1]=1;
        }
        for (int j=0;j<cols;++j) {
            int x=j/KF_MAX_H, y=j%KF_MAX_H;
            if ((vw[e*cols+j]=bank_vw[m*cols+j]))
                for (int d=0;d<3;++d) wall_bands[e*bands+(2*x+1)*stride+2*y+1+d]=1;
        }
        for (int seat=0;seat<2;++seat) {
            int i=2*e+seat, cell=picks[i];
            tx[i]=(cell/KF_MAX_H+.5)*(double)scale[e];
            ty[i]=(cell%KF_MAX_H+.5)*(double)scale[e];
            trot[i]=(headings[i] > 16 ? headings[i]-32 : headings[i])*11.25;
            alive[i]=trigger_released[i]=1;
            hit_something[i]=wall_sliding[i]=0; fired[i]=0;
        }
        for (int i=0;i<KF_SLOTS;++i) b_active[e*KF_SLOTS+i]=b_just[e*KF_SLOTS+i]=0;
        bullet_depth[e]=frame[e]=frozen[e]=0; end_count[e]=winner[e]=-1;
    """),
    "reset_history": (_POSE + """
        B done recent
        I age action
        R previous motion ema
    """, """
        int i=unit;
        if (!done[i/2]) return;
        previous[3*i]=tx[i]; previous[3*i+1]=ty[i]; previous[3*i+2]=trot[i];
        for (int j=0;j<3;++j) ema[3*i+j]=0;
        for (int j=0;j<3*KF_HISTORY;++j) motion[3*KF_HISTORY*i+j]=0;
        age[i]=KF_HORIZON; action[i]=8; recent[i]=0;
    """),
    "masked_rebuild": (_CACHE + "B done", "if (!done[unit/KF_SLOTS]) return;\n" + _cache_body(True)),
    "pre_step": (_PRE_STEP, _PRE_STEP_BODY),
    "step": (_STEP, _step_body()),
    "wheel_step": (_STEP + "B continuous", _step_body("continuous + 2*e")),
    "trace_step": (_STEP + "B continuous\nU events", _step_body("continuous + 2*e", "events + e")),
    "forecast": (_CACHE, _cache_body(False)),
    "rebuild": (_CACHE, _cache_body(True)), "history": (_HISTORY, _HISTORY_BODY),
    "survival": (_SURVIVAL, _SURVIVAL_BODY),
    "shot": (_SHOT, _SHOT_BODY), "dodge": (_DODGE, _DODGE_BODY),
    "move_counts": ("I bits counts", _COUNT),
    "rays": (_RAY + "R dx dy", _RAY_ORIGIN + "kf_real vx=KF_READ(dx[unit]),vy=KF_READ(dy[unit]);\n" + _RAY_SWEEP),
    "obs_rays": (_RAY + "R trot", _RAY_AUTO_BODY), "bullets": (_BUL_OBS, _BUL_OBS_BODY),
    "seat": (_SEAT, _SEAT_BODY),
    "maze": ("I maze_id out_id\nD planes\nR maze", """
        int e=unit/width, offset=unit%width;
        maze[unit]=KF_READ(planes[maze_id[e]*width+offset]);
        if (!offset) out_id[e]=maze_id[e];
    """),
}


_CTYPE = {"R": "kf_storage", "I": "long long", "B": "unsigned char", "U": "unsigned char",
          "F": "float", "D": "double"}

_TOPO_FRAME = {
    "seat_topology": (_SEAT, _SEAT_BODY),
    "topo_build_bank": ("U paths cells\nI edges", """
        topo_build(paths+(long long)unit*TOPO_N*TOPO_N, cells+unit*TOPO_N*TOPO_STRIDE,
                   (TopoWord*)edges+unit*8);
    """),
    "topo_observe": ("U paths cells\nI edges maze_id cell\nR trot pub rel", """
        long long m=maze_id[unit/2];
        topo_seat(paths+m*TOPO_N*TOPO_N,cells+m*TOPO_N*TOPO_STRIDE,(TopoWord*)edges+m*8,
                  (int)cell[unit],(int)cell[unit^1],KF_READ(trot[unit]),
                  pub+(long long)(unit+1)*KF_PUB-4,rel+(long long)(unit+1)*KF_REL-8);
    """),
}


@lru_cache(None)
def _signature(name):
    params = []
    registry = _TOPO_FRAME if name in _TOPO_FRAME else _LEAF_FRAME if name in _LEAF_FRAME else _FRAME
    for line in registry[name][0].splitlines():
        if line.strip():
            tag, *names = line.split()
            params.extend((tag, field) for field in names)
    return params


def _frame_source(real, cuda, leaf=False, topology=False):
    constants = dict(MAX_W=MAX_W, MAX_H=MAX_H, MOVES=O.MOVES, SHOTS=O.SHOTS, HORIZON=O.HORIZON,
                     FORECAST=O.FORECAST, HISTORY=O.HISTORY, RAYS=O.RAYS, PUB=O.PUB, REL=O.REL, BUL=O.BUL)
    if topology:
        constants["PUB"], constants["REL"] = O.widths(O.TOPO_VERSION)
    defines = "".join(f"#define KF_{k} {v}\n" for k, v in constants.items())
    source = _precision(real, cuda) + defines + Path(__file__).with_name("kphys.h").read_text()
    source += "KF_INLINE kf_real kf_time_feature(int t) {return (kf_real)(t<KF_HORIZON?t:KF_HORIZON)/KF_HORIZON;}\n"
    source += ("#define KF_INF ((kf_real)__int_as_float(0x7f800000))\n" if cuda
               else "#define KF_INF ((kf_real)INFINITY)\n")
    source += _RAY_HELPER
    if topology:
        from ttopo import HELPERS
        source += HELPERS
    elif not cuda and os.environ.get("KF_WASM_CONTRACT") == "3":
        # The packaged WASM header defines KF_CONTRACT. Its v2 seat kernel
        # writes the same compact prefix as before. Only the final ABI widens.
        from ttopo import HELPERS
        source += "\n#ifdef KF_CONTRACT\n#undef KF_CONTRACT\n#define KF_CONTRACT 3\n" + HELPERS + "\n#endif\n"
    registry = _TOPO_FRAME if topology else _LEAF_FRAME if leaf else _FRAME
    for name, (_, body) in registry.items():
        params = ", ".join(f"{_CTYPE[tag]} *{field}" for tag, field in _signature(name))
        arguments = ", ".join(field for _, field in _signature(name))
        source += f"\nKF_INLINE void one_{name}(int unit,int width,{params}) {{\n{body}\n}}\n"
        if cuda:
            source += f'\nextern "C" __global__ void frame_{name}(int n,int width,{params}) {{\n'
            source += "int unit=blockIdx.x*blockDim.x+threadIdx.x; if(unit>=n) return;\n"
        else:
            source += f"\nvoid frame_{name}(int n,int width,{params}) {{ for(int unit=0;unit<n;++unit) {{\n"
        source += f"one_{name}(unit,width,{arguments});" + ("\n}\n" if cuda else "\n}}\n")
    return source


@lru_cache(None)
def _frame_module(real, cuda, leaf=False, topology=False):
    source = _frame_source(real, cuda, leaf, topology)
    if cuda:
        return _cupy().RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    with tempfile.TemporaryDirectory(prefix="killfield-frame-", ignore_cleanup_errors=True) as tmp:
        c = Path(tmp, "frame.c")
        lib = Path(tmp, "frame.so")
        c.write_text(source)
        subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-std=c99", "-O3", "-fPIC", "-shared",
                        "-fno-fast-math", "-ffp-contract=off", str(c), "-lm", "-o", str(lib)], check=True)
        return ctypes.CDLL(str(lib))


@lru_cache(None)
def _frame_function(real, device_index, name):
    mod = _frame_module(real, device_index is not None, name in _LEAF_FRAME, name in _TOPO_FRAME)
    if device_index is not None:
        return mod.get_function("frame_" + name)
    fn = getattr(mod, "frame_" + name)
    fn.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * len(_signature(name))
    fn.restype = None
    return fn


def frame_enabled(sim):
    """Explicit kernel on CPU uses the host C build for conformance testing."""
    mode = os.environ.get("KF_FRAME")
    if mode is None:
        return sim.device.type == "cuda" and cupy_available()
    if mode == "tensor":
        return False
    if mode != "kernel" or sim.device.type not in ("cpu", "cuda"):
        raise ValueError(f"invalid KF_FRAME={mode!r} on {sim.device}")
    if sim.device.type == "cuda" and not cupy_available():
        raise RuntimeError("KF_FRAME=kernel needs CuPy on CUDA")
    return True


def _launch(name, sim, units, width=0, *, tensors=None, **overrides):
    if units == 0:
        return
    device = sim.tx.device
    real = _real(sim.dtype)
    types = dict(R=sim.dtype, I=torch.long, B=torch.bool, U=torch.uint8, F=torch.float32, D=torch.float64)
    args = []
    for tag, field in _signature(name):
        if field in overrides:
            v = overrides[field]
        elif tensors is not None and field in tensors:
            v = tensors[field]
        else:
            v = getattr(sim, field)
        if v.dtype != types[tag] or v.device != device or not v.is_contiguous():
            raise ValueError(f"invalid {field} for {name}: expected contiguous {types[tag]} on {device}")
        args.append(v)
    if device.type == "cpu":
        _frame_function(real, None, name)(units, width, *(v.data_ptr() for v in args))
        return
    cp = _cupy()
    stream = torch.cuda.current_stream(device)
    trim = os.environ.get("KF_TRIM_LAUNCHES") == "1"
    dev, external = _launch_context(cp, device.index, stream.cuda_stream, trim)
    with dev, external:
        views = _cupy_args(args, stream, trim)
        fn = _frame_function(real, device.index, name)
        fn(((units+127)//128,), (128,), (cp.int32(units), cp.int32(width), *views))


def frame_pre_step(sim, fire_now, rotation):
    snapped, continuous = torch.empty_like(sim.alive), torch.empty_like(sim.alive)
    _launch("pre_step", sim, sim.n, snapped=snapped, continuous=continuous,
            fire_now=fire_now.contiguous(), rotation=rotation.contiguous())
    return snapped, continuous


def frame_reset_mask(sim, done, bank_scales):
    bank = sim.bank
    maze = torch.randint(len(bank), (sim.n,), device=sim.device, generator=sim.gen)
    noise = torch.rand(sim.n, MAX_W * MAX_H, device=sim.device, generator=sim.gen)
    picks = noise.masked_fill(~bank.reach[maze], -1).topk(2, dim=1).indices
    headings = torch.randint(32, (sim.n, 2), device=sim.device, generator=sim.gen)
    _launch("reset_mask", sim, sim.n, done=done, maze=maze, picks=picks, headings=headings,
            bank_w=bank.w, bank_h=bank.h, bank_hw=bank.hw, bank_vw=bank.vw, bank_scales=bank_scales)


def frame_reset_features(sim, feat, done):
    _launch("reset_history", sim, sim.n*2, done=done, tensors=vars(feat), recent=feat.fired)
    forecast = feat.forecast
    _launch("masked_rebuild", sim, sim.n*O.SLOTS, done=done, rows=sim.env_ids,
            newborn=torch.empty_like(sim.b_active), tensors=vars(forecast),
            alive=sim.alive, projected_alive=forecast.alive)


def frame_step(sim, actions, continuous=None, events=None):
    if actions.shape != (sim.n, 2):
        raise ValueError("actions must have shape [n,2]")
    scored = torch.empty_like(sim.frozen)
    args = dict(scored=scored, actions=actions.to(dtype=torch.long).contiguous())
    if events is not None:
        if continuous is None:
            continuous = torch.zeros_like(sim.alive)
        _launch("trace_step", sim, sim.n, events=events, continuous=continuous, **args)
    elif continuous is not None:
        _launch("wheel_step", sim, sim.n, continuous=continuous, **args)
    else:
        _launch("step", sim, sim.n, **args)
    return scored


def frame_forecast(sim, forecast, env=None):
    reset = env is not None
    rows = sim.env_ids if env is None else sim.env_ids[env].contiguous()
    newborn = sim.b_active.new_empty((rows.numel(), O.SLOTS))
    _launch("rebuild" if reset else "forecast", sim, newborn.numel(), rows=rows, newborn=newborn,
            tensors=vars(forecast), alive=sim.alive, projected_alive=forecast.alive)
    return newborn


def frame_history(sim, feat, actions, newborn):
    _launch("history", sim, sim.n*2, tensors=vars(feat), actions=actions.to(dtype=torch.long).contiguous(),
            newborn=newborn)


def _ghost_pose(ghost):
    return dict(ghost_x=ghost.x, ghost_y=ghost.y, ghost_rot=ghost.rot)


def frame_dodge_rows(sim, ghost, f, scratch=None):
    shape = (sim.n, 2, O.MOVES)
    if scratch is None:
        table = sim.tx.new_empty((*shape, O.DODGE_COLS))
        bits, first = (sim.fired.new_empty(shape) for _ in range(2))
    else:
        table, bits = scratch["dodge"], scratch["bits"]
        first = None
    _launch("dodge", sim, bits.numel(), int(first is None), tensors=vars(f), **_ghost_pose(ghost),
            stopped=ghost.stopped, bits=bits, first=bits if first is None else first, table=table)
    return table, bits, first


def frame_dodge(sim, ghost, f):
    """The standalone table API returns move counts. Observe reduces the same bits in the bullet kernel."""
    table, bits, first = frame_dodge_rows(sim, ghost, f)
    counts = sim.fired.new_empty((sim.n, 2, O.SLOTS))
    _launch("move_counts", sim, counts.numel(), bits=bits, counts=counts)
    return table, counts, first


def frame_shot(sim, ghost, turns, releases, scratch=None):
    shape = (sim.n, 2, O.SHOTS)
    table = sim.tx.new_empty((*shape, O.SHOT_COLS)) if scratch is None else scratch["shots"]
    times = sim.fired.new_empty((*shape, O.MOVES)) if scratch is None else scratch["impact"]
    _launch("shot", sim, sim.n*2*O.SHOTS, **_ghost_pose(ghost), turns=turns, releases=releases,
            times=times, table=table)
    return table, times


def frame_rays(sim, dx=None, dy=None, *, scratch=None):
    auto = dx is None
    if not auto and (dx.shape != dy.shape or dx.ndim != 3 or dx.shape[:2] != sim.tx.shape):
        raise ValueError("ray directions must have shape [n,2,rays]")
    width = O.RAYS+1 if auto else dx.shape[-1]
    out = sim.tx.new_empty((sim.n, 2, width)) if scratch is None else scratch["rays"]
    args = {} if auto else dict(dx=dx.contiguous(), dy=dy.contiguous())
    _launch("obs_rays" if auto else "rays", sim, out.numel(), width, distance=out, **args)
    return out


def frame_bullets(sim, f, bits):
    bullets = sim.tx.new_empty((sim.n, 2, O.SLOTS, O.BUL))
    _launch("bullets", sim, sim.n*2*O.SLOTS, tensors=vars(f), bits=bits,
            projected_alive=f.alive, bullets=bullets)
    return bullets, sim.b_active[:, None].expand(-1, 2, -1)


def frame_assemble(sim, feat, ghost, dodge, shots, impact, bullets, mask, rays, scratch=None):
    from tfeat2 import _indices
    turns, releases, *_ = _indices(sim.tx.device)
    survival = sim.tx.new_empty((sim.n, 2, O.SHOTS+2)) if scratch is None else scratch["survival"]
    _launch("survival", sim, survival.numel(), tensors=vars(feat.forecast), **_ghost_pose(ghost),
            motion=feat.motion, turns=turns, releases=releases, survival=survival, alive=sim.alive)
    version = getattr(feat, "contract_version", O.VERSION)
    npub, nrel = O.widths(version)
    pub, priv, rel = (sim.tx.new_empty((sim.n, 2, cols)) for cols in (npub, O.PRIV, nrel))
    glob = sim.tx.new_empty((sim.n, O.GLOB))
    cell = torch.empty_like(sim.fired)
    seat_kernel = "seat_topology" if version == O.TOPO_VERSION else "seat"
    _launch(seat_kernel, sim, sim.n*2, tensors=vars(feat), recent=feat.fired, rays=rays, dodge=dodge,
            shots=shots, impact=impact, survival=survival, next_contact=ghost.contact, pub=pub, priv=priv, rel=rel, glob=glob, cell=cell,
            paths=sim.bank.path, depth=sim.bank.dead_end, sides=sim.bank.open_sides)
    if version == O.TOPO_VERSION:
        from ttopo import fill
        fill(sim, cell, pub, rel)
    if os.environ.get("KF_MAZE_BANK_INDEX") == "1":
        from tnet import BankObservation
        return BankObservation(pub, priv, rel, glob, bullets, mask, cell,
                               sim.bank.observation_planes(sim.dtype, native=True), sim.maze_id.clone())
    maze = sim.tx.new_empty((sim.n, O.MAZE_PLANES, O.MAX_H, O.MAX_W))
    out_id = torch.empty_like(sim.maze_id)
    _launch("maze", sim, maze.numel(), O.MAZE_PLANES*O.CELLS, planes=sim.bank.planes, maze=maze, out_id=out_id)
    return O.Obs(pub, priv, rel, glob, bullets, mask, cell, maze, out_id)




# Collection-only kernels. All rows supplied by the caller have two live seats.
_LEAF_FRAME = {}
_LEAF_FRAME["leaf_counts"] = (_GHOST + """
I rows b_owner
R x y scale counts
B b_active bounced hittable
""", """
    int slot=unit%KF_SLOTS, tank=unit/KF_SLOTS, seat=tank%2;
    int e=(int)rows[tank/2], s=e*KF_SLOTS+slot, count=0;
    if (!b_active[s]) { counts[unit]=0; return; }
    const int moves[7]={4,7,1,6,8,0,2};
    for (int m=0;m<7;++m) {
        long long g=((long long)(2*e+seat)*KF_MOVES+moves[m])*(KF_HORIZON+1);
        for (int t=1;t<=20;++t) {
            long long j=(long long)s*(KF_FORECAST+1)+t;
            if (!hittable[j] || (b_owner[s]==seat && !bounced[j])) continue;
            if (kf_point_in_shape(KF_READ(x[j])-KF_READ(ghost_x[g+t]),
                                  KF_READ(y[j])-KF_READ(ghost_y[g+t]),
                                  kf_hull(KF_READ(scale[e]),KF_READ(ghost_rot[g+t])))) {
                ++count; break;
            }
        }
    }
    counts[unit]=(kf_real)count/7;
""")

_LEAF_FRAME["leaf_shots"] = (_GEOMETRY + _GHOST + """
I rows
R shot_extra
""", """
    int k=unit%3, tank=unit/3, e=(int)rows[tank/2], a=2*e+tank%2;
    const int moves[3]={4,3,5};
    long long g=((long long)a*KF_MOVES+moves[k])*(KF_HORIZON+1)+1;
    long long target=((long long)(a^1)*KF_MOVES+4)*(KF_HORIZON+1);
    kf_pose shooter={KF_READ(ghost_x[g]),KF_READ(ghost_y[g]),KF_READ(ghost_rot[g])};
""" + _MAZE + """
    kf_projectile p=kf_muzzle(&m,shooter);
    kf_basis own=kf_hull(m.scale,shooter.rot);
    kf_real best=KF_INF;
    int count=0, stopped=0;
    for (int t=2;t<=28;++t) {
        int events=kf_bullet_step(&m,&p);
        kf_real dx=p.x-KF_READ(ghost_x[target+t]), dy=p.y-KF_READ(ghost_y[target+t]);
        kf_real d2=dx*dx+dy*dy;
        if (d2<best) best=d2;
        if (!stopped) {
            count+=events;
            stopped=kf_point_in_shape(dx,dy,kf_hull(m.scale,KF_READ(ghost_rot[target+t]))) ||
                    (p.bounced && kf_point_in_shape(p.x-shooter.x,p.y-shooter.y,own));
        }
    }
    shot_extra[2*unit]=1/(1+kf_sqrt(best)/(KF_C(0.5)*m.scale));
    shot_extra[2*unit+1]=kf_clamp((kf_real)count/4,0,1);
""")


_LEAF_FRAME["leaf_still_owner"] = (_POSE + """
I rows b_id b_owner
R pub scale x y owner_hit
B bounced hittable
""", """
    int e=(int)rows[unit/2], seat=unit%2, tank=2*e+seat;
    kf_real u=KF_READ(pub[(long long)tank*KF_PUB+196]);
    owner_hit[unit]=0;
    if (u<=0) return;
    int t=(int)kf_clamp(12/u-12+KF_C(.5),1,KF_FORECAST);
    kf_basis hull=kf_hull(KF_READ(scale[e]),KF_READ(trot[tank]));
    int found=0;
    long long oldest=0;
    for (int i=0;i<KF_SLOTS;++i) {
        int s=e*KF_SLOTS+i, own=b_owner[s]==seat;
        long long j=(long long)s*(KF_FORECAST+1)+t;
        if (!hittable[j] || (own && !bounced[j]) || (found && b_id[s]>=oldest)) continue;
        if (kf_point_in_shape(KF_READ(x[j])-KF_READ(tx[tank]),KF_READ(y[j])-KF_READ(ty[tank]),hull)) {
            oldest=b_id[s]; found=1; owner_hit[unit]=(kf_real)own;
        }
    }
""")


def leaf_measurements(sim, ghost, forecast, obs, rows):
    """Only nonrecoverable values, in the row order of the sampled states."""
    counts = sim.tx.new_empty((len(rows), 2, O.SLOTS))
    shots = sim.tx.new_empty((len(rows), 2, 3, 2))
    _launch("leaf_counts", sim, counts.numel(), rows=rows, counts=counts,
            tensors=vars(forecast), **_ghost_pose(ghost))
    _launch("leaf_shots", sim, shots.numel() // 2, rows=rows, shot_extra=shots, **_ghost_pose(ghost))

    # The survival table already gives the exact hit frame. Resolve its oldest
    # dangerous hitting slot in creation order (including final-lifetime ticks).
    own = sim.tx.new_empty((len(rows), 2))
    _launch("leaf_still_owner", sim, own.numel(), rows=rows, pub=obs.pub,
            tensors=vars(forecast), owner_hit=own)
    # bul[13] aliases "48" and "absent". Save only the ambiguous tail.
    tail = forecast.event[rows, :, 48:] & forecast.hittable[rows, :, 48:]
    ambiguous = obs.bullets[rows, 0, :, 13] == 1
    bounce_tail = torch.where(ambiguous & tail.any(-1), tail.byte().argmax(-1) + 48, 0)
    return dict(moves_hit=counts, shot_extra=shots, still_own_hit=own, bounce_tail=bounce_tail)
