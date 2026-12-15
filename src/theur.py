"""Fable's pass-two decision, shared between host C and CUDA.

Bind previous_actions=feat.action, or call bot.step(executed_actions) instead of
sim.step, or bot.record_actions(executed_actions) after stepping externally.
The previous action is the one actually played, including by a random opponent.
"""
import ctypes
import math
from functools import lru_cache
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import torch
from tsim import MAX_W, MAX_H, SLOTS


# Fixed upper bounds with compile-time checks against the native ABI. Scratch
# is reusable and disposable. Only memory, rng and executed actions persist.
MEM_BYTES = 224
WORK_BYTES = 148 * 1024  # host double scratch
CUDA_WORK_BYTES = 82 * 1024
WARP_WORK_BYTES = 80 * 1024
AUDIT_FIELDS = ("lastMv", "stA", "stN", "stB", "lastEvent", "hFrame", "unstick", "unstickMv", "specShots", "specKills", "won", "lost", "oppFiredLast", "hx", "hy",
                "rng", "jc", "released")
_NAMES = ("mw", "mh", "frame", "gx", "gy", "wall_bands", "tx", "ty", "trot", "alive", "frozen",
          "bx", "by", "bvx", "bvy", "b_active", "b_owner", "b_life", "b_bounced", "b_id",
          "previous", "mask", "memory", "rng", "scratch", "actions", "audit")
_SIGNATURE = """
 const long long *mw,const long long *mh,const long long *frame,
 const input_real *gx,const input_real *gy,const unsigned char *wall_bands,
 const input_real *tx,const input_real *ty,const input_real *trot,
 const unsigned char *alive,const unsigned char *frozen,
 const input_real *bx,const input_real *by,const input_real *bvx,const input_real *bvy,
 const unsigned char *b_active,const long long *b_owner,const long long *b_life,
 const unsigned char *b_bounced,const long long *b_id,
 const long long *previous,const unsigned char *mask,unsigned char *memory,
 long long *rng,unsigned char *scratch,long long *actions,double *audit
"""
_BODY = """
 int e=unit/2, seat=unit%2;
 if(!FH_FIRST) actions[unit]=8;
 if(!mask[(long long)e*mask_env_stride+seat*mask_seat_stride] || frozen[e] || !alive[unit]) return;
 fh_memory *mem=(fh_memory *)(memory+(long long)unit*MEM_BYTES);
 if(mw[e]<1 || mw[e]>MAX_W || mh[e]<1 || mh[e]>MAX_H) return;
#if FH_WARP
 __shared__ fh_state state;
 __shared__ fh_shared hot;
 __shared__ kf_real lines_x[MAX_W+1], lines_y[MAX_H+1];
 fh_work work;
 work.tables=((fh_tables *)scratch)+unit; work.lane=0; work.hot=&hot;
 const unsigned char *seat_bands=wall_bands+(long long)e*(2*MAX_W+3)*(2*MAX_H+3);
 for(int j=FH_FIRST;j<(2*MAX_W+3)*(2*MAX_H+3);j+=32) hot.bands[j]=seat_bands[j];
 FH_SYNC();
 if(!FH_FIRST){
#else
 fh_work work;
 fh_state state;
 kf_real lines_x[MAX_W+1],lines_y[MAX_H+1];
#endif
 for(int i=0;i<=mw[e];++i) lines_x[i]=gx[e*(MAX_W+1)+i];
 for(int i=0;i<=mh[e];++i) lines_y[i]=gy[e*(MAX_H+1)+i];
 state.width=(int)mw[e]; state.height=(int)mh[e]; state.frame=(int)frame[e];
 kf_real scale=kf_min(400/(state.height+KF_C(0.125)),692/(state.width+KF_C(0.125)));
 const int stride=2*MAX_H+3;
#if FH_WARP
 const unsigned char *bands=hot.bands;
#else
 const unsigned char *bands=wall_bands+(long long)e*(2*MAX_W+3)*stride;
#endif
 kf_maze maze={lines_x,lines_y,bands,
               state.width,state.height,stride,scale,kf_floor(scale/16)};
 state.maze=maze;
#if !FH_WARP
 work.tables=((fh_tables *)scratch)+unit/FH_LANES; work.lane=unit%FH_LANES;
 state.work=&work;
#else
 state.work=0;  /* warp workers have private pose and work registers */
#endif
 state.audit=want_audit ? audit+unit*18 : 0;
 for(int i=0;i<2;++i){
   const int j=2*e+i;
   state.pose[i].x=tx[j]; state.pose[i].y=ty[j]; state.pose[i].rot=trot[j];
   state.alive[i]=alive[j];
   state.previous_move[i]=(int)(previous[j]/2);
 }
 state.count=0;
 for(int i=0;i<KF_SLOTS;++i){
   int j=e*KF_SLOTS+i;
   if(!b_active[j]) continue;
   fh_bullet b={(kf_real)bx[j],(kf_real)by[j],(kf_real)bvx[j],(kf_real)bvy[j],(int)b_owner[j],1,b_bounced[j],(int)b_life[j],b_id[j]};
   int k=state.count++;
   while(k>0 && state.bullets[k-1].id>b.id){state.bullets[k]=state.bullets[k-1]; --k;}
   state.bullets[k]=b;
 }
#if FH_WARP
 }
 FH_SYNC();
 unsigned int random=(unsigned int)rng[unit];
 int act=fh_warp_act(&state,&work,seat,mem,&random);
 if(FH_FIRST) return;
 actions[unit]=act;
#else
 unsigned int random=(unsigned int)rng[unit];
 actions[unit]=kf_heur_fable_act(&state,seat,mem,&random);
#endif
 rng[unit]=random;
"""
# Controlled host replay. Positions and tracker records are the JS observations;
# the caller supplies the exact memory immediately before the scoring search.
_SHADOW = """
int fable_shadow(int width,int height,int frame,int seat,const double *gx,const double *gy,
                 const unsigned char *bands,const double *poses,int count,const double *bullets,
                 const double *snap,unsigned char *scratch,double *work_units){
    if(count<0 || count>16 || seat<0 || seat>1 || width<1 || width>MAX_W || height<1 || height>MAX_H ||
       snap[16]<0 || snap[16]>8 || snap[2]<0 || snap[2]>32) return -1;
    fh_state state;
    double scale=fmin(400/(height+0.125),692/(width+0.125));
    kf_maze m={gx,gy,bands,width,height,2*MAX_H+3,scale,floor(scale/16)};
    state.maze=m; state.frame=frame; state.width=width; state.height=height; state.count=count;
    fh_work workspace;
    workspace.tables=(fh_tables *)scratch; workspace.lane=0;
    state.work=&workspace;
    for(int i=0;i<2;++i){
        state.pose[i].x=poses[4*i];state.pose[i].y=poses[4*i+1];state.pose[i].rot=poses[4*i+2];
        state.alive[i]=(int)poses[4*i+3];
    }
    for(int i=0;i<count;++i){
        const double *a=bullets+8*i;
        fh_bullet b={a[0],a[1],a[2],a[3],(int)a[4],(int)a[5],(int)a[6],(int)a[7],i};
        state.bullets[i]=b;
    }
    fh_memory mem={0};
    unsigned int rng;
    fh_audit_read(snap,&mem,&rng);
    fh_bind(state.work,&state,seat);
    int action=fh_choose(state.work,&mem,(int)snap[16],(int)snap[17],&rng);
    *work_units=state.work->WORK;
    return action;
}
"""


def _source(real, cuda, layout="warp"):
    warp = cuda and layout == "warp"
    if real not in ("double", "float"):
        raise ValueError("input storage must be float or double")
    folder = Path(__file__).parent
    header = (folder / "kheur.h").read_text().replace('#include "kphys.h"', (folder / "kphys.h").read_text())
    # Round each coefficient once to the selected planner precision.
    suffix = "f" if cuda else ""
    values = []
    for quarter in range(-1080, 721):
        rad = (quarter * 0.25) * (math.pi / 180.0)
        values.append("{" + math.cos(rad).hex() + suffix + "," + math.sin(rad).hex() + suffix + "}")
    storage = "static __device__ const" if cuda else "static const"
    trig = storage + " KF_REAL fh_lattice[][2]={\n" + ",\n".join(values) + "\n};\n"
    decay = ",".join(math.pow(0.93, k).hex() + suffix for k in range(48))
    trig += storage + " KF_REAL fh_decay_table[]={" + decay + "};\n"
    precision = "float" if cuda else "double"
    src = (f"#define KF_REAL {precision}\n" + trig + "#define FH_CACHED_TRIG 1\n" + f"#define FH_LANES {32 if cuda and not warp else 1}\n#define FH_WARP {int(warp)}\n" + header + f"\ntypedef {real} input_real;\n"
           f"#define MAX_W {MAX_W}\n#define MAX_H {MAX_H}\n#define MEM_BYTES {MEM_BYTES}\n"
           f"#define WORK_BYTES {WARP_WORK_BYTES if warp else CUDA_WORK_BYTES if cuda else WORK_BYTES}\n"
           "typedef char memory_fits[sizeof(fh_memory)<=MEM_BYTES?1:-1];\n"
           "typedef char scratch_fits[sizeof(fh_tables)<=((long long)WORK_BYTES*FH_LANES)?1:-1];\n")
    src += f"FH_FN void fable_one(int unit,int want_audit,long long mask_env_stride,long long mask_seat_stride,{_SIGNATURE}) {{\n{_BODY}\n}}\n"
    argv = ",".join(_NAMES)
    if cuda:
        index = "blockIdx.x" if warp else "blockDim.x*blockIdx.x+threadIdx.x"
        bounds = "__launch_bounds__(32)" if warp else ""
        src += (f'extern "C" __global__ void {bounds} fable(int n,int want_audit,long long mask_env_stride,long long mask_seat_stride,{_SIGNATURE}) {{\n'
                f"int i={index}; if(i<n) fable_one(i,want_audit,mask_env_stride,mask_seat_stride,{argv});\n}}\n")
    else:
        src += (f"void fable(int n,int want_audit,long long mask_env_stride,long long mask_seat_stride,{_SIGNATURE}) {{\n"
                f"for(int i=0;i<n;++i) fable_one(i,want_audit,mask_env_stride,mask_seat_stride,{argv});\n}}\n" + _SHADOW)
    return src


@lru_cache(None)
def load_host(real="double"):
    """Build and return the typed ctypes library used by FableGPU on CPU and by the replay oracle."""
    with tempfile.TemporaryDirectory(prefix="killfield-fable-") as tmp:
        source, lib = Path(tmp, "fable.c"), Path(tmp, "fable.so")
        source.write_text(_source(real, False))
        subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-std=c99", "-O3", "-fPIC", "-shared",
                        "-ffp-contract=off", "-fno-fast-math", str(source), "-lm", "-o", str(lib)], check=True)
        module = ctypes.CDLL(str(lib))
    num, ptr = ctypes.c_int, ctypes.c_void_p
    module.fable.argtypes = [num, num, ctypes.c_longlong, ctypes.c_longlong] + [ptr]*len(_NAMES)
    module.fable.restype = None
    module.fable_shadow.argtypes = [num]*4 + [ptr]*4 + [num] + [ptr]*4
    module.fable_shadow.restype = num
    return module


@lru_cache(None)
def _kernel(device, real, layout="warp"):
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.RawKernel(_source(real, True, layout), "fable", options=("--std=c++17", "--fmad=false"))


def heuristic_layout(device, override=None):
    if device.type != "cuda":
        return "thread"
    layout = os.environ.get(override or "", "") or os.environ.get("KF_HEUR_LAYOUT", "warp")
    if layout not in ("thread", "warp"):
        raise ValueError(f"{override or 'KF_HEUR_LAYOUT'} must be thread or warp")
    return layout


class FableGPU:
    """One Fable instance per environment-seat. False mask entries return neutral action 8.

    CUDA layout is selected at construction via KF_HEUR_LAYOUT=warp|thread (default warp); KF_FABLE_LAYOUT
    overrides it for Fable alone (the warp kernel took over 14 minutes to compile with NVRTC 13.4).
    rng_seed accepts a scalar or arena rngSeed values broadcastable to [n,2].
    A bound previous_actions tensor (e.g. FeatureState.action) must be updated in place.
    Otherwise record both executed actions each frame via step or record_actions.
    """
    def __init__(self, sim, *, rng_seed=0, previous_actions=None):
        self.sim = sim
        self.device = sim.tx.device
        self.layout = heuristic_layout(self.device, "KF_FABLE_LAYOUT")
        if sim.dtype not in (torch.float32, torch.float64) or self.device.type not in ("cpu", "cuda"):
            raise ValueError("Fable supports CPU/CUDA float32 and float64 simulations")
        self.real = "float" if sim.dtype == torch.float32 else "double"
        shape = (sim.n, 2)
        self.memory = torch.zeros((*shape, MEM_BYTES), device=self.device, dtype=torch.uint8)
        lanes = 32 if self.device.type == "cuda" and self.layout == "thread" else 1
        rows = ((2*sim.n + lanes-1)//lanes)*lanes
        scratch_bytes = (WARP_WORK_BYTES if self.layout == "warp" else
                         CUDA_WORK_BYTES if self.device.type == "cuda" else WORK_BYTES)
        self.scratch = torch.empty((rows, scratch_bytes), device=self.device, dtype=torch.uint8)
        seed = torch.as_tensor(rng_seed, device=self.device, dtype=torch.long).expand(shape)
        mix = seed ^ torch.tensor([0, 0x5bd1e995], device=self.device, dtype=torch.long)
        mix = mix & 0xffffffff
        self.rng = torch.where(mix != 0, mix, 0x9e3779b9)
        self.previous = previous_actions if previous_actions is not None else torch.full_like(sim.fired, 8)
        self._buttons(self.previous)
        # Simulator buffers can be rebound by the eager backend. Validate each
        # pointer against its layout before passing it to the unstrided C ABI.
        n = sim.n
        self._layout = {}
        for names, shape, dtype in (
            ("mw mh frame", (n,), torch.long), ("frozen", (n,), torch.bool),
            ("gx", (n,MAX_W+1), sim.dtype), ("gy", (n,MAX_H+1), sim.dtype),
            ("wall_bands", (n,2*MAX_W+3,2*MAX_H+3), torch.bool),
            ("tx ty trot", (n,2), sim.dtype), ("alive", (n,2), torch.bool),
            ("bx by bvx bvy", (n,SLOTS), sim.dtype),
            ("b_active b_bounced", (n,SLOTS), torch.bool),
            ("b_owner b_life b_id", (n,SLOTS), torch.long),
        ):
            for name in names.split():
                self._layout[name] = (shape,dtype)
        self._dummy_audit = torch.empty(1, dtype=torch.float64, device=self.device)

    def _buttons(self, actions):
        if (actions.shape != self.sim.tx.shape or actions.dtype != torch.long or
                actions.device != self.device or not actions.is_contiguous()):
            raise ValueError("expected contiguous int64 actions [n,2] on the simulation device")

    def record_actions(self, actions):
        self._buttons(actions)
        self.previous.copy_(actions)

    def step(self, actions):
        """Standalone driver: advance TensorSim and remember what both seats really executed."""
        self._buttons(actions)
        scored = self.sim.step(actions)
        self.record_actions(actions)
        return scored

    def reset(self, env_ids):
        # startRound is applied on the seat's first live call, as in the arena.
        self.memory[env_ids, :, 0] = 1

    def act(self, seats_mask, *, audit=None):
        sim = self.sim
        if seats_mask.shape != sim.tx.shape or seats_mask.dtype != torch.bool or seats_mask.device != self.device:
            raise ValueError("expected a boolean seat mask [n,2] on the simulation device")
        if audit is not None and (audit.shape != (sim.n, 2, len(AUDIT_FIELDS)) or audit.device != self.device
                                  or audit.dtype != torch.float64 or not audit.is_contiguous()):
            raise ValueError("expected a contiguous float64 audit buffer [n,2,18]")
        out = torch.empty_like(sim.fired)
        extras = dict(previous=self.previous, mask=seats_mask, memory=self.memory, rng=self.rng, scratch=self.scratch,
                      actions=out, audit=self._dummy_audit if audit is None else audit)
        args = []
        for name in _NAMES:
            if name in extras:
                args.append(extras[name])
                continue
            v = getattr(sim,name)
            shape,dtype = self._layout[name]
            if v.shape != shape or v.dtype != dtype or v.device != self.device or not v.is_contiguous():
                raise ValueError(f"invalid simulation buffer {name}: expected contiguous {dtype} {shape} on {self.device}")
            args.append(v)
        if not sim.n:
            return out
        if self.device.type == "cpu":
            load_host(self.real).fable(2*sim.n, int(audit is not None), *seats_mask.stride(),
                                       *(v.data_ptr() for v in args))
        else:
            import cupy as cp
            stream = torch.cuda.current_stream(self.device)
            with cp.cuda.Device(self.device.index), cp.cuda.ExternalStream(stream.cuda_stream, device_id=self.device.index):
                arrays = [cp.from_dlpack(v.view(torch.uint8) if v.dtype == torch.bool else v.detach()) for v in args]
                for v in args:
                    v.record_stream(stream)
                layout = getattr(self, "layout", "warp")
                # A masked or dead seat retires its entire block immediately.
                block = 32 if layout == "warp" else 64
                grid = 2*sim.n if layout == "warp" else (2*sim.n+63)//64
                _kernel(self.device.index, self.real, layout)((grid,), (block,),
                                                       (cp.int32(2*sim.n), cp.int32(audit is not None),
                                                        *(cp.int64(v) for v in seats_mask.stride()), *arrays))
        return out
