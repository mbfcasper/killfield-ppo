"""Astra pass two, one native decision per live masked seat on CPU or CUDA.

Bind previous_actions to FeatureState.action or record both executed actions
after an external sim.step. AstraGPU.step performs both operations.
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
from theur import FableGPU, heuristic_layout
from tsim import MAX_W, MAX_H, SLOTS

MEM_BYTES = 80
WORK_BYTES = 62 * 1024  # host double scratch
CUDA_WORK_BYTES = 32 * 1024
WARP_WORK_BYTES = 20 * 1024
AUDIT_FIELDS = ("fired","lastShot","lastMove","lastAim","hasOrigin","originX","originY",
                "still","roaming","roamX","roamY","rng","motion")
_NAMES = ("mw", "mh", "frame", "gx", "gy", "wall_bands", "tx", "ty", "trot", "alive", "frozen",
          "bx", "by", "bvx", "bvy", "b_active", "b_owner", "b_life", "b_bounced", "b_id",
          "previous", "mask", "memory", "seeds", "scratch", "actions", "audit", "rounds")
_SIGNATURE = """
 const long long *mw,const long long *mh,const long long *frame,
 const input_real *gx,const input_real *gy,const unsigned char *wall_bands,
 const input_real *tx,const input_real *ty,const input_real *trot,
 const unsigned char *alive,const unsigned char *frozen,
 const input_real *bx,const input_real *by,const input_real *bvx,const input_real *bvy,
 const unsigned char *b_active,const long long *b_owner,const long long *b_life,
 const unsigned char *b_bounced,const long long *b_id,
 const long long *previous,const unsigned char *mask,unsigned char *memory,
 const long long *seeds,unsigned char *scratch,long long *actions,double *audit,const long long *rounds
"""
_BODY = """
 int e=unit/2, seat=unit%2;
 if(!AH_FIRST) actions[unit]=8;
 if(!mask[(long long)e*mask_env_stride+seat*mask_seat_stride] || frozen[e] || !alive[unit]) return;
 ah_memory *mem=(ah_memory *)(memory+(long long)unit*MEM_BYTES);
 if(mw[e]<1 || mw[e]>MAX_W || mh[e]<1 || mh[e]>MAX_H) return;
#if AH_WARP
 __shared__ ah_state s;
 __shared__ ah_shared hot;
 const unsigned char *seat_bands=wall_bands+(long long)e*(2*MAX_W+3)*(2*MAX_H+3);
 for(int j=AH_FIRST;j<(2*MAX_W+3)*(2*MAX_H+3);j+=32) hot.bands[j]=seat_bands[j];
 AH_SYNC();
 if(!AH_FIRST){
 s.hot=&hot;
#else
 ah_state s;
#endif
 s.tab=((ah_tables *)scratch)+unit/AH_LANES;s.lane=unit%AH_LANES;
 s.seat=seat;s.frame=(int)frame[e];s.round=(int)rounds[e];
 s.fighting=alive[unit^1];
 s.diagnostics=0;
 if(!mem->initialized || mem->round!=s.round) ah_reset(mem,(unsigned int)seeds[unit],s.round,seat);
 int w=(int)mw[e],h=(int)mh[e];
 kf_real scale=kf_min(400/(h+KF_C(.125)),692/(w+KF_C(.125))), k=50/(kf_real)(float)scale;
 kf_real xs[MAX_W+1],ys[MAX_H+1];
 for(int i=0;i<=w;++i) xs[i]=gx[e*(MAX_W+1)+i];
 for(int i=0;i<=h;++i) ys[i]=gy[e*(MAX_H+1)+i];
#if AH_WARP
 const unsigned char *bands=hot.bands;
#else
 const unsigned char *bands=wall_bands+(long long)e*(2*MAX_W+3)*(2*MAX_H+3);
#endif
 ah_board(&s,w,h,bands,xs,ys,k,kf_floor(scale/16));
 for(int i=0;i<2;++i){
   int a=2*e+i;
   ah_pose p={(kf_real)tx[a]*k,(kf_real)ty[a]*k,ah_wrap((int)kf_floor((kf_real)trot[a]*4+KF_C(.5)))};
   if(i==seat) s.me=p; else s.enemy=p;
 }
 s.motion=frame[e] && s.fighting ? (int)(previous[unit^1]/2) : 4;
 s.count=0;
 long long ids[KF_SLOTS];
 for(int i=0;i<KF_SLOTS;++i){
   int j=e*KF_SLOTS+i;
   if(!b_active[j]) continue;
   ah_bullet b={(kf_real)bx[j]*k,(kf_real)by[j]*k,(kf_real)bvx[j]*k,(kf_real)bvy[j]*k,(int)b_owner[j],b_bounced[j],250-(int)b_life[j]};
   int n=s.count++;
   while(n>0 && ids[n-1]>b_id[j]){ids[n]=ids[n-1];s.bullets[n]=s.bullets[n-1];--n;}
   ids[n]=b_id[j];s.bullets[n]=b;
 }
 if(want_audit) ah_snapshot(mem,s.motion,audit+unit*13);
#if AH_WARP
 }
 AH_SYNC();
#endif
 if(s.motion<0 || s.motion>8) return;
 int act=kf_heur_astra_act(&s,mem);
 if(!AH_FIRST) actions[unit]=act;
"""

_SHADOW = """
int astra_shadow(int width,int height,int frame,int seat,const double *gx,const double *gy,
                 const unsigned char *bands,const double *poses,int count,const double *bullets,
                 const double *snap,unsigned char *scratch,double *diagnostics){
    if(count<0 || count>KF_SLOTS || seat<0 || seat>1 || width<1 || width>MAX_W ||
       height<1 || height>MAX_H || snap[12]<0 || snap[12]>8) return -1;
    ah_state s;
    s.tab=(ah_tables *)scratch;s.diagnostics=diagnostics;s.lane=0;s.frame=frame;s.seat=seat;s.count=count;
    s.fighting=(int)poses[4*(seat^1)+3];s.motion=(int)snap[12];
    double scale=fmin(400/(height+.125),692/(width+.125)),k=50/(double)(float)scale;
    ah_board(&s,width,height,bands,gx,gy,k,floor(scale/16));
    for(int i=0;i<2;++i){
        ah_pose p={poses[4*i]*k,poses[4*i+1]*k,ah_wrap((int)floor(poses[4*i+2]*4+.5))};
        if(i==seat) s.me=p; else s.enemy=p;
    }
    for(int j=0;j<count;++j){
        const double *a=bullets+7*j;
        ah_bullet b={a[0],a[1],a[2],a[3],(int)a[4],(int)a[5],(int)a[6]};
        s.bullets[j]=b;
    }
    ah_memory m={0};ah_restore(&m,snap);
    return kf_heur_astra_act(&s,&m);
}
"""


@lru_cache(None)
def _lattice(cuda):
    # Derive both lookups from the same coefficients, rounded to the planner precision.
    storage = "static __device__ const" if cuda else "static const"
    values = [(math.sin(i*math.pi/720), math.cos(i*math.pi/720)) for i in range(1440)]
    front = [(-30.5,-40.5),(30.5,-40.5),(-7.5,-53.28125),(7.5,-53.28125),(-15.25,-40.5),(15.25,-40.5)]
    rear = [(x,40.5) for x in (-30.5,30.5,0,-15.25,15.25)]
    probes = front + rear + [(x,y) for x in (-30.5,30.5) for y in (-27,-13.5,0,13.5,27)]
    suffix = "f" if cuda else ""
    def pair(x,y):
        return "{" + x.hex() + suffix + "," + y.hex() + suffix + "}"
    angles = ",".join(pair(*v) for v in values)
    offsets = ",\n".join("{" + ",".join(pair(.275*(x*c-y*b), .275*(x*b+y*c)) for x,y in probes) + "}"
                          for b,c in values)
    arcs = []
    for turn in (-1,0,1):
        lateral = forward = 0.0
        for j in range(1,6):
            sn,cs = values[(8*turn*j)%1440]
            lateral += sn/5
            forward += cs/5
        arcs.append(pair(lateral,forward))
    return (f"{storage} KF_REAL ah_angles[1440][2]={{{angles}}};\n"
            f"{storage} KF_REAL ah_offsets[1440][21][2]={{{offsets}}};\n"
            f"{storage} KF_REAL ah_arc[3][2]={{{','.join(arcs)}}};\n")


def _source(real, cuda, layout="warp"):
    warp = cuda and layout == "warp"
    if real not in ("double", "float"):
        raise ValueError("input storage must be float or double")
    folder = Path(__file__).parent
    header = (folder / "kheur_astra.h").read_text().replace('#include "kphys.h"', (folder / "kphys.h").read_text())
    precision = "float" if cuda else "double"
    src = (f"#define KF_REAL {precision}\n" + _lattice(cuda) + f"#define AH_LATTICE 1\n#define AH_LANES {32 if cuda and not warp else 1}\n#define AH_WARP {int(warp)}\n"
           + header + f"\ntypedef {real} input_real;\n#define MAX_W {MAX_W}\n#define MAX_H {MAX_H}\n"
           f"#define MEM_BYTES {MEM_BYTES}\n#define WORK_BYTES {WARP_WORK_BYTES if warp else CUDA_WORK_BYTES if cuda else WORK_BYTES}\n"
           "typedef char memory_fits[sizeof(ah_memory)<=MEM_BYTES?1:-1];\n"
           "typedef char scratch_fits[sizeof(ah_tables)<=((long long)WORK_BYTES*AH_LANES)?1:-1];\n")
    src += f"AH_FN void astra_one(int unit,int want_audit,long long mask_env_stride,long long mask_seat_stride,{_SIGNATURE}) {{\n{_BODY}\n}}\n"
    argv = ",".join(_NAMES)
    if cuda:
        index = "blockIdx.x" if warp else "blockDim.x*blockIdx.x+threadIdx.x"
        bounds = "__launch_bounds__(32)" if warp else ""
        src += (f'extern "C" __global__ void {bounds} astra(int n,int want_audit,long long mask_env_stride,long long mask_seat_stride,{_SIGNATURE}) {{\n'
                f"int i={index}; if(i<n) astra_one(i,want_audit,mask_env_stride,mask_seat_stride,{argv});\n}}\n")
    else:
        src += (f"void astra(int n,int want_audit,long long mask_env_stride,long long mask_seat_stride,{_SIGNATURE}) {{\n"
                f"for(int i=0;i<n;++i) astra_one(i,want_audit,mask_env_stride,mask_seat_stride,{argv});\n}}\n" + _SHADOW)
    return src


@lru_cache(None)
def load_host(real="double"):
    """Build and return the typed ctypes library used by AstraGPU on CPU and by the replay oracle."""
    with tempfile.TemporaryDirectory(prefix="killfield-astra-") as tmp:
        source, lib = Path(tmp, "astra.c"), Path(tmp, "astra.so")
        source.write_text(_source(real, False))
        subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-std=c99", "-O3", "-fPIC", "-shared",
                        "-ffp-contract=off", "-fno-fast-math", str(source), "-lm", "-o", str(lib)], check=True)
        module = ctypes.CDLL(str(lib))
    num, ptr = ctypes.c_int, ctypes.c_void_p
    module.astra.argtypes = [num, num, ctypes.c_longlong, ctypes.c_longlong] + [ptr]*len(_NAMES)
    module.astra.restype = None
    module.astra_shadow.argtypes = [num]*4 + [ptr]*4 + [num] + [ptr]*4
    module.astra_shadow.restype = num
    return module


@lru_cache(None)
def _kernel(device, real, layout="warp"):
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.RawKernel(_source(real, True, layout), "astra", options=("--std=c++17", "--fmad=false"))


class AstraGPU(FableGPU):
    """Masked Astra decisions. round_number identifies the current arena round (normally one).
    KF_HEUR_LAYOUT=warp|thread selects the CUDA layout at construction (default warp).
    Construct after sim.reset; each subsequent reset(env_ids) advances just those round numbers.
    rng_seed is the per-seat arena rngSeed before Astra's round/seat mixing.
    """
    def __init__(self, sim, previous_actions=None, *, rng_seed=0, round_number=1):
        self.sim = sim
        self.device = sim.tx.device
        self.layout = heuristic_layout(self.device)
        if sim.dtype not in (torch.float32, torch.float64) or self.device.type not in ("cpu", "cuda"):
            raise ValueError("Astra supports CPU/CUDA float32 and float64 simulations")
        self.real = "float" if sim.dtype == torch.float32 else "double"
        shape = (sim.n, 2)
        self.memory = torch.zeros((*shape, MEM_BYTES), device=self.device, dtype=torch.uint8)
        lanes = 32 if self.device.type == "cuda" and self.layout == "thread" else 1
        rows = ((2*sim.n + lanes-1)//lanes)*lanes
        scratch_bytes = (WARP_WORK_BYTES if self.layout == "warp" else
                         CUDA_WORK_BYTES if self.device.type == "cuda" else WORK_BYTES)
        self.scratch = torch.empty((rows, scratch_bytes), device=self.device, dtype=torch.uint8)
        seed = torch.as_tensor(rng_seed, device=self.device, dtype=torch.long).expand(shape)
        self.seeds = (seed & 0xffffffff).contiguous()
        self.rounds = torch.full_like(sim.frame, round_number)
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

    def reset(self, env_ids):
        self.rounds[env_ids] += 1
        self.memory[env_ids] = 0

    def act(self, seats_mask, *, audit=None):
        sim = self.sim
        if seats_mask.shape != sim.tx.shape or seats_mask.dtype != torch.bool or seats_mask.device != self.device:
            raise ValueError("expected a boolean seat mask [n,2] on the simulation device")
        if audit is not None and (audit.shape != (sim.n, 2, len(AUDIT_FIELDS)) or audit.device != self.device
                                  or audit.dtype != torch.float64 or not audit.is_contiguous()):
            raise ValueError("expected a contiguous float64 audit buffer [n,2,13]")
        out = torch.empty_like(sim.fired)
        extras = dict(previous=self.previous, mask=seats_mask, memory=self.memory, seeds=self.seeds, scratch=self.scratch,
                      rounds=self.rounds, actions=out, audit=self._dummy_audit if audit is None else audit)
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
            load_host(self.real).astra(2*sim.n, int(audit is not None), *seats_mask.stride(),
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
