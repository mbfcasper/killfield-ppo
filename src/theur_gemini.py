"""Gemini's pass-two decision. Each live seat keeps a round-local search cache.
CUDA plans in float32 and host C in float64, independently of TensorSim storage.
Bind previous_actions or record both executed actions after every external step.
"""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import torch
from tsim import MAX_W, MAX_H, SLOTS

MEM_BYTES = 1216
WORK_BYTES = 88 * 1024
CUDA_MEM_BYTES = 624
CUDA_WORK_BYTES = 53 * 1024
CUDA_WARP_WORK_BYTES = 44 * 1024


def _seat_bytes(cuda, layout):
    if not cuda:
        return MEM_BYTES, WORK_BYTES
    return CUDA_MEM_BYTES, CUDA_WARP_WORK_BYTES if layout == "warp" else CUDA_WORK_BYTES


_NAMES = ("mw", "mh", "gx", "gy", "wall_bands", "tx", "ty", "trot", "alive", "frozen",
          "trigger_released", "bx", "by", "bvx", "bvy", "b_active", "b_owner", "b_life",
          "b_bounced", "b_id", "previous", "mask", "memory", "rng", "scratch", "actions")
_SIGNATURE = """
 const long long *mw,const long long *mh,
 const input_real *gx,const input_real *gy,const unsigned char *wall_bands,
 const input_real *tx,const input_real *ty,const input_real *trot,
 const unsigned char *alive,const unsigned char *frozen,const unsigned char *trigger_released,
 const input_real *bx,const input_real *by,const input_real *bvx,const input_real *bvy,
 const unsigned char *b_active,const long long *b_owner,const long long *b_life,
 const unsigned char *b_bounced,const long long *b_id,const long long *previous,
 const unsigned char *mask,unsigned char *memory,long long *rng,unsigned char *scratch,long long *actions
"""
_BIND = """
GM_FN void gm_bind(gm_state *g,int unit,unsigned char *memory,unsigned char *scratch) {
    g->lane=unit%GM_LANES;
    g->work=((gm_tables *)scratch)+unit/GM_LANES;
    g->env=&g->work->env[g->lane];
    g->policy=&g->work->policy[g->lane];
    g->memory=(gm_memory *)(memory+(long long)unit*MEM_BYTES);
}
GM_FN kf_maze gm_maze(int width,int height,const kf_real *gx,const kf_real *gy,const unsigned char *bands) {
    kf_real scale=gm_min(692/(width+GM_R(0.125)),400/(height+GM_R(0.125)));
    kf_maze maze={gx,gy,bands,width,height,2*MAX_H+3,scale,GM_MATH(floor)(scale/16)};
    return maze;
}
"""
_BODY = """
    int e=unit/2,seat=unit%2;
    if (GM_WORKER==0) actions[unit]=8;
    if(!mask[e*mask_env_stride+seat*mask_seat_stride] || frozen[e] || !alive[unit]) return;
    int width=(int)mw[e],height=(int)mh[e];
    if(width<1 || width>MAX_W || height<1 || height>MAX_H) return;
    gm_state g;
    gm_bind(&g,unit,memory,scratch);
#ifdef GM_WARP
    __shared__ gm_shared shared;
    g.shared=&shared;
    g.bullets=shared.bullets;
    kf_real *lines_x=shared.gx,*lines_y=shared.gy;
    typedef char maze_fits[(MAX_W<=12 && MAX_H<=10)?1:-1];
    const int band_count=(2*MAX_W+3)*(2*MAX_H+3);
    const unsigned char *source=wall_bands+(long long)e*band_count;
    for(int i=GM_WORKER;i<band_count;i+=32) shared.bands[i]=source[i];
    if(GM_WORKER<=width) lines_x[GM_WORKER]=gx[e*(MAX_W+1)+GM_WORKER];
    if(GM_WORKER<=height) lines_y[GM_WORKER]=gy[e*(MAX_H+1)+GM_WORKER];
    GM_SYNC();
    g.maze=gm_maze(width,height,lines_x,lines_y,shared.bands);
#else
    kf_real lines_x[MAX_W+1],lines_y[MAX_H+1];
    for(int i=0;i<=width;++i) lines_x[i]=gx[e*(MAX_W+1)+i];
    for(int i=0;i<=height;++i) lines_y[i]=gy[e*(MAX_H+1)+i];
    g.maze=gm_maze(width,height,lines_x,lines_y,wall_bands+(long long)e*(2*MAX_W+3)*(2*MAX_H+3));
#endif
    g.mySeat=seat; g.oppSeat=1-seat;
    int opp=2*e+g.oppSeat;
    gm_tank me={(kf_real)tx[unit],(kf_real)ty[unit],(kf_real)trot[unit],alive[unit]};
    gm_tank other={(kf_real)tx[opp],(kf_real)ty[opp],(kf_real)trot[opp],alive[opp]};
    g.me=me; g.opp=other;
    g.previousOppMove=(int)(previous[opp]/2);
    if(g.previousOppMove<0 || g.previousOppMove>8) return;
    g.triggerReleased=trigger_released[unit];
    g.count=0;
    if (GM_WORKER==0) {
      for(int s=0;s<KF_SLOTS;++s) {
          int i=e*KF_SLOTS+s;
          if(!b_active[i]) continue;
          gm_bullet b={(kf_real)bx[i],(kf_real)by[i],(kf_real)bvx[i],(kf_real)bvy[i],(int)b_owner[i],b_bounced[i],(int)b_life[i],b_id[i]};
          int j=g.count++;
          while(j>0 && g.bullets[j-1].id>b.id) {g.bullets[j]=g.bullets[j-1]; --j;}
          g.bullets[j]=b;
      }
    }
    g.count=GM_FROM0(g.count);
    GM_SYNC();
    g.rng=(unsigned int)rng[unit];
    // All lanes must finish reading the RNG before the leader commits it.
    GM_SYNC();
    int action=kf_heur_gemini_act(&g,0);
    if(GM_WORKER==0) {
        actions[unit]=action;
        rng[unit]=g.rng;
    }
"""
# Advance a second C policy entirely on the oracle's public poses and tracker.
# Dedicated persistent tables retain tactical-field and trajectory history.
_SHADOW = """
void gemini_counts(const gm_tables *tables,int seat,int *work) {
    work[0]=tables[seat].policy[0].tankSteps;
    work[1]=tables[seat].policy[0].bulletSteps;
}
int gemini_shadow(int width,int height,int seat,const double *gx,const double *gy,const unsigned char *bands,
                  const double *poses,int count,const double *bullets,const int *tracked,
                  unsigned char *memory,long long *rng,unsigned char *scratch) {
    if(width<1 || width>MAX_W || height<1 || height>MAX_H || seat<0 || seat>1 ||
       count<0 || count>KF_SLOTS || tracked[0]<0 || tracked[0]>8) return -1;
    gm_state g;
    gm_bind(&g,seat,memory,scratch);
    g.maze=gm_maze(width,height,gx,gy,bands);
    g.mySeat=seat; g.oppSeat=1-seat;
    const double *m=poses+4*seat,*o=poses+4*(1-seat);
    gm_tank me={m[0],m[1],m[2],(int)m[3]}, opp={o[0],o[1],o[2],(int)o[3]};
    g.me=me; g.opp=opp; g.count=count; g.previousOppMove=tracked[0]; g.triggerReleased=tracked[2];
    for(int i=0;i<count;++i) {
        const double *p=bullets+7*i;
        gm_bullet b={p[0],p[1],p[2],p[3],(int)p[4],(int)p[5],(int)p[6],i};
        g.bullets[i]=b;
    }
    g.rng=(unsigned int)rng[seat];
    int action=kf_heur_gemini_act(&g,tracked);
    rng[seat]=g.rng;
    return action;
}
"""


def _source(real, cuda, layout="thread"):
    if real not in ("double", "float"):
        raise ValueError("input storage must be float or double")
    folder = Path(__file__).parent
    header = (folder / "kheur_gemini.h").read_text().replace('#include "kphys.h"', (folder / "kphys.h").read_text())
    mem_bytes, work_bytes = _seat_bytes(cuda, layout)
    plan_type = "float" if cuda else "double"
    warp = cuda and layout == "warp"
    lanes = 32 if cuda and not warp else 1
    define = "#define GM_WARP 1\n" if warp else ""
    src = (define + f"#define KF_REAL {plan_type}\n#define GM_LANES {lanes}\n" + header
           + f"\ntypedef {real} input_real;\n#define MAX_W {MAX_W}\n#define MAX_H {MAX_H}\n"
           f"#define MEM_BYTES {mem_bytes}\n#define WORK_BYTES {work_bytes}\n"
           "typedef char memory_fits[sizeof(gm_memory)<=MEM_BYTES?1:-1];\n"
           "typedef char work_fits[sizeof(gm_tables)<=GM_LANES*WORK_BYTES?1:-1];\n" + _BIND)
    if not cuda:
        src = "#define GM_COUNT_WORK 1\n" + src
    strides = "long long mask_env_stride,long long mask_seat_stride"
    src += f"GM_FN void gemini_one(int unit,{strides},{_SIGNATURE}) {{\n{_BODY}\n}}\n"
    call = "gemini_one(i,mask_env_stride,mask_seat_stride," + ",".join(_NAMES) + ");"
    if cuda:
        index = "blockIdx.x" if warp else "blockDim.x*blockIdx.x+threadIdx.x"
        src += (f'extern "C" __global__ void gemini(int n,{strides},{_SIGNATURE}) {{\n'
                f"int i={index}; if(i<n) {call}\n}}\n")
    else:
        src += f"void gemini(int n,{strides},{_SIGNATURE}) {{ for(int i=0;i<n;++i) {call} }}\n" + _SHADOW
    return src


@lru_cache(None)
def load_host(real="double"):
    """Build and return the typed ctypes library used by GeminiGPU on CPU and by the replay oracle."""
    with tempfile.TemporaryDirectory(prefix="killfield-gemini-") as tmp:
        source, lib = Path(tmp, "gemini.c"), Path(tmp, "gemini.so")
        source.write_text(_source(real, False))
        subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-std=c99", "-O3", "-fPIC", "-shared",
                        "-ffp-contract=off", "-fno-fast-math", str(source), "-lm", "-o", str(lib)], check=True)
        module = ctypes.CDLL(str(lib))
    num, ptr = ctypes.c_int, ctypes.c_void_p
    module.gemini.argtypes = [num, ctypes.c_longlong, ctypes.c_longlong] + [ptr]*len(_NAMES)
    module.gemini.restype = None
    module.gemini_shadow.argtypes = [num]*3 + [ptr]*4 + [num] + [ptr]*5
    module.gemini_shadow.restype = num
    module.gemini_counts.argtypes = [ptr,num,ptr]
    module.gemini_counts.restype = None
    return module


@lru_cache(None)
def _kernel(device, real, layout):
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.RawKernel(_source(real, True, layout), "gemini", options=("--std=c++17", "--fmad=false"))


class GeminiGPU:
    """One Gemini instance per environment-seat. False mask entries return neutral action 8.

    rng_seed accepts a scalar or arena rngSeed values broadcastable to [n,2].
    A bound previous_actions tensor (e.g. FeatureState.action) must be updated in place.
    Otherwise record both executed actions each frame via step or record_actions.
    """
    def __init__(self, sim, previous_actions=None, *, rng_seed=0):
        self.sim = sim
        self.device = sim.tx.device
        if sim.dtype not in (torch.float32, torch.float64) or self.device.type not in ("cpu", "cuda"):
            raise ValueError("Gemini supports CPU/CUDA float32 and float64 simulations")
        self.real = "float" if sim.dtype == torch.float32 else "double"
        self.layout = os.environ.get("KF_HEUR_LAYOUT", "warp") if self.device.type == "cuda" else "thread"
        if self.layout not in ("thread", "warp"):
            raise ValueError("KF_HEUR_LAYOUT must be 'thread' or 'warp'")
        shape = (sim.n, 2)
        mem_bytes, work_bytes = _seat_bytes(self.device.type == "cuda", self.layout)
        self.memory = torch.zeros((*shape, mem_bytes), device=self.device, dtype=torch.uint8)
        lanes = 32 if self.device.type == "cuda" and self.layout == "thread" else 1
        rows = ((2*sim.n + lanes-1)//lanes)*lanes
        self.scratch = torch.empty((rows, work_bytes), device=self.device, dtype=torch.uint8)
        seed = torch.as_tensor(rng_seed, device=self.device, dtype=torch.long).expand(shape)
        mix = seed & 0xffffffff
        self.rng = torch.where(mix != 0, mix, 0x9e3779b9)
        self.previous = previous_actions if previous_actions is not None else torch.full_like(sim.fired, 8)
        self._buttons(self.previous)
        # Simulator buffers can be rebound by the eager backend. Validate each
        # pointer against its layout before passing it to the unstrided C ABI.
        n = sim.n
        self._layout = {}
        for names, shape, dtype in (
            ("mw mh", (n,), torch.long), ("frozen", (n,), torch.bool),
            ("gx", (n,MAX_W+1), sim.dtype), ("gy", (n,MAX_H+1), sim.dtype),
            ("wall_bands", (n,2*MAX_W+3,2*MAX_H+3), torch.bool),
            ("tx ty trot", (n,2), sim.dtype), ("alive trigger_released", (n,2), torch.bool),
            ("bx by bvx bvy", (n,SLOTS), sim.dtype),
            ("b_active b_bounced", (n,SLOTS), torch.bool),
            ("b_owner b_life b_id", (n,SLOTS), torch.long),
        ):
            for name in names.split():
                self._layout[name] = (shape,dtype)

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

    def act(self, mask):
        sim = self.sim
        if mask.shape != sim.tx.shape or mask.dtype != torch.bool or mask.device != self.device:
            raise ValueError("expected a boolean seat mask [n,2] on the simulation device")
        out = torch.empty_like(sim.fired)
        extras = dict(previous=self.previous, mask=mask, memory=self.memory, rng=self.rng, scratch=self.scratch,
                      actions=out)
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
            load_host(self.real).gemini(2*sim.n, *mask.stride(),
                                       *(v.data_ptr() for v in args))
        else:
            import cupy as cp
            stream = torch.cuda.current_stream(self.device)
            with cp.cuda.Device(self.device.index), cp.cuda.ExternalStream(stream.cuda_stream, device_id=self.device.index):
                arrays = [cp.from_dlpack(v.view(torch.uint8) if v.dtype == torch.bool else v.detach()) for v in args]
                for v in args:
                    v.record_stream(stream)
                seats = 2 * sim.n
                if self.layout == "warp":
                    grid, block = (seats,), (32,)
                else:
                    grid, block = ((seats+63)//64,), (64,)
                _kernel(self.device.index, self.real, self.layout)(
                    grid, block, (cp.int32(seats), *(cp.int64(v) for v in mask.stride()), *arrays))
        return out
