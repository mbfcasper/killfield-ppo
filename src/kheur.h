/* Killfield Fable, second-pass policy. The search work counter is part of
 * the policy: changing a probe charge changes the set of evaluated plans.
 * One caller owns one temporary workspace and one persistent seat memory.
 * Compile with KF_REAL=double for the JS reference or float for device play, without fast math or FMA. */
#ifndef KILLFIELD_KHEUR_H
#define KILLFIELD_KHEUR_H
#include "kphys.h"
#ifdef __CUDACC__
#define FH_FN static __device__ inline
#else
#define FH_FN static inline
#endif

typedef struct {
  kf_real x,y,vx,vy;
  int owner,known,bounced,life;
  long long id;
} fh_bullet;

typedef struct fh_work fh_work;
typedef struct {
  fh_work *work;
  double *audit; /* optional pre-decision snapshot for the agreement harness */
  kf_maze maze;
  int width,height,frame,alive[2],previous_move[2],count;
  kf_pose pose[2];
  fh_bullet bullets[16]; /* active only, creation order */
} fh_state;

typedef struct {
  unsigned char pending,initialized;
  int trig,expectShot,lastMv,stA,stN,stB,lastEvent,hFrame,unstick,unstickMv,oppSeen,sawOppDead;
  int specShots,specKills,won,lost,fireSpec,oppFiredLast;
  double hx,hy; /* persistent ABI; narrowed before arithmetic */
  long long spec_id[10];
  int spec_life[10];
} fh_memory;

/* Warp-interleaved columns: neighbouring CUDA lanes accessing the same
 * plan/time index read adjacent values. The host layout uses a single lane. */
#ifndef FH_WARP
#define FH_WARP 0
#endif
#ifndef FH_LANES
#define FH_LANES 1
#endif
typedef kf_real fh_real_lane[FH_LANES];
typedef int fh_int_lane[FH_LANES];
typedef struct {
#if !FH_WARP
  kf_real PLX[21][FH_LANES], PLY[21][FH_LANES];
  unsigned char OPEN[120][FH_LANES];
#endif
#if FH_WARP
  union {
    unsigned int bins[33*22*4][1];
    struct { fh_real_lane SPX[47*32], SPY[47*32]; } scan;
  };
#else
  unsigned int bins[33*22*4][FH_LANES];
#endif
#if !FH_WARP
  int NAVD[120][FH_LANES],NAVM[120][FH_LANES],QUEUE[120][FH_LANES];
#endif
  kf_real RX[16*47][FH_LANES],RY[16*47][FH_LANES], HX[40*33][FH_LANES],HY[40*33][FH_LANES];
#if !FH_WARP
  int rLife[16][FH_LANES],rOwner[16][FH_LANES],rFb[16][FH_LANES],relIdx[16][FH_LANES],eRel[16][FH_LANES],hOff[120][FH_LANES],hC[120][FH_LANES];
  int hitT[120][FH_LANES];
#endif
  kf_real CX[9*47][FH_LANES],CY[9*47][FH_LANES],gainF[9][FH_LANES],kq[9][FH_LANES],kGain[9][FH_LANES];
#if !FH_WARP
  kf_real SPX[47][FH_LANES],SPY[47][FH_LANES];
#endif
  int cFb[9][FH_LANES],fireTrack[9][FH_LANES],kLand[9][FH_LANES],sSafe[9][FH_LANES];
  kf_real OPX[9*47][FH_LANES],OPY[9*47][FH_LANES],OPR[9*47][FH_LANES],OPC[9*47][FH_LANES],OPS[9*47][FH_LANES],wPol[9][FH_LANES];
  int tKill0[9][FH_LANES],eKill[142][FH_LANES];
  kf_real EX[142*14][FH_LANES],EY[142*14][FH_LANES],EC[142*14][FH_LANES],ES[142*14][FH_LANES];
  kf_real MX[9*33][FH_LANES],MY[9*33][FH_LANES],MR[9*33][FH_LANES],pot[9][FH_LANES],guide[9][FH_LANES];
  int mDead[9][FH_LANES],constOwn[9][FH_LANES],bestReal[9][FH_LANES],bestRealF[9][FH_LANES],bestPlanScore[9][FH_LANES],bestPlanN1[9][FH_LANES],bestPlanB[9][FH_LANES],gLand[9][FH_LANES];
  unsigned char constHit[9*120][FH_LANES],bestHyp[9*120][FH_LANES],bestHypF[9*120][FH_LANES];
} fh_tables;
#define FH_AT(w,array,index) ((w)->tables->array[(index)][(w)->lane])

#if FH_WARP
/* Shared per warp: work logs have room for 32 frames x 9 first moves
 * or 10 charge events x 32 concurrent sighting rays. */
typedef struct {
  unsigned char bands[27*23];
  fh_real_lane PLX[21], PLY[21];
  fh_int_lane NAVD[120], NAVM[120], QUEUE[120];
  unsigned char OPEN[120], hit[120][9];
  int rLife[16],rOwner[16],rFb[16],relIdx[16],eRel[16],hOff[120],hC[120];
  int events[32], tail[32], probes[320];
  float charge[320];
  int turn_cost[35], turn_live[35];
  kf_pose turned[35];
  int meta[39], costs[39];
} fh_shared;
#define FH_FIRST ((int)threadIdx.x & 31)
#define FH_STRIDE 32
#define FH_SYNC() __syncwarp()
#define FH_PATH(w,a) ((w)->tables->scan.a+FH_FIRST)
#define FH_BASE(id,len) (id)
#define FH_PITCH(rows) (rows)
#else
#define FH_FIRST 0
#define FH_STRIDE 1
#define FH_SYNC() ((void)0)
#define FH_PATH(w,a) ((w)->tables->a)
#define FH_BASE(id,len) ((id)*(len))
#define FH_PITCH(rows) 1
#endif

struct fh_work {
#if FH_WARP
  fh_shared *hot;
  int recording, events;
#endif
  fh_tables *tables;
  int lane;
  kf_real TX, TY, TR, SX, SY, RX0, RY0;
  const fh_state *state;
  kf_maze maze;
  int MW, MH, NJ, ME, OPP;
  kf_real SCALE, INV, HALF, FWD5, BACK5, SEP, BV, MUZ, EPS, HHW, HHH, BHW, BTIP, HITR2, RR;
  kf_real PF, EREACH, ESTEP, PRX2, WORK, BUDGET;
  int nReal,nRel,nH,nE,eDead0,eLand0,KLAND,LSLAND,SPEC,ownT,ownOff,ownFb;
  kf_real wTot,EOX,EOY,KQ,KGAIN,KTHR_NOW,PBOLD,NAVPOT;
  int GOALC,NTG; kf_real GOALX,GOALY,GSTOP,NTX,NTY;
};

/* Time-major global trajectories in the warp backend; the oracle retains
 * its original index and stride. Shared accessors also preserve lvalues. */
#if FH_WARP
#define FH_SAMPLE(w,a,i,len,rows) ((w)->tables->a[(i)%(len)*(rows)+(i)/(len)][0])
#define FH_COMMON(w,a,i) ((w)->hot->a[(i)][0])
#define FH_META(w,a,i) ((w)->hot->a[(i)])
#define FH_OPEN(w,i) ((w)->hot->OPEN[(i)])
#define FH_HIT(w,i) ((w)->hot->hit[(i)][FH_FIRST])
#define FH_PATH_POS(w,a,i) (FH_PATH(w,a)[32*(i)][0])
#define FH_NAV(w,a) ((w)->hot->a)
#else
#define FH_SAMPLE(w,a,i,len,rows) FH_AT(w,a,i)
#define FH_COMMON(w,a,i) FH_AT(w,a,i)
#define FH_META(w,a,i) FH_AT(w,a,i)
#define FH_OPEN(w,i) FH_AT(w,OPEN,i)
#define FH_HIT(w,i) FH_AT(w,hitT,i)
#define FH_PATH_POS(w,a,i) FH_AT(w,a,i)
#define FH_NAV(w,a) ((w)->tables->a)
#endif

/* Probe charges are small positive integers (3..21). Between fractional
 * charges their additions commute within a float binade. Split at every
 * exponent crossing to retain intermediate round-to-even, even for long
 * escape rollouts. Recorded regions start above 64 or with integral work;
 * all physics/probe totals in a decision are far below 2^23. */
#if FH_WARP
FH_FN float fh_add_probes(float start,int probes){
  while(probes && start!=(int)start){
    int boundary=(int)__int_as_float((__float_as_int(start)&0x7f800000)+0x00800000);
    int until=boundary-(int)start;
    if(until<=0 || until>=probes) break;
    start+=until; probes-=until;
  }
  return start+probes;
}
FH_FN void fh_begin(fh_work *w,int columns){
  w->recording=columns; w->WORK=0; w->events=0;
}
#endif
FH_FN void fh_charge(fh_work *w,kf_real amount){
#if FH_WARP
  if(w->recording){
    int n=w->events++, lane=FH_FIRST;
    w->hot->probes[n*w->recording+lane]=(int)w->WORK;
    w->hot->charge[n*w->recording+lane]=amount;
    w->WORK=0;
    return;
  }
#endif
  w->WORK+=amount;
}
#if FH_WARP
FH_FN void fh_commit(fh_work *w,float start,int lanes){
  int lane=FH_FIRST;
  if(lane<lanes){w->hot->events[lane]=w->events;w->hot->tail[lane]=(int)w->WORK;}
  FH_SYNC();
  /* Inside a single exponent interval, adding a float to a work value
   * advances its mantissa by a fixed integer, with only its low bit
   * relevant to halfway rounding. Evaluate both parities per lane. */
  int word=__float_as_int(start), even=word&~1, end=(word&0x7f800000)+0x00800000;
  int d0=0,d1=0,fast=start>=64 && start<4194304;
  if(lane<lanes && fast){
    float x=__int_as_float(even), y=__int_as_float(even+1);
    for(int j=0;j<w->events;++j){
      int probes=w->hot->probes[j*w->recording+lane];
      float charge=w->hot->charge[j*w->recording+lane];
      x=(x+probes)+charge; y=(y+probes)+charge;
    }
    x+=w->hot->tail[lane]; y+=w->hot->tail[lane];
    fast=__float_as_int(x)<end && __float_as_int(y)<end;
    d0=__float_as_int(x)-even; d1=__float_as_int(y)-(even+1);
  }
  fast=__all_sync(0xffffffffu,fast);
  if(fast){
    for(int i=0;i<lanes;++i){
      int a=__shfl_sync(0xffffffffu,d0,i), b=__shfl_sync(0xffffffffu,d1,i);
      word+=(word&1)?b:a;
      if(word>=end){fast=0;break;}
    }
  }
  if(fast) start=__int_as_float(word);
  else if(!lane){
    for(int i=0;i<lanes;++i){
      for(int t=0;t<w->hot->events[i];++t){
        start=fh_add_probes(start,w->hot->probes[t*w->recording+i]);
        start+=w->hot->charge[t*w->recording+i];
      }
      start=fh_add_probes(start,w->hot->tail[i]);
    }
  }
  w->WORK=__shfl_sync(0xffffffffu,start,0); w->recording=0;
  FH_SYNC();
}
#endif

#define FH_H (32)
#define FH_E (8)
#define FH_F (46)
#define FH_FO (20)
#define FH_FS (36)
#define FH_TE (13)
#define FH_EF_RANGE (KF_C(2.0))
#define FH_EF_CAP (60000)
#define FH_PROXY_N (12)
#define FH_KNAV (12)
#define FH_SAFE (FH_H + FH_E + 1)
#define FH_B_HOT (280000)
#define FH_B_CALM (140000)
#define FH_W_REAL (1000)
#define FH_W_TAIL (25)
#define FH_W_HYP (12)
#define FH_W_AIM (400)
#define FH_K_NOW (KF_C(0.15))
#define FH_K_PART (KF_C(0.3))
#define FH_K_MIN_GAIN (KF_C(0.1))
#define FH_P_AIM (KF_C(0.45))
#define FH_W_GUIDE (60)
#define FH_S_BASE (80)
#define FH_S_GAIN (200)
#define FH_SPEC_FREE (5)
#define FH_SPEC_PER_KILL (8)
#define FH_DECAY (KF_C(0.93))
#define FH_GSTOP_HUNT (KF_C(1.15))
#define FH_FACE_W (KF_C(0.1))
#define FH_FRAME_PER_CELL (KF_C(12.5))
#define FH_DEG (KF_C(0.017453292519943295))
#define FH_MAXB (16)
#define FH_RLEN (47)
#define FH_MAXHP (40)
#define FH_HLEN (33)
#define FH_MAXH (120)
#define FH_CLEN (47)
#define FH_OLEN (47)
#define FH_MAXE (142)
#define FH_ELEN (14)
#define FH_MLEN (33)

/* Optional read-only table of sin/cos for the quarter-degree lattice. Only
 * exact lattice points take the cache path; fractional contact turns use libm. */
FH_FN kf_real fh_trig(kf_real degrees, int sine) {
#ifdef FH_CACHED_TRIG
  kf_real q=4*degrees;
  if(q>=-1080 && q<=720 && q==(int)q) return fh_lattice[(int)q+1080][sine];
#endif
  return sine ? kf_sin(degrees*FH_DEG) : kf_cos(degrees*FH_DEG);
}

FH_FN kf_real fh_decay(int exponent) {
#ifdef FH_CACHED_TRIG
  return fh_decay_table[exponent];
#else
  return kf_pow(FH_DECAY,exponent);
#endif
}

FH_FN unsigned int fh_random(unsigned int *rng) {
  unsigned int v=*rng;
  v ^= v << 13; v ^= v >> 17; v ^= v << 5;
  return *rng=v ? v : 0x9e3779b9u;
}

FH_FN void fh_bind(fh_work *w,const fh_state *state,int seat) {
  w->state=state; w->maze=state->maze; w->MW=state->width; w->MH=state->height; w->NJ=w->maze.stride;
  w->ME=seat; w->OPP=1-seat; w->WORK=0;
#if FH_WARP
  w->recording=0;w->GOALC=0;w->GOALX=w->GOALY=w->GSTOP=0;
#endif
  const kf_real sc=w->maze.scale, disp=(KF_C(0.55)/100)*sc;
  w->SCALE=sc; w->INV=1/sc; w->HALF=w->maze.half;
  w->FWD5=4*(sc/50)/5; w->BACK5=KF_C(2.5)*(sc/50)/5; w->SEP=sc/50;
  w->BV=KF_C(4.5)/7*(sc/50); w->MUZ=sc*KF_C(4.5)/16; w->EPS=sc*KF_C(1e-9);
  w->HHW=KF_C(30.5)*disp; w->HHH=KF_C(40.5)*disp; w->BHW=KF_C(8.5)*disp; w->BTIP=-55*disp;
  const kf_real r=KF_C(55.2)*disp;
  w->HITR2=r*r; w->RR=56*disp; w->PF=KF_C(53.28125)*disp;
  w->EREACH=w->RR+2*w->SEP; w->ESTEP=5*w->FWD5+KF_C(0.2)*w->SEP; w->PRX2=KF_C(.64)*w->HHW*w->HHW;
  const kf_real px[21]={-KF_C(30.5),-KF_C(15.25),KF_C(15.25),KF_C(30.5),-KF_C(7.5),KF_C(7.5),-KF_C(30.5),-KF_C(15.25),0,KF_C(15.25),KF_C(30.5),
                       -KF_C(30.5),-KF_C(30.5),-KF_C(30.5),-KF_C(30.5),-KF_C(30.5),KF_C(30.5),KF_C(30.5),KF_C(30.5),KF_C(30.5),KF_C(30.5)};
  const kf_real py[21]={-KF_C(40.5),-KF_C(40.5),-KF_C(40.5),-KF_C(40.5),-KF_C(53.28125),-KF_C(53.28125),KF_C(40.5),KF_C(40.5),KF_C(40.5),KF_C(40.5),KF_C(40.5),
                       -27,-KF_C(13.5),0,KF_C(13.5),27,-27,-KF_C(13.5),0,KF_C(13.5),27};
  for(int i=FH_FIRST;i<21;i+=FH_STRIDE){FH_COMMON(w,PLX,i)=px[i]*disp; FH_COMMON(w,PLY,i)=py[i]*disp;}
  for(int cell=FH_FIRST;cell<w->MW*w->MH;cell+=FH_STRIDE){
    int x=cell%w->MW, y=cell/w->MW;
    const unsigned char *centre=w->maze.bands+(2*x+2)*w->NJ+2*y+2;
    FH_OPEN(w,x+y*w->MW)=(x>0 && !centre[-w->NJ]) |
      ((x+1<w->MW && !centre[w->NJ])<<1) | ((y>0 && !centre[-1])<<2) |
      ((y+1<w->MH && !centre[1])<<3);
  }
  FH_SYNC();
}
/* A probe is at most 0.30 cells from the tank centre. The next grid
 * line beyond this patch is at least 0.5 cells away (less one floored
 * pixel), so only the nearest intersection and its four arms can hit.
 * Preserve JS's addition order when rotating a pre-scaled probe. */
FH_FN int fh_patch_probes(fh_work *w,kf_patch p,kf_real x,kf_real y,kf_real c,kf_real s,int begin,int end){
  if (!*p.centre) return 0;
  for(int k=begin;k<end;++k){
    kf_real lx=FH_COMMON(w,PLX,k), ly=FH_COMMON(w,PLY,k);
    int i=kf_side((x+lx*c-ly*s)-p.gx,p.half);
    int j=kf_side((y+lx*s+ly*c)-p.gy,p.half);
    if(p.centre[i*p.stride+j]) return 1;
  }
  return 0;
}

FH_FN int fh_simPath(fh_work *w,kf_real x,kf_real y,kf_real vx,kf_real vy,int n,fh_real_lane *bx,fh_real_lane *by,int off,int pitch){
  kf_projectile p={x,y,vx,vy,0};
  int first=9999;
  bx[off][w->lane]=x; by[off][w->lane]=y;
  for(int t=1;t<=n;++t){
    int hits=kf_bullet_step(&w->maze,&p);
    if(hits && first==9999) first=t;
    bx[off+t*pitch][w->lane]=p.x; by[off+t*pitch][w->lane]=p.y;
  }
  fh_charge(w,7*n);
  return first;
}
FH_FN int fh_anySideHitCS(fh_work *w, kf_real x, kf_real y, kf_real c, kf_real s) {
  // Every probe lies in the hull-frame box lx in [-HHW, HHW], ly in [-PF, HHH]. No wall inside that
  // box's bounding rectangle: nothing can hit.
  kf_real ac = c < 0 ? -c : c, as = s < 0 ? -s : s;
  kf_real wx = w->HHW * ac + KF_C(0.01), wy = w->HHW * as + KF_C(0.01);
  kf_patch p = kf_patch_at(&w->maze, x, y);
  w->WORK += 3;
  if (!*p.centre) return 0;
  int i0 = kf_side(x - wx - (s >= 0 ? w->HHH : w->PF) * as - p.gx, p.half);
  int i1 = kf_side(x + wx + (s >= 0 ? w->PF : w->HHH) * as - p.gx, p.half);
  int j0 = kf_side(y - wy - (c >= 0 ? w->PF : w->HHH) * ac - p.gy, p.half);
  int j1 = kf_side(y + wy + (c >= 0 ? w->HHH : w->PF) * ac - p.gy, p.half);
  for (int i = i0; i <= i1; ++i) {
    for (int j = j0; j <= j1; ++j) {
      if (p.centre[i*p.stride+j]) {
        w->WORK += 21;
        return fh_patch_probes(w,p,x,y,c,s,0,21);
      }
    }
  }
  return 0;
}

FH_FN int fh_probeRangeHit(fh_work *w, kf_real x, kf_real y, kf_real c, kf_real s, int k0, int k1) {
  w->WORK += k1 - k0;
  return fh_patch_probes(w,kf_patch_at(&w->maze,x,y),x,y,c,s,k0,k1);
}

FH_FN int fh_separateCS(fh_work *w, kf_real x, kf_real y, kf_real c, kf_real s) {
  const kf_real SEP_DX[] = {1,-1,0,0,KF_C(0.7071067811865476),KF_C(0.7071067811865476),-KF_C(0.7071067811865476),-KF_C(0.7071067811865476)};
  const kf_real SEP_DY[] = {0,0,1,-1,KF_C(0.7071067811865476),-KF_C(0.7071067811865476),KF_C(0.7071067811865476),-KF_C(0.7071067811865476)};
  for (int ring = 1; ring <= 5; ring++) {
    kf_real dist = w->SEP * ring / 5;
    for (int k = 0; k < 8; k++) {
      kf_real nx = x + SEP_DX[k] * dist, ny = y + SEP_DY[k] * dist;
      if (!fh_anySideHitCS(w, nx, ny, c, s)) { w->SX = nx; w->SY = ny; return 1; }
    }
  }
  return 0;
}

FH_FN int fh_resolveContact(fh_work *w, kf_real x, kf_real y, kf_real c, kf_real s, kf_real dx, kf_real dy) {
  int xb = kf_abs(dx) > w->EPS && fh_anySideHitCS(w, x + dx, y, c, s);
  int yb = kf_abs(dy) > w->EPS && fh_anySideHitCS(w, x, y + dy, c, s);
  w->RX0 = x; w->RY0 = y;
  if (xb == yb) return 0;
  kf_real tx = xb ? 0 : dx, ty = yb ? 0 : dy;
  kf_real normal = xb ? kf_abs(dx) : kf_abs(dy);
  kf_real remaining = kf_sqrt(dx * dx + dy * dy);
  if (kf_sqrt(tx * tx + ty * ty) <= w->EPS || remaining <= w->EPS) return 0;
  kf_real keep = 1 - KF_C(0.30) * (normal / remaining);
  if (keep < KF_C(0.70)) keep = KF_C(0.70); else if (keep > KF_C(0.96)) keep = KF_C(0.96);
  tx *= keep; ty *= keep;
  w->RX0 = x + tx; w->RY0 = y + ty;
  return kf_sqrt(tx * tx + ty * ty) > w->EPS ? (xb ? 2 : 1) : 0;
}

FH_FN void fh_tankStep(fh_work *w, kf_real x, kf_real y, kf_real rot, int mv) {
  w->WORK += 4;
  int thr = (mv / 3), trn = mv - 3 * thr;
  kf_real moveSize = thr == 2 ? w->FWD5 : thr == 0 ? -w->BACK5 : 0;
  kf_real turnSize = (trn - 1) * 2;
  if (mv != 4) {
    kf_real c0 = fh_trig(rot, 0), s0 = fh_trig(rot, 1);
    if (fh_anySideHitCS(w, x, y, c0, s0) && fh_separateCS(w, x, y, c0, s0)) { x = w->SX; y = w->SY; }
  }
  kf_real ox = x, oy = y, orot = rot;
  // Optimistic pass: five substeps ignoring walls.
  if (turnSize == 0) {
    if (moveSize != 0) {
      kf_real angle = rot - 90, dx = fh_trig(angle, 0) * moveSize, dy = fh_trig(angle, 1) * moveSize;
      for (int k = 0; k < 5; k++) { x += dx; y += dy; }
    }
  } else {
    for (int k = 0; k < 5; k++) {
      rot = kf_norm(rot + turnSize);
      if (moveSize != 0) {
        kf_real angle = rot - 90;
        x += fh_trig(angle, 0) * moveSize; y += fh_trig(angle, 1) * moveSize;
      }
    }
  }
  int hit = 0;
  if (fh_anySideHitCS(w, x, y, fh_trig(rot, 0), fh_trig(rot, 1))) {
    // Careful pass from the pose before the frame.
    x = ox; y = oy; rot = orot;
    int tangent = 0;
    kf_real c = fh_trig(rot, 0), s = fh_trig(rot, 1);
    for (int k = 0; k < 5; k++) {
      kf_real sx0 = x, sy0 = y, sr0 = rot;
      if (turnSize != 0) { rot = kf_norm(rot + turnSize); c = fh_trig(rot, 0); s = fh_trig(rot, 1); }
      if (fh_anySideHitCS(w, x, y, c, s)) {
        if (fh_separateCS(w, x, y, c, s)) { x = w->SX; y = w->SY; }
        else {
          x = sx0; y = sy0; hit = 1;
          if (rot != sr0) { rot = sr0; c = fh_trig(rot, 0); s = fh_trig(rot, 1); }
        }
      }
      if (moveSize != 0) {
        kf_real angle = rot - 90, dx = fh_trig(angle, 0) * moveSize, dy = fh_trig(angle, 1) * moveSize;
        int lead = moveSize > 0 ? fh_probeRangeHit(w, x + dx, y + dy, c, s, 0, 6)
          : fh_probeRangeHit(w, x + dx, y + dy, c, s, 6, 11);
        if (lead) {
          int axis = fh_resolveContact(w, x, y, c, s, dx, dy);
          x = w->RX0; y = w->RY0;
          if (axis != 0) tangent = axis; else hit = 1;
        } else { x += dx; y += dy; }
      }
    }
    if (tangent != 0) {
      // Contact torque: up to two degrees toward the wall's direction, once a frame.
      kf_real heading = tangent == 1 ? 90 : 0;
      kf_real d1 = kf_norm(heading - rot), d2 = kf_norm(kf_norm(heading + 180) - rot);
      kf_real delta = kf_abs(d1) <= kf_abs(d2) ? d1 : d2;
      kf_real twist = delta > 2 ? 2 : delta < -2 ? -2 : delta;
      if (kf_abs(twist) >= KF_C(1e-9)) {
        kf_real nr = kf_norm(rot + twist);
        if (!fh_anySideHitCS(w, x, y, fh_trig(nr, 0), fh_trig(nr, 1))) rot = nr;
      }
    }
  }
  if (!hit && turnSize != 0) {
    kf_real off = kf_mod(360 + rot, 10);
    if (off != 0) rot = off < 5 ? kf_norm(rot - off) : kf_norm(rot + (10 - off));
  }
  w->TX = x; w->TY = y; w->TR = rot;
}

FH_FN int fh_inShape(fh_work *w, kf_real tx, kf_real ty, kf_real c, kf_real s, kf_real px, kf_real py) {
  kf_real dx = px - tx, dy = py - ty;
  if (dx * dx + dy * dy > w->HITR2) return 0;
  kf_real lx = dx * c + dy * s, ly = dy * c - dx * s;
  if (lx >= -w->HHW && lx <= w->HHW && ly >= -w->HHH && ly <= w->HHH) return 1;
  return lx >= -w->BHW && lx <= w->BHW && ly >= w->BTIP && ly <= 0;
}

FH_FN int fh_cellX(fh_work *w, kf_real x) { int c = kf_floor(x * w->INV); return c < 0 ? 0 : c >= w->MW ? w->MW - 1 : c;
}

FH_FN int fh_cellY(fh_work *w, kf_real y) { int c = kf_floor(y * w->INV); return c < 0 ? 0 : c >= w->MH ? w->MH - 1 : c;
}

FH_FN void fh_bfs(fh_work *w, int goal, fh_int_lane *D) {
  int n = w->MW * w->MH;
  for (int k = 0; k < n; k++) D[k][w->lane] = 9999;
  D[goal][w->lane] = 0;
  int head = 0, tail = 0;
  FH_COMMON(w,QUEUE,tail++) = goal;
  while (head < tail) {
    int c = FH_COMMON(w,QUEUE,head++), m = FH_OPEN(w,c), d = D[c][w->lane] + 1;
    if ((m & 1) && D[c - 1][w->lane] > d) { D[c - 1][w->lane] = d; FH_COMMON(w,QUEUE,tail++) = c - 1; }
    if ((m & 2) && D[c + 1][w->lane] > d) { D[c + 1][w->lane] = d; FH_COMMON(w,QUEUE,tail++) = c + 1; }
    if ((m & 4) && D[c - w->MW][w->lane] > d) { D[c - w->MW][w->lane] = d; FH_COMMON(w,QUEUE,tail++) = c - w->MW; }
    if ((m & 8) && D[c + w->MW][w->lane] > d) { D[c + w->MW][w->lane] = d; FH_COMMON(w,QUEUE,tail++) = c + w->MW; }
  }
}

FH_FN int fh_fleeCell(fh_work *w, int mc, int oc) {
  fh_bfs(w, oc, FH_NAV(w,NAVD));
  fh_bfs(w, mc, FH_NAV(w,NAVM));
  int n = w->MW * w->MH;
  int best = mc; kf_real bs = -KF_C(1e9);
  for (int c = 0; c < n; c++) {
    int dm = FH_COMMON(w,NAVM,c), dq = FH_COMMON(w,NAVD,c);
    if (dm >= 9999 || dq >= 9999) continue;
    if (c != mc && dm >= dq) continue;
    int m = FH_OPEN(w,c);
    int exits = (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1);
    kf_real sc = 3 * dq - dm + (exits >= 2 ? KF_C(1.5) : 0);
    if (sc > bs) { bs = sc; best = c; }
  }
  return best;
}

FH_FN kf_real fh_centreDist(fh_work *w, int n, kf_real x, kf_real y) {
  if (n == w->GOALC) { kf_real dx = x - w->GOALX, dy = y - w->GOALY; return kf_sqrt(dx * dx + dy * dy) * w->INV; }
  int nx = n % w->MW, ny = (n - nx) / w->MW;
  kf_real dx = x - (nx + KF_C(0.5)) * w->SCALE, dy = y - (ny + KF_C(0.5)) * w->SCALE;
  return FH_COMMON(w,NAVD,n) + kf_sqrt(dx * dx + dy * dy) * w->INV;
}

FH_FN kf_real fh_navD(fh_work *w, kf_real x, kf_real y) {
  int c = fh_cellX(w, x) + fh_cellY(w, y) * w->MW;
  if (c == w->GOALC) return fh_centreDist(w, c, x, y);
  int m = FH_OPEN(w,c);
  kf_real best = fh_centreDist(w, c, x, y), d;
  if (m & 1) { d = fh_centreDist(w, c - 1, x, y); if (d < best) best = d; }
  if (m & 2) { d = fh_centreDist(w, c + 1, x, y); if (d < best) best = d; }
  if (m & 4) { d = fh_centreDist(w, c - w->MW, x, y); if (d < best) best = d; }
  if (m & 8) { d = fh_centreDist(w, c + w->MW, x, y); if (d < best) best = d; }
  return best;
}

FH_FN void fh_navTarget(fh_work *w, kf_real x, kf_real y) {
  int cx = fh_cellX(w, x), cy = fh_cellY(w, y), c = cx + cy * w->MW;
  w->NTX = w->GOALX; w->NTY = w->GOALY; w->NTG = 1;
  if (c == w->GOALC || FH_COMMON(w,NAVD,c) >= 9999) return;
  int m = FH_OPEN(w,c);
  int bd = 9999, ax = 0, ay = 0, bn = -1;
  if ((m & 1) && FH_COMMON(w,NAVD,c - 1) < bd) { bd = FH_COMMON(w,NAVD,c - 1); ax = -1; ay = 0; bn = c - 1; }
  if ((m & 2) && FH_COMMON(w,NAVD,c + 1) < bd) { bd = FH_COMMON(w,NAVD,c + 1); ax = 1; ay = 0; bn = c + 1; }
  if ((m & 4) && FH_COMMON(w,NAVD,c - w->MW) < bd) { bd = FH_COMMON(w,NAVD,c - w->MW); ax = 0; ay = -1; bn = c - w->MW; }
  if ((m & 8) && FH_COMMON(w,NAVD,c + w->MW) < bd) { bd = FH_COMMON(w,NAVD,c + w->MW); ax = 0; ay = 1; bn = c + w->MW; }
  if (bn < 0 || bn == w->GOALC) return;
  kf_real ccx = (cx + KF_C(0.5)) * w->SCALE, ccy = (cy + KF_C(0.5)) * w->SCALE;
  kf_real t = (x - ccx) * ax + (y - ccy) * ay + KF_C(0.55) * w->SCALE;
  if (t > w->SCALE) t = w->SCALE;
  w->NTX = ccx + ax * t; w->NTY = ccy + ay * t; w->NTG = 0;
}

FH_FN int fh_navAction(fh_work *w, kf_real x, kf_real y, kf_real rot) {
  fh_navTarget(w, x, y);
  kf_real dx = w->NTX - x, dy = w->NTY - y, d = kf_sqrt(dx * dx + dy * dy);
  if (d < KF_C(0.05) * w->SCALE) return 4;
  kf_real err = kf_norm(kf_atan2(dy, dx) / FH_DEG + 90 - rot), a = kf_abs(err);
  int trn = err > 5 ? 2 : err < -5 ? 0 : 1;
  int thr = a <= 40 ? 2 : 1;
  if (w->NTG && d < w->GSTOP * w->SCALE) thr = 1;
  return thr * 3 + trn;
}

FH_FN kf_real fh_potAt(fh_work *w, kf_real x, kf_real y, kf_real rot) {
  kf_real d = fh_navD(w, x, y);
  kf_real p = -FH_FRAME_PER_CELL * (d > w->GSTOP ? d : w->GSTOP);
  if (d < 3) {
    fh_navTarget(w, x, y);
    kf_real dx = w->NTX - x, dy = w->NTY - y;
    if (dx * dx + dy * dy > KF_C(1e-6)) p -= FH_FACE_W * kf_abs(kf_norm(kf_atan2(dy, dx) / FH_DEG + 90 - rot));
  }
  return p;
}

FH_FN void fh_buildReal(fh_work *w, fh_memory *S, kf_real mex, kf_real mey) {
  const fh_bullet *bl = w->state->bullets;
  w->nReal = w->state->count < FH_MAXB ? w->state->count : FH_MAXB;
  w->nRel = 0;
#if FH_WARP
  int relevant=0;
#endif
  for (int r = FH_FIRST; r < w->nReal; r+=FH_STRIDE) {
    const fh_bullet b = bl[r]; const int off = r * FH_RLEN;
    int life = b.life > 0 ? b.life : 0;
    int n = life < FH_F ? life : FH_F;
    FH_META(w,rLife,r) = life; FH_META(w,rOwner,r) = b.owner;
    if (b.known) {
      int fb = fh_simPath(w, b.x, b.y, b.vx, b.vy, n, w->tables->RX, w->tables->RY, FH_BASE(r,FH_RLEN), FH_PITCH(16));
      FH_META(w,rFb,r) = b.bounced ? 0 : fb;
    } else {
      for (int m = 0; m <= n; m++) { FH_SAMPLE(w,RX,off + m,FH_RLEN,FH_MAXB) = b.x; FH_SAMPLE(w,RY,off + m,FH_RLEN,FH_MAXB) = b.y; }
      FH_META(w,rFb,r) = 0;
    }
    int lim = n < FH_H + FH_E ? n : FH_H + FH_E;
    for (int m = 1; m <= lim; m++) {
      kf_real dx = FH_SAMPLE(w,RX,off + m,FH_RLEN,FH_MAXB) - mex, dy = FH_SAMPLE(w,RY,off + m,FH_RLEN,FH_MAXB) - mey, reach = w->RR + 5 * w->FWD5 * m;
      if (dx * dx + dy * dy <= reach * reach) {
#if FH_WARP
        relevant=1;
#else
        FH_META(w,relIdx,w->nRel++)=r;
#endif
        break;
      }
    }
  }
#if FH_WARP
  unsigned mask=__ballot_sync(0xffffffffu,relevant);
  if(relevant) FH_META(w,relIdx,__popc(mask&((1u<<FH_FIRST)-1)))=FH_FIRST;
  w->nRel=__popc(mask);
  int sum=(int)w->WORK;
  for(int d=16;d;d>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,d);
  w->WORK=(float)sum;
  FH_SYNC();
#endif
}

FH_FN void fh_rollOpp(fh_work *w, kf_real ox, kf_real oy, kf_real orot, int n) {
#if FH_WARP
  kf_real initial=w->WORK; w->WORK=0;
#endif
  for (int j = FH_FIRST; j < 9; j+=FH_STRIDE) {
    int base = j * FH_OLEN;
    kf_real x = ox, y = oy, rot = orot; int still = 0;
    kf_real c = fh_trig(rot, 0), s = fh_trig(rot, 1);
    FH_SAMPLE(w,OPX,base,FH_OLEN,9) = x; FH_SAMPLE(w,OPY,base,FH_OLEN,9) = y; FH_SAMPLE(w,OPR,base,FH_OLEN,9) = rot; FH_SAMPLE(w,OPC,base,FH_OLEN,9) = c; FH_SAMPLE(w,OPS,base,FH_OLEN,9) = s;
    for (int u = 1; u <= n; u++) {
      if (!still) {
        fh_tankStep(w, x, y, rot, j);
        if (w->TX == x && w->TY == y && w->TR == rot) still = 1;
        else { x = w->TX; y = w->TY; rot = w->TR; c = fh_trig(rot, 0); s = fh_trig(rot, 1); }
      }
      int o = base + u;
      FH_SAMPLE(w,OPX,o,FH_OLEN,9) = x; FH_SAMPLE(w,OPY,o,FH_OLEN,9) = y; FH_SAMPLE(w,OPR,o,FH_OLEN,9) = rot; FH_SAMPLE(w,OPC,o,FH_OLEN,9) = c; FH_SAMPLE(w,OPS,o,FH_OLEN,9) = s;
    }
  }
#if FH_WARP
  int sum=(int)w->WORK;
  for(int d=16;d;d>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,d);
  w->WORK=initial+sum; /* all charges up to here are integral */
  FH_SYNC();
#endif
}

FH_FN kf_real fh_killBaseline(fh_work *w) {
  kf_real k = 0;
  for (int j = FH_FIRST; j < 9; j+=FH_STRIDE) {
    int pb = j * FH_OLEN;
    int t = 9999;
    for (int u = 1; u <= FH_F && t == 9999; u++) {
      kf_real x = FH_SAMPLE(w,OPX,pb + u,FH_OLEN,9), y = FH_SAMPLE(w,OPY,pb + u,FH_OLEN,9), c = FH_SAMPLE(w,OPC,pb + u,FH_OLEN,9), s = FH_SAMPLE(w,OPS,pb + u,FH_OLEN,9);
      for (int r = 0; r < w->nReal; r++) {
        if (u > FH_META(w,rLife,r)) continue;
        if (FH_META(w,rOwner,r) == w->OPP && u < FH_META(w,rFb,r)) continue;
        if (fh_inShape(w, x, y, c, s, FH_SAMPLE(w,RX,r * FH_RLEN + u,FH_RLEN,FH_MAXB), FH_SAMPLE(w,RY,r * FH_RLEN + u,FH_RLEN,FH_MAXB))) { t = u; break; }
      }
    }
    FH_AT(w,tKill0,j) = t;
    if (t <= FH_F) k += FH_AT(w,wPol,j);
  }
#if FH_WARP
  // Weights are exact integer multiples of one half.
  for(int d=16;d;d>>=1) k+=__shfl_xor_sync(0xffffffffu,k,d);
  FH_SYNC();
#endif
  w->WORK += 9 * FH_F * w->nReal * KF_C(0.3);
  return k;
}

FH_FN kf_real fh_evalShot(fh_work *w, const fh_real_lane *bx, const fh_real_lane *by, int off, int c, int len,int pitch) {
  kf_real g = 0;
  for (int j = 0; j < 9; j++) {
    if (FH_AT(w,tKill0,j) <= FH_F) continue;
    int pb = j * FH_OLEN;
    for (int m = 1; m <= len; m++) {
      int u = c + m;
      if (u > FH_F) break;
      if (fh_inShape(w, FH_SAMPLE(w,OPX,pb + u,FH_OLEN,9), FH_SAMPLE(w,OPY,pb + u,FH_OLEN,9), FH_SAMPLE(w,OPC,pb + u,FH_OLEN,9), FH_SAMPLE(w,OPS,pb + u,FH_OLEN,9), bx[off + m*pitch][w->lane], by[off + m*pitch][w->lane])) {
        g += FH_AT(w,wPol,j);
        break;
      }
    }
  }
  fh_charge(w,9 * len * KF_C(0.3));
  return g / w->wTot;
}

FH_FN void fh_escCopy(fh_work *w, int p, int j, int n) {
  int base = p * FH_ELEN, pb = j * FH_OLEN;
  for (int u = 1; u <= n; u++) {
    FH_SAMPLE(w,EX,base + u,FH_ELEN,FH_MAXE) = FH_SAMPLE(w,OPX,pb + u,FH_OLEN,9); FH_SAMPLE(w,EY,base + u,FH_ELEN,FH_MAXE) = FH_SAMPLE(w,OPY,pb + u,FH_OLEN,9);
    FH_SAMPLE(w,EC,base + u,FH_ELEN,FH_MAXE) = FH_SAMPLE(w,OPC,pb + u,FH_OLEN,9); FH_SAMPLE(w,ES,base + u,FH_ELEN,FH_MAXE) = FH_SAMPLE(w,OPS,pb + u,FH_OLEN,9);
  }
}

FH_FN void fh_escRun(fh_work *w, int p, int j, int n1, int mv) {
  fh_escCopy(w, p, j, n1);
  int base = p * FH_ELEN, o0 = j * FH_OLEN + n1;
  kf_real x = FH_SAMPLE(w,OPX,o0,FH_OLEN,9), y = FH_SAMPLE(w,OPY,o0,FH_OLEN,9), rot = FH_SAMPLE(w,OPR,o0,FH_OLEN,9), c = FH_SAMPLE(w,OPC,o0,FH_OLEN,9), s = FH_SAMPLE(w,OPS,o0,FH_OLEN,9); int still = 0;
  for (int u = n1 + 1; u <= FH_TE; u++) {
    if (!still) {
      fh_tankStep(w, x, y, rot, mv);
      if (w->TX == x && w->TY == y && w->TR == rot) still = 1;
      else { x = w->TX; y = w->TY; rot = w->TR; c = fh_trig(rot, 0); s = fh_trig(rot, 1); }
    }
    int o = base + u;
    FH_SAMPLE(w,EX,o,FH_ELEN,FH_MAXE) = x; FH_SAMPLE(w,EY,o,FH_ELEN,FH_MAXE) = y; FH_SAMPLE(w,EC,o,FH_ELEN,FH_MAXE) = c; FH_SAMPLE(w,ES,o,FH_ELEN,FH_MAXE) = s;
  }
}

FH_FN void fh_buildEscapes(fh_work *w, int jc) {
  const int EN1[] = {3, 6};
  const int EB[] = {7, 1, 6, 8, 0, 2, 4};
  w->nE = 0;
  kf_real cap = w->WORK + FH_EF_CAP;
#if FH_WARP
  int lane=FH_FIRST;
  if(lane<9) fh_escCopy(w,lane,lane,FH_TE);
  int row=9;
  for(int group=-1;group<18;++group){
    if(group>=0 && w->WORK>cap) break;
    int a=group<0?jc:group%9, first=group<0?1:EN1[group/9];
    int take=lane<7 && EB[lane]!=a;
    unsigned mask=__ballot_sync(0xffffffffu,take);
    float start=w->WORK; w->WORK=0;
    if(take) fh_escRun(w,row+__popc(mask&((1u<<lane)-1)),a,first,EB[lane]);
    int probes=(int)w->WORK;
    for(int d=16;d;d>>=1) probes+=__shfl_xor_sync(0xffffffffu,probes,d);
    w->WORK=fh_add_probes(start,probes);
    row+=__popc(mask);
  }
  w->nE=row;
  FH_SYNC();
#else
  for (int j = 0; j < 9; j++) fh_escCopy(w, w->nE++, j, FH_TE);
  for (int q = 0; q < 7; q++) {
    if (EB[q] == jc) continue;
    fh_escRun(w, w->nE++, jc, 1, EB[q]);
  }
  for (int q1 = 0; q1 < 2; q1++) {
    int n1 = EN1[q1];
    for (int A = 0; A < 9; A++) {
      if (w->WORK > cap) return;
      for (int q = 0; q < 7; q++) {
        if (EB[q] == A) continue;
        fh_escRun(w, w->nE++, A, n1, EB[q]);
      }
    }
  }
#endif
}

FH_FN void fh_escBaseline(fh_work *w) {
  int nr = 0;
  for (int r = 0; r < w->nReal; r++) {
    int off = r * FH_RLEN, lim = FH_META(w,rLife,r) < FH_TE ? FH_META(w,rLife,r) : FH_TE;
    for (int m = 1; m <= lim; m++) {
      kf_real dx = FH_SAMPLE(w,RX,off + m,FH_RLEN,FH_MAXB) - w->EOX, dy = FH_SAMPLE(w,RY,off + m,FH_RLEN,FH_MAXB) - w->EOY, reach = w->EREACH + w->ESTEP * m;
      if (dx * dx + dy * dy <= reach * reach) { if(!FH_FIRST) FH_META(w,eRel,nr) = r; ++nr; break; }
    }
  }
  FH_SYNC();
  w->eDead0 = 0; w->eLand0 = 0;
  for (int p = FH_FIRST; p < w->nE; p+=FH_STRIDE) {
    int base = p * FH_ELEN;
    int t = 9999;
    for (int u = 1; u <= FH_TE && t == 9999; u++) {
      int o = base + u; kf_real x = FH_SAMPLE(w,EX,o,FH_ELEN,FH_MAXE), y = FH_SAMPLE(w,EY,o,FH_ELEN,FH_MAXE), c = FH_SAMPLE(w,EC,o,FH_ELEN,FH_MAXE), s = FH_SAMPLE(w,ES,o,FH_ELEN,FH_MAXE);
      for (int i = 0; i < nr; i++) {
        int r = FH_META(w,eRel,i);
        if (u > FH_META(w,rLife,r)) continue;
        if (FH_META(w,rOwner,r) == w->OPP && u < FH_META(w,rFb,r)) continue;
        if (fh_inShape(w, x, y, c, s, FH_SAMPLE(w,RX,r * FH_RLEN + u,FH_RLEN,FH_MAXB), FH_SAMPLE(w,RY,r * FH_RLEN + u,FH_RLEN,FH_MAXB))) { t = u; break; }
      }
    }
    FH_AT(w,eKill,p) = t;
    if (t != 9999) { w->eDead0++; if (t > w->eLand0) w->eLand0 = t; }
  }
#if FH_WARP
  for(int d=16;d;d>>=1){
    w->eDead0+=__shfl_xor_sync(0xffffffffu,w->eDead0,d);
    int other=__shfl_xor_sync(0xffffffffu,w->eLand0,d);
    if(other>w->eLand0) w->eLand0=other;
  }
  FH_SYNC();
#endif
  w->WORK += w->nReal * FH_TE * KF_C(0.2) + w->nE * FH_TE * nr * KF_C(0.25);
}

FH_FN void fh_evalKill(fh_work *w, const fh_real_lane *bx, const fh_real_lane *by, int off, int c,int pitch) {
  w->KQ = 0; w->KGAIN = 0; w->KLAND = 0;
  if (w->nE == 0) return;
  int mMax = FH_TE - c;
  int m0 = 0, m1 = 0;
  for (int m = 1; m <= mMax; m++) {
    kf_real dx = bx[off + m*pitch][w->lane] - w->EOX, dy = by[off + m*pitch][w->lane] - w->EOY, reach = w->EREACH + w->ESTEP * (c + m);
    if (dx * dx + dy * dy <= reach * reach) { if (m0 == 0) m0 = m; m1 = m; }
  }
  int fresh = 0, land = w->eLand0;
  if (m0 != 0) {
    for (int p = 0; p < w->nE; p++) {
      if (FH_AT(w,eKill,p) != 9999) continue;
      int base = p * FH_ELEN + c;
      for (int m = m0; m <= m1; m++) {
        int o = base + m;
        if (fh_inShape(w, FH_SAMPLE(w,EX,o,FH_ELEN,FH_MAXE), FH_SAMPLE(w,EY,o,FH_ELEN,FH_MAXE), FH_SAMPLE(w,EC,o,FH_ELEN,FH_MAXE), FH_SAMPLE(w,ES,o,FH_ELEN,FH_MAXE), bx[off + m*pitch][w->lane], by[off + m*pitch][w->lane])) {
          fresh++;
          if (c + m > land) land = c + m;
          break;
        }
      }
    }
    fh_charge(w,w->nE * (m1 - m0 + 1) * KF_C(0.25));
  }
  fh_charge(w,mMax * KF_C(0.2) + 2);
  w->KGAIN = (kf_real)fresh / w->nE; w->KQ = (kf_real)(w->eDead0 + fresh) / w->nE; w->KLAND = land;
}

FH_FN kf_real fh_killValue(fh_work *w, int c) {
  w->LSLAND = 9999;
  if (FH_TE - c < 1) return 0;
  fh_evalKill(w, FH_PATH(w,SPX), FH_PATH(w,SPY), 0, c,FH_PITCH(32));
  if (w->KGAIN < FH_K_MIN_GAIN) return 0;
  if (w->KQ >= w->KTHR_NOW) { w->LSLAND = w->KLAND; return FH_W_AIM * w->KQ * fh_decay(c-1); }
  return FH_W_AIM * FH_K_PART * w->KQ * fh_decay(c-1);
}

FH_FN int fh_proxyAim(fh_work *w, int fb, int n) {
  int lim = n < FH_PROXY_N ? n : FH_PROXY_N;
  if (fb - 1 < lim) lim = fb - 1;
  for (int m = 0; m <= lim; m++) {
    kf_real dx = FH_PATH_POS(w,SPX,m) - w->EOX, dy = FH_PATH_POS(w,SPY,m) - w->EOY;
    if (dx * dx + dy * dy <= w->PRX2) return 1;
  }
  return 0;
}

FH_FN kf_real fh_lookShot(fh_work *w, kf_real x, kf_real y, kf_real rot, int c, int kEval) {
  w->LSLAND = 9999;
  kf_real angle = rot - 90, cs = fh_trig(angle, 0), sn = fh_trig(angle, 1);
  if (w->nE > 0) {
    int n = kEval ? FH_TE - c : 0;
    if (n < FH_PROXY_N) n = FH_PROXY_N;
    int fb = fh_simPath(w, x + cs * w->MUZ, y + sn * w->MUZ, cs * w->BV, sn * w->BV, n, FH_PATH(w,SPX), FH_PATH(w,SPY), 0,FH_PITCH(32));
    kf_real v = kEval ? fh_killValue(w, c) : 0;
    if (fh_proxyAim(w, fb, n)) {
      kf_real pv = FH_W_AIM * FH_P_AIM * w->PBOLD * fh_decay(c-1);
      if (pv > v) { v = pv; w->LSLAND = 9999; }
    }
    return v;
  }
  if (!w->SPEC) return 0;
  int n = FH_FS < FH_F - c ? FH_FS : FH_F - c;
  if (n < 1) return 0;
  fh_simPath(w, x + cs * w->MUZ, y + sn * w->MUZ, cs * w->BV, sn * w->BV, n, FH_PATH(w,SPX), FH_PATH(w,SPY), 0,FH_PITCH(32));
  return FH_W_GUIDE * fh_evalShot(w, FH_PATH(w,SPX), FH_PATH(w,SPY), 0, c, n,FH_PITCH(32)) * fh_decay(c-1);
}

FH_FN int fh_leavesMe(fh_work *w, int off, int fb, int n, kf_real mex, kf_real mey) {
  if (fb >= 9999) return 1;
  int lim = fb + 40 < n ? fb + 40 : n; kf_real r2 = KF_C(0.5625) * w->SCALE * w->SCALE;
  for (int m = fb + 6; m <= lim; m++) {
    kf_real dx = FH_SAMPLE(w,CX,off + m,FH_CLEN,9) - mex, dy = FH_SAMPLE(w,CY,off + m,FH_CLEN,9) - mey;
    if (dx * dx + dy * dy < r2) return 0;
  }
  return 1;
}

FH_FN int fh_oppCanFire(fh_work *w, fh_memory *S, int c) {
  const fh_bullet *bl = w->state->bullets;
  int n = 0;
  for (int k = 0; k < w->state->count; k++) if (bl[k].owner == w->OPP && bl[k].life >= c) n++;
  return n < 5;
}

FH_FN void fh_addHypPath(fh_work *w, int np, kf_real x, kf_real y, kf_real rot, int n) {
  kf_real angle = rot - 90, cs = fh_trig(angle, 0), sn = fh_trig(angle, 1);
  fh_simPath(w, x + cs * w->MUZ, y + sn * w->MUZ, cs * w->BV, sn * w->BV, n, w->tables->HX, w->tables->HY, FH_BASE(np,FH_HLEN), FH_PITCH(40));
}

FH_FN int fh_hypRelevant(fh_work *w, int np, int n, int c, kf_real mex, kf_real mey) {
  int off = np * FH_HLEN;
  for (int m = 1; m <= n; m++) {
    kf_real dx = FH_SAMPLE(w,HX,off + m,FH_HLEN,FH_MAXHP) - mex, dy = FH_SAMPLE(w,HY,off + m,FH_HLEN,FH_MAXHP) - mey, reach = w->RR + 5 * w->FWD5 * (c + m);
    if (dx * dx + dy * dy <= reach * reach) return 1;
  }
  return 0;
}

FH_FN void fh_buildHyps(fh_work *w, fh_memory *S, int jc, kf_real mex, kf_real mey) {
  const int HDELAY[] = {0, 3, 7};
  w->nH = 0;
  int np = 0;
  int thr = (jc / 3);
  int cMin = S->oppFiredLast ? 2 : 1;
#if FH_WARP
  // Reserve a physical path per possible launch pose; compact only the
  // logical shot list, in k/delay order. Discarded paths are never read.
  for(int id=FH_FIRST;id<39;id+=32){
    int k=id<18?id-18:id<21?0:id-20;
    int delay=k?0:id-18,ak=k<0?-k:k;
    int c0=k?(ak>cMin?ak:cMin):cMin+HDELAY[delay];
    int flags=0,n=FH_H-c0;
    w->hot->costs[id]=0;
    if(k || fh_oppCanFire(w,S,c0)){
      int mv=thr*3+(k<0?0:k>0?2:1);
      int o=mv*FH_OLEN+(k?ak:c0);
      float saved=w->WORK; w->WORK=0;
      fh_addHypPath(w,id,FH_SAMPLE(w,OPX,o,FH_OLEN,9),FH_SAMPLE(w,OPY,o,FH_OLEN,9),FH_SAMPLE(w,OPR,o,FH_OLEN,9),n);
      w->hot->costs[id]=(int)w->WORK; w->WORK=saved;
      if(fh_hypRelevant(w,id,n,k?c0+7:c0,mex,mey)){
        if(!k) flags=1;
        else for(int d=0;d<3;++d)
          if(c0+HDELAY[d]<FH_H-1 && fh_oppCanFire(w,S,c0+HDELAY[d])) flags|=1<<d;
      }
    }
    w->hot->meta[id]=flags;
  }
  FH_SYNC();
  if(!FH_FIRST){
    for(int id=0;id<39;++id){
      int k=id<18?id-18:id<21?0:id-20,ak=k<0?-k:k;
      int c0=k?(ak>cMin?ak:cMin):cMin+HDELAY[id-18];
      w->WORK+=w->hot->costs[id];
      for(int d=0;d<3;++d) if(w->hot->meta[id]&(1<<d)){
        FH_META(w,hOff,w->nH)=id*FH_HLEN; FH_META(w,hC,w->nH)=c0+HDELAY[d]; ++w->nH;
      }
    }
  }
  w->nH=__shfl_sync(0xffffffffu,w->nH,0);
  w->WORK=__shfl_sync(0xffffffffu,w->WORK,0);
  FH_SYNC();
#else
  for (int k = -18; k <= 18; k++) {
    if (k == 0) {
      int base = (thr * 3 + 1) * FH_OLEN;
      for (int d = 0; d < 3; d++) {
        int c = cMin + HDELAY[d], n = FH_H - c;
        if (!fh_oppCanFire(w, S, c)) continue;
        fh_addHypPath(w, np, FH_SAMPLE(w,OPX,base + c,FH_OLEN,9), FH_SAMPLE(w,OPY,base + c,FH_OLEN,9), FH_SAMPLE(w,OPR,base + c,FH_OLEN,9), n);
        if (fh_hypRelevant(w, np, n, c, mex, mey)) { FH_META(w,hOff,w->nH) = np * FH_HLEN; FH_META(w,hC,w->nH) = c; w->nH++; np++; }
      }
      continue;
    }
    int ak = k < 0 ? -k : k;
    int c0 = ak > cMin ? ak : cMin;
    if (c0 >= FH_H - 2) continue;
    int o = (thr * 3 + (k < 0 ? 0 : 2)) * FH_OLEN + ak, n = FH_H - c0;
    fh_addHypPath(w, np, FH_SAMPLE(w,OPX,o,FH_OLEN,9), FH_SAMPLE(w,OPY,o,FH_OLEN,9), FH_SAMPLE(w,OPR,o,FH_OLEN,9), n);
    if (!fh_hypRelevant(w, np, n, c0 + HDELAY[2], mex, mey)) continue;
    int added = 0;
    for (int d = 0; d < 3; d++) {
      int c = c0 + HDELAY[d];
      if (c >= FH_H - 1 || !fh_oppCanFire(w, S, c)) continue;
      FH_META(w,hOff,w->nH) = np * FH_HLEN; FH_META(w,hC,w->nH) = c; w->nH++; added = 1;
    }
    if (added) np++;
  }
#endif
}

FH_FN int fh_realHitAt(fh_work *w, int u, kf_real x, kf_real y, kf_real c, kf_real s) {
  for (int i = 0; i < w->nRel; i++) {
    int r = FH_META(w,relIdx,i);
    if (u > FH_META(w,rLife,r)) continue;
    if (FH_META(w,rOwner,r) == w->ME && u < FH_META(w,rFb,r)) continue;
    int o = r * FH_RLEN + u;
    if (fh_inShape(w, x, y, c, s, FH_SAMPLE(w,RX,o,FH_RLEN,FH_MAXB), FH_SAMPLE(w,RY,o,FH_RLEN,FH_MAXB))) return 1;
  }
  return 0;
}

/* Axis bitsets for hypothetical shots alive at each plan frame. RR is
 * strictly larger than Fable's hit radius. Both axes must admit the hull
 * centre's cell before the original point-in-shape test can succeed.
 * This only filters candidates; runConst/runBranch still charge all nH. */
FH_FN void fh_indexHyps(fh_work *w) {
  if (w->nH < 12) return;
  int groups=(w->nH+31)/32;
  for (int t=1+FH_FIRST;t<=FH_H;t+=FH_STRIDE) {
    for (int axis=0;axis<22;++axis)
      for (int g=0;g<groups;++g) FH_AT(w,bins,(t*22+axis)*4+g)=0;
    for (int i=0;i<w->nH;++i) {
      int m=t-FH_META(w,hC,i);
      if (m<1) continue;
      int p=FH_META(w,hOff,i)+m;
      kf_real x=FH_SAMPLE(w,HX,p,FH_HLEN,FH_MAXHP), y=FH_SAMPLE(w,HY,p,FH_HLEN,FH_MAXHP);
      int left=fh_cellX(w,x-w->RR), right=fh_cellX(w,x+w->RR);
      int top=fh_cellY(w,y-w->RR), bottom=fh_cellY(w,y+w->RR);
      int base=t*22*4+(i>>5);
      unsigned int bit=1u<<(i&31);
      for (int k=left;k<=right;++k) FH_AT(w,bins,base+4*k)|=bit;
      for (int k=top;k<=bottom;++k) FH_AT(w,bins,base+4*(12+k))|=bit;
    }
  }
  FH_SYNC();
}

FH_FN int fh_low_bit(unsigned int bits) {
#if defined(__CUDA_ARCH__)
  return __ffs((int)bits)-1;
#elif defined(__GNUC__)
  return __builtin_ctz(bits);
#else
  int n=0;
  while (!(bits&1u)) {bits>>=1; ++n;}
  return n;
#endif
}

FH_FN void fh_softHits(fh_work *w, int u, kf_real x, kf_real y, kf_real c, kf_real s) {
  if (w->nH >= 12) {
    int ix=(u*22+fh_cellX(w,x))*4, iy=(u*22+12+fh_cellY(w,y))*4;
    for (int g=0;g<(w->nH+31)/32;++g) {
      unsigned int bits=FH_AT(w,bins,ix+g) & FH_AT(w,bins,iy+g);
      while(bits){
        int i=g*32+fh_low_bit(bits);
        bits &= bits-1;
        if (FH_HIT(w,i)) continue;
        int o=FH_META(w,hOff,i)+u-FH_META(w,hC,i);
        if (fh_inShape(w,x,y,c,s,FH_SAMPLE(w,HX,o,FH_HLEN,FH_MAXHP),FH_SAMPLE(w,HY,o,FH_HLEN,FH_MAXHP))) FH_HIT(w,i)=u;
      }
    }
  } else {
    for (int i=0;i<w->nH;++i) {
      if (FH_HIT(w,i)) continue;
      int m=u-FH_META(w,hC,i);
      if (m<1) continue;
      int o=FH_META(w,hOff,i)+m;
      if (fh_inShape(w,x,y,c,s,FH_SAMPLE(w,HX,o,FH_HLEN,FH_MAXHP),FH_SAMPLE(w,HY,o,FH_HLEN,FH_MAXHP))) FH_HIT(w,i)=u;
    }
  }
  if (w->ownOff >= 0 && w->ownT == 0) {
    int m = u - 1;
    if (m >= 1 && m >= w->ownFb && fh_inShape(w, x, y, c, s, FH_SAMPLE(w,CX,w->ownOff + m,FH_CLEN,9), FH_SAMPLE(w,CY,w->ownOff + m,FH_CLEN,9))) w->ownT = u;
  }
}

FH_FN void fh_fold(fh_work *w, int A, int sR, int n1, int B) {
  if (sR > FH_AT(w,bestReal,A)) FH_AT(w,bestReal,A) = sR;
  int cap = sR < FH_H + 1 ? sR : FH_H + 1;
  int hb = A * FH_MAXH;
  int mn = cap;
  for (int i = 0; i < w->nH; i++) {
    int t = FH_HIT(w,i), v = t != 0 && t < cap ? t : cap;
    if (v > FH_SAMPLE(w,bestHyp,hb + i,FH_MAXH,9)) FH_SAMPLE(w,bestHyp,hb + i,FH_MAXH,9) = v;
    if (v < mn) mn = v;
  }
  if (FH_AT(w,fireTrack,A) != 0) {
    int sF = w->ownT != 0 && w->ownT < sR ? w->ownT : sR;
    if (sF > FH_AT(w,bestRealF,A)) FH_AT(w,bestRealF,A) = sF;
    int capF = sF < FH_H + 1 ? sF : FH_H + 1;
    for (int i = 0; i < w->nH; i++) {
      int t = FH_HIT(w,i), v = t != 0 && t < capF ? t : capF;
      if (v > FH_SAMPLE(w,bestHypF,hb + i,FH_MAXH,9)) FH_SAMPLE(w,bestHypF,hb + i,FH_MAXH,9) = v;
    }
  }
  if (n1 >= 0) {
    int sc = sR * 64 + mn;
    if (sc > FH_AT(w,bestPlanScore,A)) { FH_AT(w,bestPlanScore,A) = sc; FH_AT(w,bestPlanN1,A) = n1; FH_AT(w,bestPlanB,A) = B; }
  }
}

FH_FN void fh_runConst(fh_work *w, int A, kf_real x, kf_real y, kf_real rot) {
  int base = A * FH_MLEN;
  FH_SAMPLE(w,MX,base,FH_MLEN,9) = x; FH_SAMPLE(w,MY,base,FH_MLEN,9) = y; FH_SAMPLE(w,MR,base,FH_MLEN,9) = rot;
  for (int i = 0; i < w->nH; i++) FH_HIT(w,i) = 0;
  w->ownT = 0; w->ownOff = FH_AT(w,fireTrack,A) != 0 ? A * FH_CLEN : -1; w->ownFb = FH_AT(w,cFb,A);
  kf_real c = fh_trig(rot, 0), s = fh_trig(rot, 1); int dead = 0, still = 0;
  kf_real cost = 1 + KF_C(0.3) * (w->nRel + w->nH);
  for (int u = 1; u <= FH_H; u++) {
    if (!still) {
      fh_tankStep(w, x, y, rot, A);
      if (w->TX == x && w->TY == y && w->TR == rot) still = 1;
      else { x = w->TX; y = w->TY; rot = w->TR; c = fh_trig(rot, 0); s = fh_trig(rot, 1); }
    }
    FH_SAMPLE(w,MX,base + u,FH_MLEN,9) = x; FH_SAMPLE(w,MY,base + u,FH_MLEN,9) = y; FH_SAMPLE(w,MR,base + u,FH_MLEN,9) = rot;
    fh_charge(w,cost);
    if (fh_realHitAt(w, u, x, y, c, s)) { dead = u; break; }
    fh_softHits(w, u, x, y, c, s);
  }
  if (dead == 0) {
    for (int u = FH_H + 1; u <= FH_H + FH_E; u++) if (fh_realHitAt(w, u, x, y, c, s)) { dead = u; break; }
  }
  FH_AT(w,mDead,A) = dead;
  int cb = A * FH_MAXH;
  for (int i = 0; i < w->nH; i++) FH_SAMPLE(w,constHit,cb + i,FH_MAXH,9) = FH_HIT(w,i);
  FH_AT(w,constOwn,A) = w->ownT;
  fh_fold(w, A, dead == 0 ? FH_SAFE : dead, FH_H, A);
}

FH_FN void fh_runBranch(fh_work *w, int A, int u0, int mode, int n1) {
  int o0 = A * FH_MLEN + u0, cb = A * FH_MAXH;
  kf_real x = FH_SAMPLE(w,MX,o0,FH_MLEN,9), y = FH_SAMPLE(w,MY,o0,FH_MLEN,9), rot = FH_SAMPLE(w,MR,o0,FH_MLEN,9);
  for (int i = 0; i < w->nH; i++) { int t = FH_SAMPLE(w,constHit,cb + i,FH_MAXH,9); FH_HIT(w,i) = t != 0 && t <= u0 ? t : 0; }
  w->ownT = FH_AT(w,constOwn,A) != 0 && FH_AT(w,constOwn,A) <= u0 ? FH_AT(w,constOwn,A) : 0;
  w->ownOff = FH_AT(w,fireTrack,A) != 0 ? A * FH_CLEN : -1; w->ownFb = FH_AT(w,cFb,A);
  kf_real c = fh_trig(rot, 0), s = fh_trig(rot, 1); int dead = 0, still = 0;
  kf_real cost = 1 + KF_C(0.3) * (w->nRel + w->nH);
  if (mode < 0) w->NAVPOT = fh_potAt(w, x, y, rot);
  for (int u = u0 + 1; u <= FH_H; u++) {
    if (!still) {
      fh_tankStep(w, x, y, rot, mode >= 0 ? mode : fh_navAction(w, x, y, rot));
      if (w->TX == x && w->TY == y && w->TR == rot) still = 1;
      else { x = w->TX; y = w->TY; rot = w->TR; c = fh_trig(rot, 0); s = fh_trig(rot, 1); }
    }
    fh_charge(w,cost);
    if (fh_realHitAt(w, u, x, y, c, s)) { dead = u; break; }
    fh_softHits(w, u, x, y, c, s);
    if (mode < 0 && u == FH_KNAV) w->NAVPOT = fh_potAt(w, x, y, rot);
  }
  if (dead == 0) {
    for (int u = FH_H + 1; u <= FH_H + FH_E; u++) if (fh_realHitAt(w, u, x, y, c, s)) { dead = u; break; }
  }
  if (mode < 0 && dead != 0 && dead <= FH_H) {
    if (dead <= FH_KNAV) w->NAVPOT = fh_potAt(w, x, y, rot);
    w->NAVPOT -= 8;
  }
  fh_fold(w, A, dead == 0 ? FH_SAFE : dead, n1, mode);
}

#if !FH_WARP
FH_FN void fh_aimScan(fh_work *w, kf_real x0, kf_real y0, kf_real r0) {
  for (int side = 0; side < 2; ++side) {
    int mv = side == 0 ? 3 : 5, kmax = side == 0 ? 17 : 18;
    kf_real x = x0, y = y0, rot = r0;
    for (int k = 1; k <= kmax; k++) {
      fh_tankStep(w, x, y, rot, mv);
      if (w->TX == x && w->TY == y && w->TR == rot) break;
      x = w->TX; y = w->TY; rot = w->TR;
      if (k < 2 && w->nE == 0) continue;
      kf_real g = fh_lookShot(w, x, y, rot, k, k >= 2);
      if (g > FH_AT(w,guide,mv)) { FH_AT(w,guide,mv) = g; FH_AT(w,gLand,mv) = w->LSLAND; }
    }
  }
}

#endif

FH_FN void fh_stillShots(fh_work *w) {
  const int NODE_U[]={2,4,7,11};
  int uLim=w->nE>0?FH_TE-2:99;
  if (FH_AT(w,mDead,4) == 0 || FH_AT(w,mDead,4) > 2) {
    int o = 4 * FH_MLEN + 1;
    kf_real angle = FH_SAMPLE(w,MR,o,FH_MLEN,9) - 90, cs = fh_trig(angle, 0), sn = fh_trig(angle, 1);
    int n = w->nE > 0 ? (FH_TE - 1 > FH_PROXY_N ? FH_TE - 1 : FH_PROXY_N) : FH_FS;
    int fb = fh_simPath(w, FH_SAMPLE(w,MX,o,FH_MLEN,9) + cs * w->MUZ, FH_SAMPLE(w,MY,o,FH_MLEN,9) + sn * w->MUZ, cs * w->BV, sn * w->BV, n, FH_PATH(w,SPX), FH_PATH(w,SPY), 0,FH_PITCH(32));
    if (w->nE > 0 && fh_proxyAim(w, fb, n)) {
      kf_real g = FH_W_AIM * FH_P_AIM * w->PBOLD;
      if (g > FH_AT(w,guide,4)) { FH_AT(w,guide,4) = g; FH_AT(w,gLand,4) = 9999; }
    }
    for (int p = 0; p < 4; p++) {
      int u = NODE_U[p];
      if (u > uLim) break;
      if (FH_AT(w,mDead,4) != 0 && FH_AT(w,mDead,4) <= u) break;
      kf_real g = 0;
      if (w->nE > 0) g = fh_killValue(w, u);
      else { w->LSLAND = 9999; g = FH_W_GUIDE * fh_evalShot(w, FH_PATH(w,SPX), FH_PATH(w,SPY), 0, u, FH_FS < FH_F - u ? FH_FS : FH_F - u,FH_PITCH(32)) * fh_decay(u-1); }
      if (g > FH_AT(w,guide,4)) { FH_AT(w,guide,4) = g; FH_AT(w,gLand,4) = w->LSLAND; }
    }
  }
}

#if !FH_WARP
FH_FN void fh_nodeShots(fh_work *w) {
  const int NODE_U[] = {2, 4, 7, 11};
  const int NODE_A[] = {0, 1, 2, 6, 7, 8};
  int uLim = w->nE > 0 ? FH_TE - 2 : 99;
  for (int q = 0; q < 6; ++q) {
    int A = NODE_A[q];
    for (int p = 0; p < 4; p++) {
      int u = NODE_U[p];
      if (u > uLim) break;
      if (FH_AT(w,mDead,A) != 0 && FH_AT(w,mDead,A) <= u) break;
      int o = A * FH_MLEN + u;
      kf_real g = fh_lookShot(w, FH_SAMPLE(w,MX,o,FH_MLEN,9), FH_SAMPLE(w,MY,o,FH_MLEN,9), FH_SAMPLE(w,MR,o,FH_MLEN,9), u, 1);
      if (g > FH_AT(w,guide,A)) { FH_AT(w,guide,A) = g; FH_AT(w,gLand,A) = w->LSLAND; }
    }
  }
  fh_stillShots(w);
}
#endif

#if FH_WARP
/* Enumerate only the two sequential turn prefixes here. A stopped turn still
 * incurs its tankStep charge; no subsequent turn or shot is considered. */
FH_FN void fh_scanWarp(fh_work *w,kf_real mex,kf_real mey,kf_real mer) {
  const int lane=FH_FIRST;
  if(lane<2){
    kf_real x=mex,y=mey,r=mer,saved=w->WORK;
    int stop=0,n=lane?18:17,move=lane?5:3;
    for(int k=1;k<=n;++k){
      int id=(lane?17:0)+k-1;
      w->WORK=0;
      if(!stop){
        fh_tankStep(w,x,y,r,move);
        stop=w->TX==x && w->TY==y && w->TR==r;
        x=w->TX;y=w->TY;r=w->TR;
      }
      w->hot->turn_cost[id]=(int)w->WORK;
      w->hot->turn_live[id]=!stop && (k>=2 || w->nE);
      kf_pose p={x,y,r};
      w->hot->turned[id]=p;
    }
    w->WORK=saved;
  }
  FH_SYNC();
  const int moves[6]={0,1,2,6,7,8}, ticks[4]={2,4,7,11};
  // 35 turns, 24 moving nodes, then the one serial stationary trace.
  for(int base=0;base<60;base+=32){
    int id=base+lane, a=-1,land=9999;
    kf_real value=0,start=w->WORK;
    fh_begin(w,32);
    if(id<35){
      int t=id<17?id+1:id-16;
      w->WORK=w->hot->turn_cost[id];
      if(w->hot->turn_live[id]){
        kf_pose p=w->hot->turned[id];
        value=fh_lookShot(w,p.x,p.y,p.rot,t,t>=2);
        a=id<17?3:5; land=w->LSLAND;
      }
    } else if(id<59){
      int j=id-35,m=moves[j/4],t=ticks[j%4],o=m*FH_MLEN+t, dead=FH_AT(w,mDead,m);
      if((!w->nE || t<=FH_TE-2) && (!dead || dead>t)){
        value=fh_lookShot(w,FH_SAMPLE(w,MX,o,FH_MLEN,9),FH_SAMPLE(w,MY,o,FH_MLEN,9),FH_SAMPLE(w,MR,o,FH_MLEN,9),t,1);
        a=m;land=w->LSLAND;
      }
    } else if(id==59) fh_stillShots(w);
    int count=base?28:32;
    fh_commit(w,start,count);
    // One owner per root, processing that batch's values in insertion order.
    for(int j=0;j<count;++j){
      int m=__shfl_sync(0xffffffffu,a,j), l=__shfl_sync(0xffffffffu,land,j);
      float v=__shfl_sync(0xffffffffu,value,j);
      if(lane==m && v>FH_AT(w,guide,m)){ FH_AT(w,guide,m)=v; FH_AT(w,gLand,m)=l; }
    }
    FH_SYNC();
  }
  fh_indexHyps(w);  // ray scratch temporarily occupied the bin bitsets
}
#endif

FH_FN int fh_choose(fh_work *w, fh_memory *S, int jc, int trigReleased, unsigned int *rng) {
  const int N1_HOT[] = {1, 2, 3, 4, 6, 8, 11, 15, 20};
  const int N1_CALM[] = {2, 6, 11};
  const int BORDER[] = {7, 1, 6, 8, 0, 2, 4, 3, 5};
  const kf_real KTHR[] = {9, KF_C(0.95), KF_C(0.85), KF_C(0.75), KF_C(0.65), KF_C(0.55)};
  const kf_real STHR[] = {9, 9, 9, KF_C(0.5), KF_C(0.4), KF_C(0.34)};
  const int ORDER[] = {4, 7, 1, 3, 5, 6, 8, 0, 2};
  const fh_state *st = w->state;
  const kf_pose me=st->pose[w->ME], opp=st->pose[w->OPP];
  const int frame=st->frame, oppAlive=st->alive[w->OPP];
  const kf_real mex=me.x,mey=me.y,mer=me.rot;
  fh_buildReal(w, S, mex, mey);
  int myCount = 0;
  for (int k = 0; k < st->count; k++) if (st->bullets[k].owner == w->ME) myCount++;
  int ammoLeft = 5 - myCount;
  int am = ammoLeft < 0 ? 0 : ammoLeft > 5 ? 5 : ammoLeft;

  // A long quiet spell fades the caution, to break stalls.
  int idle = frame - S->lastEvent;
  kf_real bold = idle <= 250 ? 0 : idle >= 600 ? 1 : (idle - 250) / KF_C(350.0);
  kf_real wHyp = FH_W_HYP * (1 - KF_C(0.9) * bold);
  kf_real sThr = STHR[am] * (1 - KF_C(0.35) * bold);
  w->KTHR_NOW = KTHR[am] * (1 - KF_C(0.25) * bold);
  w->PBOLD = 1 - KF_C(0.8) * bold;
  w->BUDGET = (w->nRel > 0 ? FH_B_HOT : FH_B_CALM) * KF_C(1.0);

  for (int A = FH_FIRST; A < 9; A+=FH_STRIDE) {
    FH_AT(w,fireTrack,A) = 0; FH_AT(w,gainF,A) = 0; FH_AT(w,kq,A) = 0; FH_AT(w,kGain,A) = 0; FH_AT(w,kLand,A) = 0; FH_AT(w,sSafe,A) = 0;
    FH_AT(w,guide,A) = 0; FH_AT(w,gLand,A) = 9999; FH_AT(w,pot,A) = 0; FH_AT(w,cFb,A) = 9999;
  }
  FH_SYNC();
  w->nH = 0; w->nE = 0; w->SPEC = 0;
  kf_real k0 = 0; int anyFire = 0; kf_real dist = 99;
  int offense = oppAlive && ammoLeft > 0;
  if (oppAlive) {
    kf_real dxo = opp.x - mex, dyo = opp.y - mey;
    dist = kf_sqrt(dxo * dxo + dyo * dyo) * w->INV;
    // Speculative shots: with two bullets kept back, and only while this match shows that they pay
    // (a few free ones, more per kill they make, or a lead of two rounds), or to break a stall.
    w->SPEC = am >= 3
      && (S->specShots < FH_SPEC_FREE + FH_SPEC_PER_KILL * S->specKills || S->won > S->lost + 1 || bold > KF_C(0.5));
    fh_rollOpp(w, opp.x, opp.y, opp.rot, w->SPEC ? FH_F : FH_FO);
    if (w->SPEC) {
      int jcThr = (jc / 3);
      w->wTot = 0;
      for (int j = 0; j < 9; j++) {
        kf_real weight=j == jc ? 3 : ((j / 3)) == jcThr ? KF_C(1.5) : 1;
        if(!FH_FIRST) FH_AT(w,wPol,j)=weight;
        w->wTot+=weight;
      }
      FH_SYNC();
      k0 = fh_killBaseline(w) / w->wTot;
    }
    if (offense && dist <= FH_EF_RANGE) {
      w->EOX = opp.x; w->EOY = opp.y;
      fh_buildEscapes(w, jc);
      fh_escBaseline(w);
    }
    fh_buildHyps(w, S, jc, mex, mey);
    fh_indexHyps(w);

    // Where to go: toward the opponent up to a stand-off, or away from it with an empty magazine.
    if(!FH_FIRST){
      int oc = fh_cellX(w, opp.x) + fh_cellY(w, opp.y) * w->MW;
      if (ammoLeft <= 0) {
        int fc = fh_fleeCell(w, fh_cellX(w, mex) + fh_cellY(w, mey) * w->MW, oc);
        int fx = fc % w->MW, fy = (fc - fx) / w->MW;
        w->GOALC = fc; w->GOALX = (fx + KF_C(0.5)) * w->SCALE; w->GOALY = (fy + KF_C(0.5)) * w->SCALE; w->GSTOP = KF_C(0.15);
        fh_bfs(w, fc, FH_NAV(w,NAVD));
      } else {
        w->GOALC = oc; w->GOALX = opp.x; w->GOALY = opp.y; w->GSTOP = FH_GSTOP_HUNT - KF_C(0.35) * bold;
        fh_bfs(w, oc, FH_NAV(w,NAVD));
      }
    }
#if FH_WARP
    w->GOALC=__shfl_sync(0xffffffffu,w->GOALC,0);
    w->GOALX=__shfl_sync(0xffffffffu,w->GOALX,0);w->GOALY=__shfl_sync(0xffffffffu,w->GOALY,0);
    w->GSTOP=__shfl_sync(0xffffffffu,w->GSTOP,0);
    FH_SYNC();
#endif
    if (offense && trigReleased && (w->nE > 0 || w->SPEC)) {
      // The bullet each movement would fire this frame: the tank moves first, then fires.
      int n = w->SPEC ? FH_F : FH_H;
#if FH_WARP
      float saved=w->WORK;
      fh_begin(w,9);
#endif
      for (int A = FH_FIRST; A < 9; A+=FH_STRIDE) {
        fh_tankStep(w, mex, mey, mer, A);
        kf_real angle = w->TR - 90, cs = fh_trig(angle, 0), sn = fh_trig(angle, 1);
        FH_AT(w,cFb,A) = fh_simPath(w, w->TX + cs * w->MUZ, w->TY + sn * w->MUZ, cs * w->BV, sn * w->BV, n, w->tables->CX, w->tables->CY, FH_BASE(A,FH_CLEN), FH_PITCH(9));
        int any = 0;
        if (w->nE > 0) {
          fh_evalKill(w, w->tables->CX, w->tables->CY, FH_BASE(A,FH_CLEN), 1,FH_PITCH(9));
          FH_AT(w,kq,A) = w->KQ; FH_AT(w,kGain,A) = w->KGAIN; FH_AT(w,kLand,A) = w->KLAND;
          if (w->KGAIN > 0) any = 1;
        }
        if (w->SPEC) {
          kf_real g = fh_evalShot(w, w->tables->CX, w->tables->CY, FH_BASE(A,FH_CLEN), 1, FH_F,FH_PITCH(9));
          FH_AT(w,gainF,A) = g;
          if (g > 0) { any = 1; FH_AT(w,sSafe,A) = fh_leavesMe(w, A * FH_CLEN, FH_AT(w,cFb,A), n, mex, mey) ? 1 : 0; }
        }
        if (any) { FH_AT(w,fireTrack,A) = 1; anyFire = 1; }
      }
#if FH_WARP
      fh_commit(w,saved,9);
      anyFire=__any_sync(0xffffffffu,anyFire);
#endif
    }
  }

  // Stage 1: the nine constant plans.
  for (int A = FH_FIRST; A < 9; A+=FH_STRIDE) {
    FH_AT(w,bestReal,A) = 0; FH_AT(w,bestRealF,A) = 0; FH_AT(w,bestPlanScore,A) = -1; FH_AT(w,bestPlanN1,A) = FH_H; FH_AT(w,bestPlanB,A) = A;
    int hb = A * FH_MAXH;
    for (int i = 0; i < w->nH; i++) { FH_SAMPLE(w,bestHyp,hb + i,FH_MAXH,9) = 0; FH_SAMPLE(w,bestHypF,hb + i,FH_MAXH,9) = 0; }
  }
  FH_SYNC();
#if FH_WARP
  // Only quiet/settling boards can reach the plan stage with almost no
  // work. Start those few plans serially before compressing probe charges.
  int prefix=0;
  while(prefix<9 && w->WORK<64){
    if(!FH_FIRST) fh_runConst(w,prefix,mex,mey,mer);
    w->WORK=__shfl_sync(0xffffffffu,w->WORK,0); ++prefix;
  }
  float base_work=w->WORK;
  fh_begin(w,9);
  if(FH_FIRST+prefix<9) fh_runConst(w,FH_FIRST+prefix,mex,mey,mer);
  fh_commit(w,base_work,9-prefix);
#else
  for (int A = 0; A < 9; A++) fh_runConst(w, A, mex, mey, mer);
#endif

  // Shots a few frames ahead: always in duel range, from farther away only with work to spare.
  if (offense && (w->nE > 0 || (w->SPEC && dist < 6 && w->WORK < KF_C(0.75) * w->BUDGET))) {
#if FH_WARP
    fh_scanWarp(w,mex,mey,mer);
#else
    fh_aimScan(w, mex, mey, mer); fh_nodeShots(w);
#endif
  }

  // Stuck on the maze: not moving, far from the goal, nothing to fear.
  if (!FH_FIRST && frame - S->hFrame >= 50) {
    kf_real dx = mex - (kf_real)S->hx, dy = mey - (kf_real)S->hy;
    if (oppAlive && w->nH == 0 && w->nRel == 0 && dx * dx + dy * dy < KF_C(0.01) * w->SCALE * w->SCALE
        && fh_navD(w, mex, mey) > w->GSTOP + KF_C(0.3)) {
      S->unstick = 14;
      S->unstickMv = (fh_random(rng) & 1) ? 0 : 2;
    }
    S->hx = mex; S->hy = mey; S->hFrame = frame;
  }

  // Navigation potential of each first action: that action, then the controller.
  FH_SYNC();
  if (!oppAlive) { if(!FH_FIRST) FH_AT(w,pot,4) = KF_C(0.5); }
  else if (
#if FH_WARP
      __shfl_sync(0xffffffffu,S->unstick,0)>0
#else
      S->unstick>0
#endif
  ) { if(!FH_FIRST){S->unstick -= 1; FH_AT(w,pot,S->unstickMv) = 30;} }
  else {
#if FH_WARP
    float start=w->WORK;fh_begin(w,9);
#endif
    for (int A = FH_FIRST; A < 9; A+=FH_STRIDE) {
      if (FH_AT(w,mDead,A) == 1) { FH_AT(w,pot,A) = fh_potAt(w, FH_SAMPLE(w,MX,A * FH_MLEN + 1,FH_MLEN,9), FH_SAMPLE(w,MY,A * FH_MLEN + 1,FH_MLEN,9), FH_SAMPLE(w,MR,A * FH_MLEN + 1,FH_MLEN,9)) - 8; continue; }
      fh_runBranch(w, A, 1, -1, -1);
      FH_AT(w,pot,A) = w->NAVPOT;
    }
#if FH_WARP
    fh_commit(w,start,9);
#endif
  }
  FH_SYNC();

  // Stage 2: the two-phase plans in groups (one second movement, every first action), so that all
  // first actions are searched equally, until the work budget is spent.
  if (w->nRel > 0 || w->nH > 0 || anyFire) {
    if (!FH_FIRST && S->stN > 0 && (FH_AT(w,mDead,S->stA) == 0 || FH_AT(w,mDead,S->stA) > S->stN)) fh_runBranch(w, S->stA, S->stN, S->stB, S->stN);
#if FH_WARP
    w->WORK=__shfl_sync(0xffffffffu,w->WORK,0);
    FH_SYNC();
#endif
    const int *n1s = w->nRel > 0 ? N1_HOT : N1_CALM;
    for (int q = 0; q < (w->nRel > 0 ? 9 : 3); q++) {
      int n1 = n1s[q];
      for (int qb = 0; qb < 9; qb++) {
        if (w->WORK > w->BUDGET) goto fh_search_done;
        int B = BORDER[qb];
#if FH_WARP
        float start=w->WORK;fh_begin(w,9);
#endif
        for (int A = FH_FIRST; A < 9; A+=FH_STRIDE) {
          if (A == B) continue;
          if (FH_AT(w,mDead,A) != 0 && FH_AT(w,mDead,A) <= n1) continue;
          fh_runBranch(w, A, n1, B, n1);
        }
#if FH_WARP
        fh_commit(w,start,9);
#endif
      }
    }
  }

fh_search_done: ;
  FH_SYNC();
  // Decision.
  int doomed = 1;
  for (int A = 0; A < 9; A++) if (FH_AT(w,bestReal,A) > FH_H) doomed = 0;
  kf_real best = -KF_FAR_SCORE; int bestA = 4, bestFire = 0, bestSpec = 0, bestCount = 0;
  for (int q = FH_FIRST; q < 9; q+=FH_STRIDE) {
    int A = ORDER[q], hb = A * FH_MAXH;
    // Hypothetical shots the opponent would fire after my kill shot has landed do not count.
    int lim = FH_AT(w,gLand,A);
    int rob = FH_H + 1;
    for (int i = 0; i < w->nH; i++) if (FH_META(w,hC,i) <= lim && FH_SAMPLE(w,bestHyp,hb + i,FH_MAXH,9) < rob) rob = FH_SAMPLE(w,bestHyp,hb + i,FH_MAXH,9);
    int sR = FH_AT(w,bestReal,A);
    kf_real base = FH_AT(w,pot,A) + (A == S->lastMv ? KF_C(0.4) : 0);
    kf_real v = -FH_W_REAL * (FH_H + 1 - (sR < FH_H + 1 ? sR : FH_H + 1)) - FH_W_TAIL * (FH_SAFE - (sR > FH_H + 1 ? sR : FH_H + 1))
      - wHyp * (FH_H + 1 - rob) + base + FH_AT(w,guide,A);
    if (v > best) { best = v; bestA = A; bestFire = 0; }
    if (FH_AT(w,fireTrack,A) == 0) continue;
    int kOK = FH_AT(w,kq,A) >= w->KTHR_NOW && FH_AT(w,kGain,A) >= FH_K_MIN_GAIN;
    int sOK = !kOK && w->SPEC && FH_AT(w,sSafe,A) != 0 && FH_AT(w,gainF,A) >= KF_C(0.08) && k0 + FH_AT(w,gainF,A) >= sThr;
    if (!kOK && !sOK && !doomed) continue;
    int limF = kOK ? FH_AT(w,kLand,A) : 9999;
    int robF = FH_H + 1;
    for (int i = 0; i < w->nH; i++) if (FH_META(w,hC,i) <= limF && FH_SAMPLE(w,bestHypF,hb + i,FH_MAXH,9) < robF) robF = FH_SAMPLE(w,bestHypF,hb + i,FH_MAXH,9);
    int sF = FH_AT(w,bestRealF,A);
    kf_real bonus = kOK ? FH_W_AIM * (FH_AT(w,kq,A) + FH_K_NOW) : sOK ? FH_S_BASE + FH_S_GAIN * FH_AT(w,gainF,A)
      : 40 + 100 * (FH_AT(w,kGain,A) + FH_AT(w,gainF,A));
    kf_real vF = -FH_W_REAL * (FH_H + 1 - (sF < FH_H + 1 ? sF : FH_H + 1)) - FH_W_TAIL * (FH_SAFE - (sF > FH_H + 1 ? sF : FH_H + 1))
      - wHyp * (FH_H + 1 - robF) + base + bonus;
    if (vF > best) { best = vF; bestA = A; bestFire = 1; bestSpec = !kOK; bestCount = sOK; }
  }

#if FH_WARP
  int winner=FH_FIRST;
  for(int d=16;d;d>>=1){
    float v=__shfl_xor_sync(0xffffffffu,best,d);
    int i=__shfl_xor_sync(0xffffffffu,winner,d);
    if(v>best || (v==best && i<winner)){best=v;winner=i;}
  }
  bestA=__shfl_sync(0xffffffffu,bestA,winner);
  bestFire=__shfl_sync(0xffffffffu,bestFire,winner);
  bestSpec=__shfl_sync(0xffffffffu,bestSpec,winner);
  bestCount=__shfl_sync(0xffffffffu,bestCount,winner);
  if(FH_FIRST) return 2*bestA+bestFire;
#endif
  S->lastMv = bestA;
  S->expectShot = bestFire;
  S->trig = !bestFire;
  if (bestFire == 1) {
    S->fireSpec = bestSpec;
    if (bestCount) S->specShots += 1;
  }
  // Keep the best plan of the chosen action so its continuation is searched next frame.
  if (FH_AT(w,bestPlanB,bestA) != bestA && FH_AT(w,bestPlanN1,bestA) > 1 && FH_AT(w,bestPlanN1,bestA) < FH_H) {
    S->stA = bestA; S->stN = FH_AT(w,bestPlanN1,bestA) - 1; S->stB = FH_AT(w,bestPlanB,bestA);
  } else S->stN = 0;
  return bestA * 2 + bestFire;
}

/* Snapshot layout shared by the diagnostic entry and the JS agreement harness. */
FH_FN void fh_audit_write(double *v,const fh_memory *s,unsigned int rng,int jc,int released){
  v[0]=s->lastMv;
  v[1]=s->stA;
  v[2]=s->stN;
  v[3]=s->stB;
  v[4]=s->lastEvent;
  v[5]=s->hFrame;
  v[6]=s->unstick;
  v[7]=s->unstickMv;
  v[8]=s->specShots;
  v[9]=s->specKills;
  v[10]=s->won;
  v[11]=s->lost;
  v[12]=s->oppFiredLast;
  v[13]=s->hx;
  v[14]=s->hy;
  v[15]=rng; v[16]=jc; v[17]=released;
}
FH_FN void fh_audit_read(const double *v,fh_memory *s,unsigned int *rng){
  s->lastMv=(int)v[0];
  s->stA=(int)v[1];
  s->stN=(int)v[2];
  s->stB=(int)v[3];
  s->lastEvent=(int)v[4];
  s->hFrame=(int)v[5];
  s->unstick=(int)v[6];
  s->unstickMv=(int)v[7];
  s->specShots=(int)v[8];
  s->specKills=(int)v[9];
  s->won=(int)v[10];
  s->lost=(int)v[11];
  s->oppFiredLast=(int)v[12];
  s->hx=v[13];
  s->hy=v[14];
  *rng=(unsigned int)v[15];
}

/* The speculative magazine ledger and xorshift stream live across rounds.
 * The IDs in this round's ledger refer only to the seat's speculative shots. */
FH_FN int fh_prepare(const fh_state *state,int seat,fh_memory *s){
  if(seat<0 || seat>1 || state->width<1 || state->width>12 ||
     state->height<1 || state->height>10 || state->count<0 || state->count>10 ||
     !state->alive[seat]) return 8;
  if(s->pending || !s->initialized){
    if(s->initialized){ if(s->sawOppDead) ++s->won; else ++s->lost; }
    s->initialized=1; s->pending=0;
    s->lastMv=4; s->stN=0; s->stA=s->stB=0; s->lastEvent=s->hFrame=state->frame;
    s->hx=state->pose[seat].x; s->hy=state->pose[seat].y;
    s->unstick=s->unstickMv=s->oppSeen=s->sawOppDead=s->fireSpec=s->expectShot=0;
    s->trig=1;
    for(int i=0;i<10;++i){ s->spec_id[i]=-1; s->spec_life[i]=0; }
  }
  int other=1-seat, alive=state->alive[other];
  if(s->oppSeen && !alive){
    for(int i=0;i<10;++i){
      if(s->spec_id[i]<0 || s->spec_life[i]<=1) continue;
      int found=0;
      for(int j=0;j<state->count;++j) if(state->bullets[j].id==s->spec_id[i]) found=1;
      if(!found){ ++s->specKills; break; }
    }
  }
  if(!alive) s->sawOppDead=1;
  s->oppSeen=alive;
  s->oppFiredLast=0;
  long long ids[10]; int lives[10], n=0;
  for(int j=0;j<state->count;++j){
    const fh_bullet *b=&state->bullets[j];
    int spec=0;
    if(b->life==KF_LIFE){
      s->lastEvent=state->frame;
      if(b->owner==other) s->oppFiredLast=1;
      if(b->owner==seat && s->fireSpec && s->expectShot) spec=1;
    }
    if(b->owner==seat){
      for(int i=0;i<10;++i) if(s->spec_id[i]==b->id) spec=1;
      if(spec && n<10){ ids[n]=b->id; lives[n++]=b->life; }
    }
  }
  for(int i=0;i<10;++i){ s->spec_id[i]=i<n ? ids[i] : -1; s->spec_life[i]=i<n ? lives[i] : 0; }
  return 0;
}
#if FH_WARP
FH_FN int fh_warp_act(const fh_state *state,fh_work *work,int seat,fh_memory *s,unsigned int *rng){
  int invalid=0;
  if(!FH_FIRST) invalid=fh_prepare(state,seat,s);
  if(__shfl_sync(0xffffffffu,invalid,0)) return 8;
  FH_SYNC();
  int other=1-seat;
  int jc=state->alive[other] && state->frame>0 ? state->previous_move[other] : 4;
  if(jc<0 || jc>8) return 8;
  int released=s->trig;
  fh_bind(work,state,seat);
  if(!FH_FIRST && state->audit) fh_audit_write(state->audit,s,*rng,jc,released);
  return fh_choose(work,s,jc,released,rng);
}
#else
FH_FN int kf_heur_fable_act(const fh_state *state,int seat,fh_memory *s,unsigned int *rng){
  if(fh_prepare(state,seat,s)) return 8;
  int other=1-seat, alive=state->alive[other];
  int jc=alive && state->frame>0 ? state->previous_move[other] : 4;
  if(jc<0 || jc>8) return 8;
  int released=s->trig;
  fh_bind(state->work,state,seat);
  if(state->audit) fh_audit_write(state->audit,s,*rng,jc,released);
  return fh_choose(state->work,s,jc,released,rng);
}
#endif
#endif
