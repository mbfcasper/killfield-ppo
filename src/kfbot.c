/* Browser CPU actor. One private Wasm instance per policy. */
#include <float.h>
#include "kfbot_feat.h"
static int matrix_root;
static float peer_logits[18];
__attribute__((import_module("kfbot"), import_name("now")))
extern double search_now(void);
/* A hard stop includes returning through WASM and host clock jitter. Give
 * every optional entry point the same work cutoff, including fixtures. */
static double work_cutoff(double hard_stop) { return hard_stop-2.0; }
enum PollWork { CONTROL, VETO_TICK, FRAME, DODGE_TICK, BULLET_TICKS, SOLVE_ITERATION,
                PUBLIC_ROWS, PUBLIC_SETUP, POLL_WORK_COUNT };
#ifdef KFBOT_TEST
static double poll_max[POLL_WORK_COUNT], last_poll;
static int profile_polls, previous_work;
static void begin_poll_profile(double start, enum PollWork next) {
    memset(poll_max,0,sizeof poll_max);
    profile_polls=1; last_poll=start; previous_work=next;
}
#endif
static inline double optional_now(enum PollWork next) {
    double now=search_now();
#ifdef KFBOT_TEST
    if (profile_polls) {
        poll_max[previous_work]=fmax(poll_max[previous_work],now-last_poll);
        last_poll=now;
        previous_work=next;
    }
#endif
    return now;
}
#include "kfbot_net.h"
#define API(name) __attribute__((export_name(#name)))

static double input[8+2*B];
static uint32_t rng;
static int focal,desyncs;
static double temperature = 1;
static int settle,safety,shadow,horizon=12;
static double budget=6;
static unsigned char plan[KF_END];
static int plan_length;
static long long plan_frame;
/* Mode, verified length, veto bits, plain button, proposed button, layer ms. */
static double decision[6];
static void matrix_reset(void);
static void matrix_init(void);

API(kf_alloc) void *kf_alloc(size_t n) { return malloc(n); }
API(kf_free) void kf_free(void *p) { free(p); }
API(kf_init) int kf_init(const uint8_t *blob,size_t size,int seat,uint32_t seed) {
    if ((unsigned)seat>1) return 0;
    focal=seat; rng=seed; desyncs=0; temperature=1; use_heads=0;
    settle=safety=shadow=plan_length=0; horizon=12; budget=6;
    matrix_root=0;
    matrix_init();
    return load_net(blob,size);
}
API(kf_hw) void *kf_hw(void) { return f.hw; }
API(kf_vw) void *kf_vw(void) { return f.vw; }
API(kf_input) void *kf_input(void) { return input; }
API(kf_obs) void *kf_obs(void) { return &obs; }
API(kf_obs_bytes) size_t kf_obs_bytes(void) { return sizeof obs; }
API(kf_desyncs) int kf_desyncs(void) { return desyncs; }
API(kf_configure) int kf_configure(double t, int heads, int matrix) {
    if (!isfinite(t) || t < 0 || ((heads || matrix) && !net.has_heads)) return 0;
    matrix_root=matrix;
    matrix_reset();
    temperature=t; use_heads=heads;
    return 1;
}
API(kf_evaluation) const float *kf_evaluation(void) { return use_heads ? evaluation : NULL; }
API(kf_actor_logits) const float *kf_actor_logits(void) { return logits; }

API(kf_new_round) int kf_new_round(int w,int h) {
    if (w<1 || w>W || h<1 || h>H) return 0;
    double scale=fmin(400.0/(h+.125),692.0/(w+.125));
    memset(&world,0,sizeof world);
    world.winner=-1; world.end_count=-1;
    int start=0;
    for (int i=0;i<2;i++) {
        double *t=input+4*i;
        int x=(int)floor(t[0]/scale),y=(int)floor(t[1]/scale);
        if (x<0 || x>=w || y<0 || y>=h) return 0;
        if (!i) start=x*H+y;
        /* Recover the exact spawn from its observable cell. */
        world.tanks[i]=(kf_tank){{(x+.5)*scale,(y+.5)*scale,t[2]},t[3]!=0,1,0,0,0};
    }
    plan_length=0;
    matrix_reset();
    geometry(w,h,start);
    map_cached=0; features_reset();
    return 1;
}

static int ordered(const kf_round *r,int order[B]) {
    int n=0;
    for (int i=0;i<B;i++) {
        if (!r->slots[i].active) continue;
        int j=n++;
        while (j && r->slots[order[j-1]].id>r->slots[i].id) {
            order[j]=order[j-1]; --j;
        }
        order[j]=i;
    }
    return n;
}

/* Score in public precision. Zero identifies a match. Exact public ties can
 * hide an idle press, a blocked move, or a dead seat's buttons. */
static double mismatch(const kf_round *r,int nb) {
    double error=0;
    for (int i=0;i<2;i++) {
        kf_tank t=r->tanks[i];
        double *v=input+4*i;
        error+=fabs((float)t.pose.x-v[0])+fabs((float)t.pose.y-v[1])+
               fabs(kf_norm((float)t.pose.rot-v[2]))+1000*(t.alive!=(v[3]!=0));
    }
    int index[B],n=ordered(r,index);
    error+=1000*abs(n-nb);
    for (int i=0;i<n && i<nb;i++) {
        kf_projectile p=r->slots[index[i]].p;
        error+=fabs((float)p.x-input[8+2*i])+fabs((float)p.y-input[9+2*i]);
    }
    return error;
}

/* Use the closest propagated centres for surviving slots. Shots without a
 * plausible surviving slot inherit the closest muzzle as an owner/heading
 * estimate. No public observation can recover arbitrary hidden bullet ages. */
static void reconcile(kf_round *r,int nb) {
    for (int i=0;i<2;i++) {
        double *v=input+4*i;
        if (r->tanks[i].alive && !v[3]) r->end_count=KF_END;
        kf_pose *pose=&r->tanks[i].pose;
        if ((float)pose->x!=v[0]) pose->x=v[0];
        if ((float)pose->y!=v[1]) pose->y=v[1];
        if ((float)pose->rot!=v[2]) pose->rot=v[2];
        r->tanks[i].alive=v[3]!=0;
    }
    if (r->tanks[0].alive && r->tanks[1].alive) {
        r->end_count=-1; r->frozen=0; r->winner=-1;
    } else if (r->end_count<0 && !r->frozen) r->end_count=KF_END;

    int used[B]={0},match[B];
    for (int j=0;j<nb;j++) match[j]=-1;
    /* Match the closest pair first, including overlapping centres. */
    for (;;) {
        int slot=-1,point=-1;
        double best=maze.scale*.4;
        for (int i=0;i<B;i++) if (r->slots[i].active && !used[i])
            for (int j=0;j<nb;j++) if (match[j]<0) {
                kf_projectile p=r->slots[i].p;
                double d=hypot(p.x-input[8+2*j],p.y-input[9+2*j]);
                if (d<best) { best=d; slot=i; point=j; }
            }
        if (slot<0) break;
        used[slot]=1; match[point]=slot;
    }
    for (int i=0;i<B;i++) if (!used[i]) r->slots[i].active=0;
    r->tanks[0].fired=r->tanks[1].fired=0;
    for (int j=0;j<nb;j++) {
        int i=match[j];
        double x=input[8+2*j],y=input[9+2*j];
        if (i<0) {
            for (i=0;r->slots[i].active;i++) {}
            kf_projectile a=kf_muzzle(&maze,r->tanks[0].pose),b=kf_muzzle(&maze,r->tanks[1].pose);
            int owner=hypot(x-b.x,y-b.y)<hypot(x-a.x,y-a.y);
            r->slots[i]=kf_new_shot(&maze,r->tanks[owner].pose,owner,++r->depth,0);
            match[j]=i;
        }
        if ((float)r->slots[i].p.x!=x) r->slots[i].p.x=x;
        if ((float)r->slots[i].p.y!=y) r->slots[i].p.y=y;
        if (j && r->slots[i].id<=r->slots[match[j-1]].id) {
            /* Keep the observed creation order even when an older projectile
             * was lost. Renumbering a survivor is not a birth in history. */
            long long old=r->slots[i].id;
            r->slots[i].id=++r->depth;
            if (f.ids[i]==old) f.ids[i]=r->slots[i].id;
        }
        ++r->tanks[r->slots[i].owner].fired;
    }
}

API(kf_observe) int kf_observe(int own,int nb) {
    if ((unsigned)own>=18 || (unsigned)nb>B) return -1;
    double lowest=INFINITY;
    int inferred=8;
    long long actions[2];
    actions[focal]=own;
    kf_round best;
    /* Prefer a released trigger and neutral motion in an ambiguous frame. */
    for (int i=0;i<18;i++) {
        int other=(i+8)%18;
        actions[1-focal]=other;
        kf_round candidate=world;
        kf_frame_step_live(&maze,&candidate,actions,NULL,NULL);
        if (candidate.frozen && candidate.end_count==0)
            for (int j=0;j<B;j++) candidate.slots[j].active=0;
        double error=mismatch(&candidate,nb);
        if (error<lowest) { best=candidate; inferred=other; lowest=error; }
        if (error==0) break;
    }
    int recovered=lowest!=0;
    if (recovered) { ++desyncs; reconcile(&best,nb); }
    if (recovered) { plan_length=0; matrix_reset(); }
    world=best;
    actions[1-focal]=inferred;
    after_step(actions,recovered);
    return recovered;
}
API(kf_features) void kf_features(void) { features(); }
API(kf_logits) float *kf_logits(int seat,int cold) {
    if (!coeffs || (unsigned)seat>1 || !(obs.cell[0]>=0 && obs.cell[0]<CELLS) ||
                                       !(obs.cell[1]>=0 && obs.cell[1]<CELLS)) return NULL;
    if (cold) map_cached=0;
    forward(seat,0);
    return logits;
}
API(kf_search_config) int kf_search_config(int s,int v,int sh,int ticks,double ms) {
    if (ticks<1 || ticks>12 || !isfinite(ms) || ms<0) return 0;
    settle=s || sh; safety=v || sh; shadow=sh; horizon=ticks; budget=ms;
    plan_length=0;
    return 1;
}
API(kf_decision) const double *kf_decision(void) { return decision; }
/* The two-Worker forward (kfbot_net.h). kf_split turns it on for the calls the page makes through
 * WebAssembly.promising, keeping the share `local` of each split matrix's rows here. The helper's side:
 * kf_rows computes rows [from, to) of large matrix `layer` for the inputs staged at kf_rows_in (each
 * kf_rows_dims(0) floats apart) into kf_rows_out (each kf_rows_dims(1) floats apart). */
API(kf_split) int kf_split(int on, double local) {
    if (!(local > 0 && local < 1) || (on && !large_count)) return 0;
    split_rows = on;
    split_local = local;
    return 1;
}
API(kf_rows_in) float *kf_rows_in(void) { return rows_in; }
API(kf_rows_out) float *kf_rows_out(void) { return rows_out; }
API(kf_rows_dims) int kf_rows_dims(int which) { return which ? rows_out_max : rows_in_max; }
API(kf_rows) int kf_rows(int layer, int inputs, int from, int to, int relu) {
    if (layer < 0 || layer >= large_count || inputs < 1 || inputs > 3) return 0;
    const Linear *l = large[layer];
    if (!(l->bf16 || l->q) || from < 0 || to > l->out || from > to) return 0;
    const float *x[3];
    float *y[3];
    for (int k = 0; k < 3; k++) { x[k] = rows_in + (size_t)k * rows_in_max; y[k] = rows_out + (size_t)k * rows_out_max; }
    matrix_rows(l, inputs, x, y, relu, from, to);
    return 1;
}

/* Check both the winning seat and the scoring tick in a fresh live round.
 * A timeout, exhausted beam or failed certificate always leaves policy in control. */
static int verify_plan(const unsigned char *moves,int n,double deadline) {
    kf_round r=world;
    long long actions[2]={8,8};
    for (int t=0;t<n;t++) {
        if (t%4==0 && search_now()>=deadline) return 0;
        actions[focal]=moves[t]*2;
        kf_frame_step_live(&maze,&r,actions,NULL,NULL);
        if (!r.tanks[focal].alive) return 0;
    }
    if (!r.frozen || r.winner!=focal || search_now()>=deadline) return 0;
    memmove(plan,moves,n);
    plan_length=n; plan_frame=world.frame;
    return 1;
}

enum { BEAM=16 };
typedef struct { kf_pose pose; double gap; unsigned char moves[KF_END]; } Escape;
static int settle_round(double deadline) {
    int n=(int)(world.end_count-KF_SCORE_AT);
    if (n<1 || n>KF_END-KF_SCORE_AT) return 0;
    long long offset=world.frame-plan_frame;
    if (offset>=0 && offset+n==plan_length && verify_plan(plan+offset,n,deadline)) return n;
    plan_length=0;
    unsigned char still[KF_END];
    memset(still,4,n);
    if (verify_plan(still,n,deadline)) return n;
    if (search_now()>=deadline) return 0;

    prepare_threats(focal,n-1,0);
    Escape beam[BEAM]={{0}}, next[BEAM];
    int count=1;
    beam[0].pose=world.tanks[focal].pose;
    for (int depth=0,stage=0;depth<n-1;stage++) {
        int length=1<<(stage%3), used=0;
        if (length>n-1-depth) length=n-1-depth;
        for (int i=0;i<count;i++) for (int m=0;m<KF_MOVES;m++) {
            if (search_now()>=deadline) return 0;
            Escape candidate=beam[i];
            candidate.gap=INFINITY;
            int t=0;
            for (;t<length;t++) {
                int tick=depth+t+1;
                kf_tank_step_live(&maze,&candidate.pose,m,1,0);
                if (search_hit(candidate.pose,tick,0,&candidate.gap)) break;
                candidate.moves[tick-1]=m;
            }
            if (t!=length) continue;
            int end=depth+length;
            /* Try a cheap full continuation from the most promising parent.
             * Only a successful live replay can install a cached plan. */
            if (end==n-1 || i==0) {
                memset(candidate.moves+end,m,n-end);
                if (verify_plan(candidate.moves,n,deadline)) return n;
            }
            int at=0;
            for (;at<used;at++) {
                kf_pose p=next[at].pose;
                if (p.x==candidate.pose.x && p.y==candidate.pose.y && p.rot==candidate.pose.rot) break;
            }
            if (at<used) continue;
            for (at=0;at<used && next[at].gap>=candidate.gap;at++) {}
            if (at==BEAM) continue;
            if (used<BEAM) used++;
            memmove(next+at+1,next+at,(used-at-1)*sizeof *next);
            next[at]=candidate;
        }
        if (!used) break;
        memcpy(beam,next,used*sizeof *next); count=used; depth+=length;
    }
    return 0;
}

/* Prefixes are exact live poses. A switch is allowed after every nonempty
 * prefix, including staying on the initial move for the whole horizon.
 * Return -1 on timeout: an unfinished proof cannot eliminate a button. */
static int one_switch(int seat,int horizon,int move,int certain_only,double deadline,int optional) {
    kf_pose prefix[13];
    prefix[0]=world.tanks[seat].pose;
    int held=0;
    for (int t=1;t<=horizon;t++) {
        if (optional && optional_now(VETO_TICK)>=deadline) return -1;
        prefix[t]=prefix[t-1];
        kf_tank_step_live(&maze,&prefix[t],move,1,0);
        if (search_hit(prefix[t],t,certain_only,NULL)) break;
        held=t;
    }
    if (held==horizon) return 1;
    for (int t=held;t>=1;t--) for (int m=0;m<KF_MOVES;m++) {
        if (m==move) continue;
        if (optional_now(VETO_TICK)>=deadline) return -1;
        kf_pose pose=prefix[t];
        int tick=t+1;
        for (;tick<=horizon;tick++) {
            if (optional && optional_now(VETO_TICK)>=deadline) return -1;
            kf_tank_step_live(&maze,&pose,m,1,0);
            if (search_hit(pose,tick,certain_only,NULL)) break;
        }
        if (tick>horizon) return 1;
    }
    return 0;
}

static int seat_veto(int seat,int horizon,double deadline,int optional) {
    if (!prepare_threats(seat,horizon,1)) return 0;
    int veto=0,witness=0;
    int ambiguous=0;
    for (int t=1;t<=horizon;t++) for (int k=0;k<threats[t].count;k++)
        ambiguous|=!threats[t].certain[k];
    /* Use a table witness only inside its certified prefix. Wall separation
     * and sliding can differ in the feature ghosts. */
    for (int pass=0;pass<2;pass++) for (int m=0;m<KF_MOVES;m++) {
        int g=seat*KF_MOVES+m;
        if ((f.first[g]<=horizon)!=pass) continue;
        if (optional_now(CONTROL)>=deadline) return witness ? veto : 0;
        if (exact_ghost_ticks[g]>=horizon && f.first[g]>horizon) { witness=1; continue; }
        if (exact_ghost_ticks[g]>=1 && f.first[g]==1) { veto|=3<<(2*m); continue; }
        int safe=one_switch(seat,horizon,m,0,deadline,optional);
        if (safe==1) witness=1;
        else if (safe==0 && (!ambiguous || one_switch(seat,horizon,m,1,deadline,optional)==0)) veto|=3<<(2*m);
    }
    return witness ? veto : 0;
}

static double decision_draw;
static int decision_greedy;
#include "kfbot_search.h"
/* Arena diagnostics can obtain the skipped policy sample after stopping the
 * decision timer. This uses the original uniform and never advances the RNG. */
API(kf_plain_button) int kf_plain_button(void) {
    if (decision[3]<0) {
        features();
        forward(focal,matrix_root && matrix_evaluate_root);
        decision[3]=policy_button(0,decision_greedy,temperature,decision_draw);
    }
    return (int)decision[3];
}
API(kf_decide) int kf_decide(int greedy) {
    if (!coeffs || !world.tanks[focal].alive || world.frozen) return 8;
    memset(decision,0,sizeof decision);
    double deadline=0;
    if (matrix_root) {
        deadline=(matrix_start>=0 ? matrix_start : search_now())+mc.total_ms;
        matrix_start=-1;
        matrix_evaluate_root=world.tanks[1-focal].alive && mc.node_cap>0 && search_now()<deadline;
        memset(&ml,0,sizeof ml);
    }
    decision_greedy=greedy;
    if (!greedy && temperature!=0) rng=1664525u*rng+1013904223u;
    decision_draw=rng/4294967296.0;
    decision[3]=-1;
    if ((settle || matrix_root) && !world.tanks[1-focal].alive && world.end_count>KF_SCORE_AT) {
        double start=search_now();
        decision[0]=1;
        decision[1]=settle_round(start+budget);
        decision[5]=search_now()-start;
        if (decision[1]) {
            decision[4]=2*plan[0];
            if (!shadow && !use_heads) return (int)decision[4];
            kf_plain_button();
            return (int)decision[shadow ? 3 : 4];
        }
    }
    int plain=kf_plain_button();
    decision[4]=plain;
    if ((safety || matrix_root) && world.tanks[1-focal].alive) {
        double start=search_now();
        decision[0]=2;
        int veto=seat_veto(focal,horizon,start+.75,0);
        decision[2]=veto;
        if (veto) decision[4]=policy_button(veto,greedy,temperature,decision_draw);
        decision[5]=search_now()-start;
        if (matrix_root) {
            int baseline=(int)decision[4];
            decision[0]=3;
            ml.baseline=baseline;
            // The private actor and the step-1 veto finish first. A partial
            // public pair pass cannot supply a prior to the matrix.
            double before=search_now();
            double cutoff=work_cutoff(deadline);
            if (matrix_evaluate_root && before<cutoff &&
                (use_heads || search_heads(focal,cutoff))) {
                ml.public_ms=use_heads ? 0 : search_now()-before;
                decision[4]=matrix_choice(baseline,veto,horizon==10 && decision[5]<.75,cutoff);
                if (search_now()>=deadline) {
                    decision[4]=baseline;
                    old_frame=-2;
                }
            } else if (matrix_evaluate_root) ml.public_ms=search_now()-before;
            decision[5]=search_now()-start;
        }
    }
    return shadow ? plain : (int)decision[4];
}

#ifdef KFBOT_TEST
/* Net-only parity uses the same split paths as a timed search, on a raw observation. */
API(kf_test_search_heads) const float *kf_test_search_heads(int seat) {
    if (!matrix_root || use_heads || !net.has_heads || (unsigned)seat>1) return NULL;
    forward(seat,1);
    begin_poll_profile(search_now(),PUBLIC_SETUP);
    int complete=search_heads(seat,DBL_MAX);
    profile_polls=0;
    return complete ? evaluation : NULL;
}
API(kf_test_peer_logits) const float *kf_test_peer_logits(void) { return peer_logits; }
API(kf_test_settle) int kf_test_settle(int seat,double ms) {
    focal=seat;
    return settle_round(search_now()+ms);
}
API(kf_test_plan) const unsigned char *kf_test_plan(void) { return plan; }
API(kf_test_refresh) void kf_test_refresh(void) { sync_fields(); rebuild_forecast(); }
API(kf_test_veto) int kf_test_veto(int seat,int ticks) {
    focal=seat; horizon=ticks; features();
    return seat_veto(focal,horizon,INFINITY,0);
}
API(kf_test_scored) int kf_test_scored(void) { return world.frozen ? world.winner : -1; }
/* Independent safety oracle for fixtures whose peer cannot intercept a shot.
 * Enumerate every allowed switch against the complete live round. */
API(kf_test_escape) int kf_test_escape(int seat,int move,int ticks) {
    for (int hold=1;hold<=ticks;hold++) for (int next=0;next<KF_MOVES;next++) {
        long long actions[2]={8,8};
        kf_round copy=world;
        for (int t=0;t<ticks && copy.tanks[seat].alive;t++) {
            actions[seat]=2*(t<hold ? move : next);
            kf_frame_step_live(&maze,&copy,actions,NULL,NULL);
        }
        if (copy.tanks[seat].alive) return 1;
    }
    return 0;
}
/* Feed both feature builders the same TensorSim frame while keeping their
 * histories and trajectory caches independent. Layout matches wasm_io.py. */
static double fixture[3+2*7+B*9];
API(kf_fixture) double *kf_fixture(void) { return fixture; }
API(kf_fixture_step) void kf_fixture_step(int a,int b,int recovered) {
    double *v=fixture;
    world.frame=v[0]; world.end_count=v[1]; world.frozen=v[2]; v+=3;
    for (int s=0;s<2;s++,v+=7) {
        kf_tank *t=&world.tanks[s];
        t->pose=(kf_pose){v[0],v[1],v[2]};
        t->alive=v[3]; t->released=v[4]; t->hit=v[5]; t->slide=v[6];
    }
    for (int i=0;i<B;i++,v+=9) {
        kf_slot *slot=&world.slots[i];
        slot->p=(kf_projectile){v[0],v[1],v[2],v[3],(int)v[4]};
        slot->active=v[5]; slot->owner=v[6]; slot->life=v[7]; slot->id=v[8];
    }
    long long actions[]={a,b};
    after_step(actions,recovered);
}
/* Only in the offline reference build: isolate the feature port from ambiguous
 * opponent actions. The production instance has no peer-button input. */
API(kf_replay_step) void kf_replay_step(int a,int b) {
    long long actions[]={a,b};
    kf_frame_step(&maze,&world,actions,NULL,NULL);
    after_step(actions,0);
}
/* For timing, put only forecast/history update and observation packing
 * inside the timer. The simulation step also returns the live bullet count. */
API(kf_timing_step) int kf_timing_step(int a,int b) {
    long long actions[]={a,b};
    kf_frame_step(&maze,&world,actions,NULL,NULL);
    if (world.frozen) return -1;
    int count=0;
    for (int i=0;i<B;i++) count+=world.slots[i].active;
    return count;
}
API(kf_timing_features) void kf_timing_features(int a,int b) {
    long long actions[]={a,b};
    after_step(actions,0);
    features();
}
/* Direct physics differential, outside the production observer. Test the
 * live arithmetic with known buttons so inference ties cannot mask drift. */
API(kf_physics_step) void kf_physics_step(int a,int b) {
    long long actions[]={a,b};
    kf_frame_step_live(&maze,&world,actions,NULL,NULL);
}
static double *physics_snapshot(const kf_round *r) {
    static double snapshot[2*8+1+10*9];
    int at=0,index[B],n=ordered(r,index);
    for (int i=0;i<2;i++) {
        kf_tank t=r->tanks[i];
        double values[]={t.pose.x,t.pose.y,t.pose.rot,t.alive,t.released,t.fired,t.hit,t.slide};
        memcpy(snapshot+at,values,sizeof values); at+=8;
    }
    snapshot[at++]=n;
    for (int j=0;j<n;j++) {
        kf_slot b=r->slots[index[j]];
        double values[]={b.p.x,b.p.y,b.p.vx,b.p.vy,b.life,b.owner,b.id,b.just,b.p.bounced};
        memcpy(snapshot+at,values,sizeof values); at+=9;
    }
    return snapshot;
}
API(kf_physics_state) double *kf_physics_state(void) { return physics_snapshot(&world); }
API(kf_test_rollout) double *kf_test_rollout(int seat,int row,int col,int ticks) {
    focal=seat;
    kf_round r=world;
    rollout(&r,row,col,ticks,INFINITY);
    return physics_snapshot(&r);
}
/* Buffers are packed row-major, followed by row and column priors. */
API(kf_test_solve) double *kf_test_solve(double *v,int n,int k,double lambda,int iterations) {
    if (n<1 || n>SIDE || k<1 || k>SIDE) return NULL;
    Matrix m={0};
    m.side[0].n=n; m.side[1].n=k;
    for (int i=0;i<n;i++) memcpy(m.value[i],v+i*k,k*sizeof(double));
    memcpy(m.side[0].prior,v+n*k,n*sizeof(double));
    memcpy(m.side[1].prior,v+n*k+n,k*sizeof(double));
    solve(&m,iterations,lambda,0,INFINITY);
    memcpy(v,m.mix[0],n*sizeof(double));
    memcpy(v+n,m.mix[1],k*sizeof(double));
    return v;
}
static double test_layer_ms;
API(kf_test_poll_max) const double *kf_test_poll_max(void) { return poll_max; }
API(kf_test_layer_ms) double kf_test_layer_ms(void) { return test_layer_ms; }
API(kf_test_matrix) int kf_test_matrix(int seat,int baseline,int cap,double ms) {
    focal=seat; matrix_root=1; matrix_reset();
    mc.argmax=1; mc.node_cap=cap;
    /* Fixtures need both actor priors, but no weights. */
    for (int i=0;i<BUTTONS;i++) logits[i]=peer_logits[i]=i==8 ? 1 : 0;
    evaluation[0]=evaluation[1]=.4f; evaluation[2]=evaluation[3]=.1f;
    /* Synthetic fixture records carry slot ownership and IDs. */
    world.tanks[0].fired=world.tanks[1].fired=0;
    for (int i=0;i<B;i++) if (world.slots[i].active) {
        ++world.tanks[world.slots[i].owner].fired;
        if (world.slots[i].id>world.depth) world.depth=world.slots[i].id;
    }
    features();
    int veto=seat_veto(seat,10,INFINITY,0);
    memset(&ml,0,sizeof ml);
    double start=search_now();
    begin_poll_profile(start,CONTROL);
    int choice=matrix_choice(baseline,veto,1,work_cutoff(start+ms));
    test_layer_ms=optional_now(CONTROL)-start;
    profile_polls=0;
    return choice;
}
#endif
