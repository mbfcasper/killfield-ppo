/* Included after the live observer and safety filter. Round snapshots own all
 * mutable physics. Geometry, root forecasts and the actor are read-only. */
typedef struct {
    double total_ms, kl, gain, commit, reuse, argmax, iterations, node_cap;
    double danger_weight, dodge_weight, shot_weight, radius, shot_range;
    double dko_cost, stall_cost, stall_start, stall_ramp, settle_risk;
    double forecast_ticks, dodge_ticks, shot_ticks;
} MatrixConfig;
#define MATRIX_DEFAULTS {35,.06,.015,4,1,0,24,270,1.4,.4,.55,1.2,2,.15,.5,400,400,.4,12,4,12}
static const MatrixConfig matrix_defaults=MATRIX_DEFAULTS;
static MatrixConfig mc=MATRIX_DEFAULTS;
static void matrix_init(void) { mc=matrix_defaults; matrix_reset(); }
API(kf_matrix_config) int kf_matrix_config(const double *v) {
    const double maxima[]={40,1e12,10,5,1,1,256,4096,100,100,100,10,20,10,10,1e7,1e7,1,24,12,24};
    _Static_assert(sizeof mc==sizeof maxima,"matrix config layout");
    for (size_t i=0;i<sizeof maxima/sizeof *maxima;i++) if (!isfinite(v[i]) || v[i]<0 || v[i]>maxima[i]) return 0;
    for (int i=3;i<=7;i++) if (floor(v[i])!=v[i]) return 0;
    if (v[3]<3 || v[6]<1 || v[11]<=0 || v[12]<=0 || v[16]<=0) return 0;
    for (int i=18;i<21;i++) if (floor(v[i])!=v[i] || v[i]<1) return 0;
    memcpy(&mc,v,sizeof mc);
    matrix_reset();
    return 1;
}
API(kf_matrix_defaults) const double *kf_matrix_defaults(void) { return (const double *)&matrix_defaults; }
static double matrix_start=-1;
static double matrix_deadline;
static int matrix_evaluate_root;
API(kf_matrix_start) void kf_matrix_start(double start) { matrix_start=start; }

enum { SIDE=5, BUTTONS=18, CACHE=256 };
typedef struct { int n, action[SIDE]; double prior[SIDE]; } Actions;
typedef struct {
    Actions side[2]; /* row = focal, column = opponent */
    double value[SIDE][SIDE], mix[2][SIDE], score[SIDE], mean;
} Matrix;
typedef struct { double danger[2], dodge[2], shot[2]; int close; } Measures;
typedef struct { double p[4]; } Outcome;
/* Network outputs bypass the hand evaluator's cache. */
typedef Outcome (*NetworkLeaf)(const kf_maze *,const kf_round *,int seat);
static NetworkLeaf network_leaf;
static struct {
    double nodes,stage,time[3],hits,extensions,baseline,nrow,ncol;
    double actions[2][SIDE],mix[2][SIDE],values[SIDE][SIDE];
    double public_ms;
} ml;
API(kf_matrix_log) const double *kf_matrix_log(void) { return (const double *)&ml; }
typedef struct {
    long long root_frame;
    uint32_t hash;
    int valid,has_value;
    kf_round state;
    Measures m;
    double base;
    float prior[4];
    Outcome value;
} LeafEntry;
static LeafEntry cache[CACHE];
static double old_mix[2][BUTTONS];
static long long old_frame=-2,commit_until;
static int last_veto,last_shot=-1;
static void matrix_reset(void) {
    old_frame=-2; commit_until=-1; matrix_start=-1;
    if (matrix_root) memset(cache,0,sizeof cache);
}

static int matrix_bullet(const kf_maze *m,kf_round *r,int i) {
    kf_slot *b=&r->slots[i];
    long long tick=r->frame-world.frame;
    if (tick>0 && tick<FT && world.slots[i].active && world.slots[i].id==b->id &&
        b->p.vx!=0 && b->p.vy!=0) {
        int j=i*FT+(int)tick;
        if (f.hittable[j]) {
            b->p.x=f.x[j]; b->p.y=f.y[j]; b->p.bounced=f.bounced[j];
            b->p.vx=copysign(fabs(b->p.vx),f.signs[j]&1 ? -1 : 1);
            b->p.vy=copysign(fabs(b->p.vy),f.signs[j]&2 ? -1 : 1);
            return f.event[j];
        }
    }
    return kf_bullet_step(m,&b->p);
}
#include "kfbot_search_frame.h"
static void matrix_tick(kf_round *r,int row,int col) {
    long long buttons[2];
    buttons[focal]=row; buttons[1-focal]=col;
    kf_matrix_frame(&maze,r,buttons,NULL,NULL);
}
static int rollout(kf_round *r,int row,int col,int ticks,double deadline) {
    for (int t=0;t<ticks && !r->frozen;t++) {
        if (optional_now(FRAME)>=deadline) return 0;
        matrix_tick(r,row,col);
        row &= ~1; col &= ~1;
    }
    return 1;
}
static double near_score(kf_pose tank,kf_projectile p,double radius) {
    double dx=(p.x-tank.x)/maze.scale, dy=(p.y-tank.y)/maze.scale;
    return fmax(0,1-(dx*dx+dy*dy)/(radius*radius));
}
/* Clearance against a stationary pose and the best of two four-tick escape
 * endpoints. Compare the same three poses against every forecasted bullet. */
static Measures measure(const kf_round *r) {
    Measures m={0};
    kf_pose escape[2][2];
    double exposure[2][2]={{0}};
    int any=0;
    for (int i=0;i<B;i++) any |= r->slots[i].active;
    for (int s=0;s<2;s++) {
        if (optional_now(CONTROL)>=matrix_deadline) return m;
        kf_pose here=r->tanks[s].pose;
        if (!r->tanks[s].alive) continue;
        if (any) for (int d=0;d<2;d++) {
            escape[s][d]=here;
            for (int t=0;t<(int)mc.dodge_ticks;t++) {
                if (optional_now(DODGE_TICK)>=matrix_deadline) return m;
                kf_tank_step_live(&maze,&escape[s][d],d ? 7 : 1,1,0);
            }
        }
        if (r->tanks[1-s].alive && kf_can_fire(r->tanks[s].released,r->tanks[s].fired)) {
            kf_projectile shot=kf_muzzle(&maze,here);
            for (int t=1;t<=(int)mc.shot_ticks;t++) {
                if ((t-1)%4==0 && optional_now(BULLET_TICKS)>=matrix_deadline) return m;
                kf_bullet_step(&maze,&shot);
                m.shot[s]=fmax(m.shot[s],near_score(r->tanks[1-s].pose,shot,mc.shot_range));
            }
        }
    }
    int offset=(int)(r->frame-world.frame);
    for (int i=0;i<B;i++) {
        const kf_slot *b=&r->slots[i];
        if (!b->active) continue;
        if (optional_now(CONTROL)>=matrix_deadline) return m;
        kf_projectile p=b->p;
        /* Descendants cannot change a surviving root bullet's wall path.
         * IDs alone are insufficient for shots born independently on siblings. */
        int shared=world.slots[i].active && world.slots[i].id==b->id && offset>=0 && offset+mc.forecast_ticks<FT;
        for (int t=1;t<=(int)mc.forecast_ticks && t<=b->life;t++) {
            if ((t-1)%4==0 && optional_now(BULLET_TICKS)>=matrix_deadline) return m;
            if (shared) {
                int at=i*FT+offset+t;
                p.x=f.x[at]; p.y=f.y[at]; p.bounced=f.bounced[at];
            } else kf_bullet_step(&maze,&p);
            for (int s=0;s<2;s++) {
                if (!r->tanks[s].alive || (b->owner==s && !p.bounced)) continue;
                double danger=near_score(r->tanks[s].pose,p,mc.radius);
                m.close |= danger>0;
                m.danger[s]=fmax(m.danger[s],danger);
                for (int d=0;d<2;d++)
                    exposure[s][d]=fmax(exposure[s][d],near_score(escape[s][d],p,mc.radius));
            }
        }
    }
    for (int s=0;s<2;s++) m.dodge[s]=m.danger[s]-fmin(exposure[s][0],exposure[s][1]);
    return m;
}
static Measures state_measures(const kf_round *r,LeafEntry **entry) {
    if (!mc.reuse) return measure(r);
    uint32_t h=2166136261u;
    const unsigned char *bytes=(const unsigned char *)r;
    for (size_t i=0;i<sizeof *r;i++) h=(h^bytes[i])*16777619u;
    unsigned bucket=h%CACHE;
    if (cache[bucket].valid && cache[bucket].hash==h &&
        cache[bucket].root_frame>=world.frame-1 && !memcmp(&cache[bucket].state,r,sizeof *r)) {
        if (entry) *entry=&cache[bucket];
        ++ml.hits; return cache[bucket].m;
    }
    Measures m=measure(r);
    if (optional_now(CONTROL)>=matrix_deadline) return m;
    if (entry) *entry=&cache[bucket];
    cache[bucket].hash=h; cache[bucket].valid=1; cache[bucket].has_value=0; cache[bucket].root_frame=world.frame;
    memcpy(&cache[bucket].state,r,sizeof *r);
    return cache[bucket].m=m;
}
static double advantage(Measures m,int s) {
    return -mc.danger_weight*m.danger[s]+mc.dodge_weight*m.dodge[s]+mc.shot_weight*m.shot[s];
}
static double root_advantage;
static Outcome leaf_value(const kf_round *r,int *close) {
    Outcome out={{0}};
    int a=r->tanks[focal].alive,b=r->tanks[1-focal].alive;
    *close=0;
    if (r->frozen || (!a && !b)) {
        out.p[(a==b) ? 2 : !a]=1;
        return out;
    }
    LeafEntry *entry=NULL;
    Measures m=state_measures(r,&entry);
    *close=m.close;
    if (!a || !b) {
        int survivor=a ? focal : 1-focal;
        out.p[2]=mc.settle_risk*m.danger[survivor];
        out.p[!a]=1-out.p[2];
        return out;
    }
    if (network_leaf) return network_leaf(&maze,r,focal);
    if (entry && entry->has_value && entry->base==root_advantage &&
        !memcmp(entry->prior,evaluation,sizeof entry->prior)) return entry->value;
    double delta=advantage(m,focal)-advantage(m,1-focal)-root_advantage;
    double sum=0,peak=-INFINITY;
    for (int i=0;i<4;i++) {
        out.p[i]=log(evaluation[i])+(i==0 ? delta : i==1 ? -delta : 0);
        peak=fmax(peak,out.p[i]);
    }
    for (int i=0;i<4;i++) sum+=(out.p[i]=exp(out.p[i]-peak));
    for (int i=0;i<4;i++) out.p[i]/=sum;
    if (entry) {
        entry->base=root_advantage; memcpy(entry->prior,evaluation,sizeof entry->prior);
        entry->value=out; entry->has_value=1;
    }
    return out;
}
static double utility(Outcome o,long long frame) {
    double stall=mc.stall_cost*kf_clamp((frame-mc.stall_start)/mc.stall_ramp,0,1);
    return o.p[0]-o.p[1]-mc.dko_cost*o.p[2]-stall*o.p[3];
}

/* RM+ on a simplex with a KL cost for each player. At a regularized
 * equilibrium each action has at least prior[i]*exp(-payoff_span/lambda)
 * mass (the Gibbs best response). Parametrize that lower bound explicitly.
 * This keeps log gradients finite, also in the large-lambda limit. */
static int solve(Matrix *m,int iterations,double lambda,int warm,double deadline) {
    double regret[2][SIDE]={{0}}, raw[2][SIDE],p[2][SIDE],sum[2][SIDE]={{0}};
    double lo=INFINITY,hi=-INFINITY;
    for (int i=0;i<m->side[0].n;i++) for (int j=0;j<m->side[1].n;j++) {
        lo=fmin(lo,m->value[i][j]); hi=fmax(hi,m->value[i][j]);
    }
    double free_mass=lambda>0 ? -expm1(-(hi-lo)/lambda) : 1;
    for (int s=0;s<2;s++) for (int i=0;i<m->side[s].n;i++)
        if (warm) regret[s][i]=old_mix[s][m->side[s].action[i]];
    for (int it=0;it<iterations;it++) {
        if (optional_now(SOLVE_ITERATION)>=deadline) return 0;
        double u[2][SIDE]={{0}};
        for (int s=0;s<2;s++) {
            Actions *set=&m->side[s];
            double total=0;
            for (int i=0;i<set->n;i++) total+=regret[s][i];
            for (int i=0;i<set->n;i++) {
                raw[s][i]=total>0 ? regret[s][i]/total : set->prior[i];
                p[s][i]=(1-free_mass)*set->prior[i]+free_mass*raw[s][i];
                sum[s][i]+=(it+1)*p[s][i];
            }
        }
        for (int i=0;i<m->side[0].n;i++) for (int j=0;j<m->side[1].n;j++) {
            u[0][i]+=m->value[i][j]*p[1][j];
            u[1][j]-=m->value[i][j]*p[0][i];
        }
        for (int s=0;s<2;s++) {
            double avg=0;
            for (int i=0;i<m->side[s].n;i++) {
                if (lambda>0) u[s][i]-=lambda*log(fmax(p[s][i],1e-30)/m->side[s].prior[i]);
                avg+=u[s][i]*raw[s][i];
            }
            for (int i=0;i<m->side[s].n;i++)
                regret[s][i]=fmax(0,regret[s][i]+free_mass*(u[s][i]-avg));
        }
    }
    double count=.5*iterations*(iterations+1);
    for (int s=0;s<2;s++) for (int i=0;i<m->side[s].n;i++) m->mix[s][i]=sum[s][i]/count;
    m->mean=0;
    for (int i=0;i<m->side[0].n;i++) {
        m->score[i]=0;
        for (int j=0;j<m->side[1].n;j++) m->score[i]+=m->value[i][j]*m->mix[1][j];
        m->mean+=m->score[i]*m->mix[0][i];
    }
    return optional_now(CONTROL)<deadline;
}

static double actor_mass[2][BUTTONS];
static void actor_prior(int s,const float *logit) {
    double best=logit[0];
    for (int i=1;i<BUTTONS;i++) best=fmax(best,logit[i]);
    for (int i=0;i<BUTTONS;i++) actor_mass[s][i]=fmax(1e-15,exp((logit[i]-best)/(temperature>0 ? temperature : 1)));
}
static void add_action(Actions *set,int button,const double *mass,int limit) {
    if (button<0 || set->n>=limit || !mass[button]) return;
    for (int i=0;i<set->n;i++) if (set->action[i]==button) return;
    set->action[set->n]=button; set->prior[set->n++]=mass[button];
}
static int actions_for(Actions *set,const kf_round *r,int s,int limit,int incumbent,int veto,int at_root) {
    int seat=s ? 1-focal : focal;
    int fire=r->tanks[1-seat].alive && kf_can_fire(r->tanks[seat].released,r->tanks[seat].fired);
    if (!r->tanks[seat].alive || r->frozen) {
        *set=(Actions){.n=1,.action={8},.prior={1}};
        return -1;
    }
    double mass[BUTTONS]={0};
    for (int a=0;a<BUTTONS;a++) if (!(veto & (1<<a))) mass[fire ? a : a&~1]+=actor_mass[s][a];
    set->n=0;
    add_action(set,fire ? incumbent : incumbent&~1,mass,limit);
    int best_shot=-1,escape=-1;
    double best_dodge=-INFINITY,best_hit=-INFINITY;
    for (int m=0;m<KF_MOVES;m++) {
        int a=2*m,g=seat*KF_MOVES+m;
        if (!mass[a]) continue;
        /* Hit time first, then clearance, then actor probability. */
        double dodge=f.first[g]+.5*f.dodge[4*g+1];
        if (escape<0 || dodge>best_dodge || (dodge==best_dodge && mass[a]>mass[escape])) {
            best_dodge=dodge; escape=a;
        }
        if (!mass[a+1]) continue;
        int turn=m%3-1,plan=turn<0 ? 1 : turn>0 ? 2 : 0;
        double hit=0;
        if (at_root && m/3==1) for (int j=0;j<KF_MOVES;j++) {
            int t=(int)f.times[(seat*KF_SHOTS+plan)*KF_MOVES+j];
            if (t<=KF_HORIZON) hit+=1./t;
        }
        if (best_shot<0 || hit>best_hit || (hit==best_hit && mass[a+1]>mass[best_shot])) {
            best_hit=hit; best_shot=a+1;
        }
    }
    if (at_root) add_action(set,escape,mass,limit);
    add_action(set,best_shot,mass,limit);
    while (set->n<limit) {
        int best=-1;
        for (int a=0;a<BUTTONS;a++) {
            if (!mass[a]) continue;
            int used=0;
            for (int i=0;i<set->n;i++) used |= set->action[i]==a;
            if (!used && (best<0 || mass[a]>mass[best])) best=a;
        }
        if (best<0) break;
        add_action(set,best,mass,limit);
    }
    double total=0;
    for (int i=0;i<set->n;i++) total+=set->prior[i];
    for (int i=0;i<set->n;i++) set->prior[i]/=total;
    return best_shot;
}

typedef struct {
    Matrix game;
    kf_round end[SIDE][SIDE];
    unsigned char close[SIDE][SIDE];
} Ply;
static int cell_leaf(Ply *ply,int i,int j,const kf_round *parent,int ticks,int release,double deadline) {
    if (ml.nodes>=mc.node_cap || optional_now(CONTROL)>=deadline) return 0;
    kf_round *r=&ply->end[i][j];
    *r=*parent;
    int row=ply->game.side[0].action[i],col=ply->game.side[1].action[j];
    if (release) { row &= ~1; col &= ~1; }
    if (!rollout(r,row,col,ticks,deadline) || optional_now(CONTROL)>=deadline) return 0;
    int close;
    Outcome o=leaf_value(r,&close);
    if (optional_now(CONTROL)>=deadline) return 0;
    ++ml.nodes;
    ply->game.value[i][j]=utility(o,r->frame);
    ply->close[i][j]=close;
    return 1;
}
static int expand(Ply *p,const kf_round *parent,int row,int col,int ticks,double deadline) {
    actions_for(&p->game.side[0],parent,0,3,row&~1,0,0);
    actions_for(&p->game.side[1],parent,1,3,col&~1,0,0);
    for (int i=0;i<p->game.side[0].n;i++) for (int j=0;j<p->game.side[1].n;j++)
        if (!cell_leaf(p,i,j,parent,ticks,0,deadline)) return 0;
    return solve(&p->game,(int)mc.iterations,mc.kl,0,deadline);
}
/* Rank joint support by product probability. A mask marks cells eligible
 * for this expansion, including deterministic ties in row-major order. */
static int support(const Matrix *m,unsigned mask) {
    int best=-1;
    double weight=-1;
    for (int i=0;i<m->side[0].n;i++) for (int j=0;j<m->side[1].n;j++) {
        int k=i*SIDE+j;
        double w=m->mix[0][i]*m->mix[1][j];
        if ((mask & (1u<<k)) && w>weight) { best=k; weight=w; }
    }
    return best;
}
static int backup(Matrix *parent,int k,double value,int warm,double deadline) {
    Matrix candidate=*parent;
    candidate.value[k/SIDE][k%SIDE]=value;
    if (!solve(&candidate,(int)mc.iterations,mc.kl,warm,deadline)) return 0;
    *parent=candidate;
    return 1;
}

static int matrix_choice(int baseline,int veto,int checked_ten,double deadline) {
    static Ply root,child[SIDE*SIDE],grandchild,extension;
    static kf_round first[SIDE][SIDE];
    double start=optional_now(CONTROL);
    matrix_deadline=deadline;
    ml.baseline=baseline;
    if (start>=deadline || mc.node_cap==0) return baseline;
    int peer_mask=seat_veto(1-focal,10,deadline,1);
    int own_mask=veto;
    if (!checked_ten && optional_now(CONTROL)<deadline) own_mask |= seat_veto(focal,10,deadline,1);
    if (own_mask==0x3ffff) return baseline;
    if (optional_now(CONTROL)>=deadline) { ml.time[0]=optional_now(CONTROL)-start; return baseline; }
    actor_prior(0,logits); actor_prior(1,peer_logits);
    Matrix *m=&root.game;
    int incumbent=(int)f.action[focal];
    if (!kf_can_fire(world.tanks[focal].released,world.tanks[focal].fired)) incumbent &= ~1;
    int shot=actions_for(&m->side[0],&world,0,5,incumbent,own_mask,1);
    actions_for(&m->side[1],&world,1,5,(int)f.action[1-focal],peer_mask,1);
    Measures base=state_measures(&world,NULL);
    root_advantage=advantage(base,focal)-advantage(base,1-focal);
    int warm=mc.reuse && old_frame==world.frame-1;
    for (int i=0;i<m->side[0].n;i++) for (int j=0;j<m->side[1].n;j++) {
        if (optional_now(FRAME)>=deadline || ml.nodes>=mc.node_cap) goto incomplete;
        kf_round *one=&first[i][j]; *one=world;
        matrix_tick(one,m->side[0].action[i],m->side[1].action[j]);
        if (!cell_leaf(&root,i,j,one,3,1,deadline)) goto incomplete;
    }
    if (!solve(m,(int)mc.iterations,mc.kl,warm,deadline)) goto incomplete;
    ml.stage=1;
    ml.time[0]=optional_now(CONTROL)-start;
    start=optional_now(CONTROL);
    unsigned available=(1u<<(SIDE*SIDE))-1, deepened=0;
    for (int line=0;line<12;line++) {
        int k=support(m,available);
        if (k<0) break;
        int i=k/SIDE,j=k%SIDE;
        if (!expand(&child[k],&first[i][j],m->side[0].action[i],m->side[1].action[j],4,deadline) ||
            !backup(m,k,child[k].game.mean,warm,deadline)) goto finish_b;
        deepened |= 1u<<k; available &= ~(1u<<k); ml.stage=2;
    }
finish_b:
    ml.time[1]=optional_now(CONTROL)-start;
    start=optional_now(CONTROL);
    for (int line=0;line<6 && optional_now(CONTROL)<deadline && ml.nodes<mc.node_cap;line++) {
        int k=support(m,deepened);
        if (k<0) break;
        deepened &= ~(1u<<k);
        Ply *b=&child[k];
        int h=support(&b->game,~0u),i=h/SIDE,j=h%SIDE;
        if (!expand(&grandchild,&b->end[i][j],b->game.side[0].action[i],b->game.side[1].action[j],8,deadline) ||
            !backup(&b->game,h,grandchild.game.mean,0,deadline) ||
            !backup(m,k,b->game.mean,warm,deadline)) break;
        ml.stage=3;
        unsigned danger=0;
        Matrix *c=&grandchild.game;
        for (int x=0;x<c->side[0].n;x++) for (int y=0;y<c->side[1].n;y++)
            if (grandchild.close[x][y]) danger |= 1u<<(x*SIDE+y);
        int d=support(c,danger);
        if (d<0) continue;
        int x=d/SIDE,y=d%SIDE;
        if (!expand(&extension,&grandchild.end[x][y],c->side[0].action[x],c->side[1].action[y],8,deadline) ||
            !backup(c,d,extension.game.mean,0,deadline) ||
            !backup(&b->game,h,c->mean,0,deadline) || !backup(m,k,b->game.mean,warm,deadline)) break;
        ++ml.extensions;
    }
    ml.time[2]=optional_now(CONTROL)-start;
    int pick=0,old=-1;
    double cumulative=0;
    for (int i=0;i<m->side[0].n;i++) {
        if (mc.argmax || decision_greedy || temperature==0) {
            if (m->mix[0][i]>m->mix[0][pick]) pick=i;
        } else {
            if (decision_draw>=cumulative) pick=i;
            cumulative+=m->mix[0][i];
        }
        if (m->side[0].action[i]==incumbent) old=i;
    }
    int continuing=old_frame==world.frame-1 && world.frame<commit_until &&
        last_veto==own_mask && last_shot==shot;
    if (continuing && old>=0 && m->score[pick]-m->score[old]<=mc.gain) pick=old;
    if (!continuing || m->side[0].action[pick]!=incumbent) commit_until=world.frame+(int)mc.commit;
    old_frame=world.frame; last_shot=shot; last_veto=own_mask;
    memset(old_mix,0,sizeof old_mix);
    ml.nrow=m->side[0].n; ml.ncol=m->side[1].n;
    for (int s=0;s<2;s++) for (int i=0;i<m->side[s].n;i++) {
        int a=m->side[s].action[i];
        old_mix[s][a]=ml.mix[s][i]=m->mix[s][i]; ml.actions[s][i]=a;
    }
    memcpy(ml.values,m->value,sizeof ml.values);
    return m->side[0].action[pick];
incomplete:
    ml.time[0]=optional_now(CONTROL)-start;
    return baseline;
}
