/* Astra pass two. Coordinates are in 50-unit cells. Angles are integers in
 * quarter degrees, clockwise from up. Only the root uses the careful wall
 * slide. The deep rollout is Astra's cheaper model, part of the policy. */
#ifndef KILLFIELD_KHEUR_ASTRA_H
#define KILLFIELD_KHEUR_ASTRA_H
#include "kphys.h"
#ifdef __CUDACC__
#define AH_FN static __device__ inline
#else
#define AH_FN static inline
#endif
#ifndef AH_WARP
#define AH_WARP 0
#endif
#ifndef AH_LANES
#define AH_LANES 1
#endif
#define AH_PI KF_C(3.14159265358979323846)
#define AH_BW (KF_C(30.5)*KF_C(.275))
#define AH_BH (KF_C(40.5)*KF_C(.275))
#define AH_TIP (55*KF_C(.275))
#define AH_TUBE (KF_C(8.5)*KF_C(.275))
#define AH_MUZZLE (KF_C(50.0)*KF_C(4.5)/16)
enum { AH_H=28, AH_RAY=72, AH_TARGET=92, AH_WIDTH=7, AH_ESC=45, AH_ESC_T=24 };

typedef struct { kf_real x,y; } ah_xy;
typedef struct { kf_real x,y; int a; } ah_pose;
typedef struct { kf_real x,y,vx,vy; int owner,bounced,age; } ah_bullet;
typedef struct { kf_real x,y,w; } ah_threat;
typedef struct { kf_real reward,rapid; int bounce; } ah_shot;
typedef struct {
    ah_pose p,hunter;
    kf_real travel,real,hyp,exposure,return_risk,first_changed,aim_cost,exchange,worst_race,rank;
    int root,fire;
} ah_node;
#if AH_WARP
/* One seat per block. The long trajectories are time-major within a seat;
 * lanes predicting different responses at the same tick access adjacent poses. */
typedef struct {
    ah_pose escape[25][45];
    ah_xy returns[29][9];
    ah_node candidates[63];
} ah_tables;
typedef struct {
    ah_xy waypoint[7];
    int desired[7], navigation[7];
    kf_real initial[7];
    unsigned char bands[27*23];
    ah_pose prediction[93][5];
    ah_node beam[7];
    ah_threat field[29*14];
    kf_real ranks[63];
} ah_shared;
#define AH_prediction(s,i) ((s)->hot->prediction[(i)%93][(i)/93])
#define AH_escape(s,i) ((s)->tab->escape[(i)%25][(i)/25])
#define AH_returns(s,i) ((s)->tab->returns[(i)%29][(i)/29])
#define AH_candidates(s,i) ((s)->tab->candidates[i])
#define AH_beam(s,i) ((s)->hot->beam[i])
#define AH_ranks(s,i) ((s)->hot->ranks[i])
#define AH_field(s,i) ((s)->hot->field[i])
#define AH_AT(s,member,i) AH_##member(s,(i))
#define AH_FIRST ((int)threadIdx.x & 31)
#define AH_STRIDE 32
#define AH_SYNC() __syncwarp()
#else
typedef struct {
    ah_pose prediction[5*93][AH_LANES], escape[45*25][AH_LANES];
    ah_threat field[29*14][AH_LANES];
    ah_xy returns[9*29][AH_LANES];
    ah_node beam[7][AH_LANES], candidates[63][AH_LANES];
    kf_real ranks[63][AH_LANES]; /* coalesced stable-max scans across a warp */
} ah_tables;
#define AH_AT(s,member,i) ((s)->tab->member[(i)][(s)->lane])
#define AH_FIRST 0
#define AH_STRIDE 1
#define AH_SYNC() ((void)0)
#endif

typedef struct {
#if AH_WARP
    ah_shared *hot;
#endif
    ah_tables *tab;
    double *diagnostics;  /* optional same-input replay check */
    int lane,w,h,seat,frame,round,count,fighting,motion;
    unsigned char const *bands;
    kf_real xl[13],xh[13],yl[11],yh[11];
    ah_pose me,enemy,roots[9];
    ah_bullet bullets[KF_SLOTS];
    unsigned char links[120],field_size[29],covered[45];
    short dist[120];
    int target;
    ah_shot shots[9];
} ah_state;
typedef struct {
    int initialized,round,fired,last_shot,last_move,last_aim,still,roaming,has_origin;
    unsigned int rng;
    /* Persistent bytes are shared with the host reference/checkpoint. Narrow
     * coordinates on load, before using them in any device calculation. */
    struct { double x,y; } origin,roam_goal;
} ah_memory;

AH_FN int ah_wrap(int a) { return (a+1440)%1440; }
AH_FN int ah_diff(int a,int b) { return (a-b+2160)%1440-720; }
AH_FN int ah_sign(kf_real a) { return (a>0)-(a<0); }
AH_FN int ah_bearing(kf_real x,kf_real y) { return ah_wrap((int)kf_floor(kf_atan2(x,-y)*720/AH_PI+KF_C(.5))); }
AH_FN int ah_clip(int x,int n) { return x<0 ? 0 : x>=n ? n-1 : x; }
AH_FN kf_real ah_len(kf_real x,kf_real y) {
    kf_real m=kf_max(kf_abs(x),kf_abs(y));
    if (m==0) return 0;
    x/=m; y/=m;
    return m*kf_sqrt(x*x+y*y);
}
AH_FN kf_real ah_trig(int a,int component) {
#ifdef AH_LATTICE
    return ah_angles[a][component];
#else
    return component ? kf_cos(a*AH_PI/720) : kf_sin(a*AH_PI/720);
#endif
}
AH_FN ah_xy ah_point(kf_real x,kf_real y) { ah_xy p={x,y}; return p; }
AH_FN int ah_same_pose(ah_pose a,ah_pose b) { return a.x==b.x && a.y==b.y && a.a==b.a; }
AH_FN int ah_cell(ah_state *s,kf_real x,kf_real y) {
    return ah_clip((int)kf_floor(x/50),s->w)+s->w*ah_clip((int)kf_floor(y/50),s->h);
}
AH_FN int ah_neighbour(ah_state *s,int cell,int d) {
    return cell+(d==0 ? 1 : d==1 ? -1 : d==2 ? s->w : -s->w);
}
AH_FN void ah_board(ah_state *s,int w,int h,const unsigned char *bands,
                    const kf_real *gx,const kf_real *gy,kf_real k,kf_real half) {
    s->w=w; s->h=h; s->bands=bands;
    for (int i=0;i<=w;++i) { s->xl[i]=gx[i]*k-half*k; s->xh[i]=gx[i]*k+half*k; }
    for (int j=0;j<=h;++j) { s->yl[j]=gy[j]*k-half*k; s->yh[j]=gy[j]*k+half*k; }
    /* The nine JS midpoint samples necessarily cross the floored portal
     * stroke if present. Read that stroke from the simulator's padded bands. */
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        const unsigned char *c=bands+(2*x+2)*23+2*y+2;
        s->links[x+y*w]=(x+1<w && !c[23]) | ((x>0 && !c[-23])<<1) |
                        ((y+1<h && !c[1])<<2) | ((y>0 && !c[-1])<<3);
    }
}
typedef struct {
    const unsigned char *centre;
    kf_real xl,xh,yl,yh;
} ah_patch;
AH_FN ah_patch ah_patch_at(ah_state *s,kf_real x,kf_real y) {
    int i=ah_clip((int)kf_floor(x/50+KF_C(.5)),s->w+1), j=ah_clip((int)kf_floor(y/50+KF_C(.5)),s->h+1);
    ah_patch p={s->bands+(2*i+1)*23+2*j+1,s->xl[i],s->xh[i],s->yl[j],s->yh[j]};
    return p;
}
AH_FN int ah_test(ah_patch p,kf_real x,kf_real y) {
    return p.centre[((x>p.xh)-(x<p.xl))*23 + (y>p.yh)-(y<p.yl)]!=0;
}
AH_FN int ah_wall(ah_state *s,kf_real x,kf_real y) { return ah_test(ah_patch_at(s,x,y),x,y); }
AH_FN int ah_blocked(ah_state *s,kf_real x,kf_real y,int a,int start,int end) {
    ah_patch p=ah_patch_at(s,x,y);
    if (!*p.centre) return 0;
    int far_x=x<p.xl-16 || x>p.xh+16, far_y=y<p.yl-16 || y>p.yh+16;
    if (far_x && (far_y || !p.centre[x>p.xh?23:-23])) return 0;
    if (far_y && !p.centre[y>p.yh?1:-1]) return 0;
    for (int i=start;i<end;++i) {
#ifdef AH_LATTICE
        kf_real px=x+ah_offsets[a][i][0], py=y+ah_offsets[a][i][1];
#else
        const kf_real lx[21]={-KF_C(30.5),KF_C(30.5),-KF_C(7.5),KF_C(7.5),-KF_C(15.25),KF_C(15.25),-KF_C(30.5),KF_C(30.5),0,-KF_C(15.25),KF_C(15.25),
                            -KF_C(30.5),-KF_C(30.5),-KF_C(30.5),-KF_C(30.5),-KF_C(30.5),KF_C(30.5),KF_C(30.5),KF_C(30.5),KF_C(30.5),KF_C(30.5)};
        const kf_real ly[21]={-KF_C(40.5),-KF_C(40.5),-KF_C(53.28125),-KF_C(53.28125),-KF_C(40.5),-KF_C(40.5),KF_C(40.5),KF_C(40.5),KF_C(40.5),KF_C(40.5),KF_C(40.5),
                            -27,-KF_C(13.5),0,KF_C(13.5),27,-27,-KF_C(13.5),0,KF_C(13.5),27};
        kf_real c=ah_trig(a,1), b=ah_trig(a,0);
        kf_real px=x+KF_C(.275)*(lx[i]*c-ly[i]*b),py=y+KF_C(.275)*(lx[i]*b+ly[i]*c);
#endif
        if (ah_test(p,px,py)) return 1;
    }
    return 0;
}
AH_FN int ah_separate(ah_state *s,ah_pose *p) {
    const kf_real v=KF_C(.7071067811865475244);
    const kf_real dx[8]={1,-1,0,0,v,v,-v,-v},dy[8]={0,0,1,-1,v,-v,v,-v};
    for(int ring=1;ring<=5;++ring) for(int j=0;j<8;++j) {
        kf_real x=p->x+ring*KF_C(.2)*dx[j], y=p->y+ring*KF_C(.2)*dy[j];
        if (!ah_blocked(s,x,y,p->a,0,21)) { p->x=x;p->y=y;return 1; }
    }
    return 0;
}
AH_FN void ah_step(ah_state *s,ah_pose *p,int m,int exact) {
    kf_real speed=m<3?-KF_C(2.5):m>=6?4:0;
    int turn=m%3-1, d=40*turn;
    if (!speed && !d) return;
    if (exact && ah_blocked(s,p->x,p->y,p->a,0,21)) ah_separate(s,p);
#ifdef AH_LATTICE
    kf_real l=ah_arc[m%3][0],f=ah_arc[m%3][1];
#else
    kf_real l=0,f=0;
    for(int j=1;j<=5;++j){int a=ah_wrap(8*turn*j);l+=ah_trig(a,0)/5;f+=ah_trig(a,1)/5;}
#endif
    kf_real sn=ah_trig(p->a,0),c=ah_trig(p->a,1);
    kf_real dx=speed*(sn*f+c*l),dy=speed*(sn*l-c*f);
    int na=ah_wrap(p->a+d),blocked=0;
    kf_real nx=p->x+dx,ny=p->y+dy;
    if (!ah_blocked(s,nx,ny,na,0,21)) {p->x=nx;p->y=ny;p->a=na;}
    else if (!exact) {
        if (!ah_blocked(s,p->x,p->y,na,0,21)) p->a=na;
        else blocked=1;
        if (!ah_blocked(s,nx,ny,p->a,0,21)) {p->x=nx;p->y=ny;}
        else {
            int bx=ah_blocked(s,nx,p->y,p->a,0,21),by=ah_blocked(s,p->x,ny,p->a,0,21);
            if (bx!=by) {if (bx) p->y+=KF_C(.8)*dy; else p->x+=KF_C(.8)*dx;}
            else blocked=1;
        }
    } else {
        int axis=0;
        for(int i=0;i<5;++i) {
            int old=p->a;
            p->a=ah_wrap(old+d/5);
            if (ah_blocked(s,p->x,p->y,p->a,0,21) && !ah_separate(s,p)) {p->a=old;blocked=1;}
            kf_real vx=speed*ah_trig(p->a,0)/5, vy=-speed*ah_trig(p->a,1)/5;
            if (!speed || !ah_blocked(s,p->x+vx,p->y+vy,p->a,speed>0?0:6,speed>0?6:11)) {
                p->x+=vx;p->y+=vy;continue;
            }
            int bx=kf_abs(vx)>KF_C(5e-8) && ah_blocked(s,p->x+vx,p->y,p->a,0,21);
            int by=kf_abs(vy)>KF_C(5e-8) && ah_blocked(s,p->x,p->y+vy,p->a,0,21);
            if (bx==by || kf_abs(bx?vy:vx)<KF_C(5e-8)) {blocked=1;continue;}
            kf_real keep=kf_clamp(1-KF_C(.3)*kf_abs((bx?vx:vy)*5/speed),KF_C(.70),KF_C(.96));
            if(bx){p->y+=vy*keep;axis=2;}else{p->x+=vx*keep;axis=1;}
        }
        if(axis){
            int tangent=axis==1?360:0, da=ah_diff(tangent,p->a), db=ah_diff(ah_wrap(tangent+720),p->a);
            int aligned=ah_wrap(p->a+(int)kf_clamp(kf_abs((kf_real)da)<=kf_abs((kf_real)db)?da:db,-8,8));
            if(!ah_blocked(s,p->x,p->y,aligned,0,21)) p->a=aligned;
        }
    }
    if(d && !blocked) p->a=ah_wrap(((p->a+20)/40)*40);
}
AH_FN ah_bullet ah_fire(ah_pose p,int owner) {
    kf_real sx=ah_trig(p.a,0),sy=-ah_trig(p.a,1);
    ah_bullet b={p.x+sx*AH_MUZZLE,p.y+sy*AH_MUZZLE,sx*KF_C(4.5)/7,sy*KF_C(4.5)/7,owner,0,0};
    return b;
}
AH_FN void ah_advance(ah_state *s,ah_bullet *b) {
    ah_patch p=ah_patch_at(s,b->x,b->y);
    /* Seven substeps cannot reach a second grid line. If the whole
     * flight misses the incident arms, retain the seven rounded additions. */
    kf_real rx=7*kf_abs(b->vx)+KF_C(1e-8),ry=7*kf_abs(b->vy)+KF_C(1e-8);
    int far_x=b->x<p.xl-rx || b->x>p.xh+rx, far_y=b->y<p.yl-ry || b->y>p.yh+ry;
    if(!*p.centre || (far_x && (far_y || !p.centre[b->x>p.xh?23:-23])) ||
       (far_y && !p.centre[b->y>p.yh?1:-1])){
        for(int j=0;j<7;++j){b->x+=b->vx;b->y+=b->vy;}
        ++b->age;
        return;
    }
    for (int j=0;j<7;++j) {
        kf_real x=b->x,y=b->y,vx=b->vx,vy=b->vy;
        if (*p.centre && ah_test(p,x+vx,y+vy)) {
            int ix=ah_test(p,x-vx,y+vy),iy=ah_test(p,x+vx,y-vy);
            if(iy || !ix) b->vx=-vx;
            if(ix || !iy) b->vy=-vy;
            b->bounced=1;
        }
        b->x+=b->vx; b->y+=b->vy;
    }
    ++b->age;
}
AH_FN kf_real ah_clearance(ah_pose p,kf_real x,kf_real y) {
    kf_real dx=x-p.x,dy=y-p.y,c=ah_trig(p.a,1),sn=ah_trig(p.a,0);
    kf_real lat=kf_abs(dx*c+dy*sn),along=dx*sn-dy*c;
    return kf_min(kf_max(lat-AH_BW,kf_abs(along)-AH_BH),kf_max(kf_max(lat-AH_TUBE,along-AH_TIP),-along));
}

AH_FN int ah_visible(ah_state *s,ah_pose p,ah_pose q,kf_real distance) {
    if(ah_cell(s,p.x,p.y)==ah_cell(s,q.x,q.y)) return 1;
    int n=(int)kf_ceil(distance/2);
    kf_real dx=(q.x-p.x)/n,dy=(q.y-p.y)/n;
    for(int j=1;j<n;++j) if(ah_wall(s,p.x+j*dx,p.y+j*dy)) return 0;
    return 1;
}
AH_FN void ah_route(ah_state *s,ah_xy goal) {
    s->target=ah_cell(s,goal.x,goal.y);
    for(int i=0;i<s->w*s->h;++i) s->dist[i]=300;
    int queue[120], count=1;
    queue[0]=s->target;s->dist[s->target]=0;
    for(int i=0;i<count;++i) {
        int c=queue[i];
        for(int d=0;d<4;++d) if(s->links[c]&(1<<d)) {
            int j=ah_neighbour(s,c,d);
            if(s->dist[j]==300){ s->dist[j]=s->dist[c]+1;queue[count++]=j; }
        }
    }
}
AH_FN ah_xy ah_waypoint(ah_state *s,ah_pose p,ah_xy goal) {
    int id=ah_cell(s,p.x,p.y);
    ah_xy result=goal;
    if (id==s->target) return result;
    kf_real best=KF_FAR_SCORE,x=(id%s->w)*50+25,y=(id/s->w)*50+25;
    for(int d=0;d<4;++d) if(s->links[id]&(1<<d)) {
        int j=ah_neighbour(s,id,d);
        if(s->dist[j]>=s->dist[id]) continue;
        kf_real tx=(j%s->w)*50+25,ty=(j/s->w)*50+25;
        kf_real lateral=tx==x ? kf_abs(p.x-x) : kf_abs(p.y-y),depth=lateral>12?13:40;
        kf_real wx=x+(tx-x)*depth/50,wy=y+(ty-y)*depth/50;
        kf_real cost=ah_len(wx-p.x,wy-p.y)+KF_C(.09)*ah_len(goal.x-tx,goal.y-ty);
        if(cost<best){best=cost;result=ah_point(wx,wy);}
    }
    return result;
}
AH_FN int ah_pursuit(ah_pose p,ah_pose target) {
    kf_real x=target.x-p.x,y=target.y-p.y,d2=x*x+y*y;
    int delta=ah_diff(ah_bearing(x,y),p.a), button=kf_abs((kf_real)delta)<=20?1:1+ah_sign(delta);
    if(d2<22*22 && kf_abs((kf_real)delta)<240) return button;
    if(d2<32*32 || kf_abs((kf_real)delta)>300) return 3+button;
    return 6+button;
}
AH_FN void ah_predict(ah_state *s) {
    int throttle=s->motion/3,tr=s->motion%3-1;
    for(int v=AH_FIRST;v<5;v+=AH_STRIDE) {
        ah_pose p=s->enemy;
        int fixed_move=-1;
        AH_AT(s,prediction,v*93)=p;
        for(int t=1;t<=AH_TARGET;++t) {
            int m=4;
            if(v==1) m=throttle*3+1+(t<=3?tr:0);
            else if(v==2) m=t<=3?s->motion:7;
            else if(v==3) m=t<=2?s->motion:1;
            else if(v==4) m=ah_pursuit(p,s->me);
            if(m!=4 && m!=fixed_move) {
                ah_pose old=p;
                ah_step(s,&p,m,0);
                fixed_move=ah_same_pose(old,p)?m:-1;
            }
            AH_AT(s,prediction,v*93+t)=p;
        }
    }
}
#if AH_WARP
/* The ballot compacts this frame's threats in exactly the insertion order of
 * ah_push: creation-order live bullets followed by the four imagined shots. */
AH_FN void ah_forecast(ah_state *s,int enemy_count,int enemy_fired) {
    if(!AH_FIRST) s->field_size[0]=0;
    int lane=AH_FIRST, real=lane<s->count, v=lane-s->count, launch=0;
    int imagined=v>=0 && v<4 && enemy_count<5 && s->fighting &&
            ah_len(s->enemy.x-s->me.x,s->enemy.y-s->me.y)<175;
    ah_bullet b={}; kf_real likelihood=0;
    if(real) b=s->bullets[lane];
    if(imagined){
        ah_pose p=s->enemy;
        launch=v==3?5:enemy_fired?2:1;
        for(int j=0;j<launch;++j){
            int tr=v;
            if(v==3){
                int d=ah_diff(ah_bearing(s->me.x-p.x,s->me.y-p.y),p.a);
                tr=1+(kf_abs((kf_real)d)>20?ah_sign(d):0);
            }
            ah_step(s,&p,s->motion/3*3+tr,0);
        }
        b=ah_fire(p,1-s->seat);
        likelihood=v==s->motion%3?KF_C(.90):v==3?KF_C(.60):KF_C(.56);
    }
    for(int t=1;t<=AH_H;++t){
        int live=(real && b.age<250) || (imagined && t>launch);
        unsigned active=__ballot_sync(0xffffffffu,live);
        if(!lane) s->field_size[t]=__popc(active);
        if(live){
            ah_advance(s,&b);
            ah_threat q={b.x,b.y,real ? (kf_real)(b.bounced?3:b.owner==s->seat?2:1)
                                     : -likelihood/(1+KF_C(.035)*(t-launch))};
            AH_AT(s,field,14*t+__popc(active & ((1u<<lane)-1)))=q;
        }
    }
    AH_SYNC();
}
#else
AH_FN void ah_push(ah_state *s,int t,ah_bullet b,kf_real weight) {
    ah_threat threat={b.x,b.y,weight};
    int i=s->field_size[t]++;
    AH_AT(s,field,14*t+i)=threat;
}
/* Positive weights encode the two immunity masks. This shares the same real
 * trajectories between forecast and escapePaths. Negative weights are imagined. */
AH_FN void ah_forecast(ah_state *s,int enemy_count,int enemy_fired) {
    for(int t=0;t<=AH_H;++t) s->field_size[t]=0;
    for(int j=0;j<s->count;++j) {
        ah_bullet b=s->bullets[j];
        for(int t=1;t<=AH_H && b.age<250;++t){
            ah_advance(s,&b);
            ah_push(s,t,b,b.bounced?3:b.owner==s->seat?2:1);
        }
    }
    kf_real range=ah_len(s->enemy.x-s->me.x,s->enemy.y-s->me.y);
    if(enemy_count>=5 || !s->fighting || range>=175) return;
    int throttle=s->motion/3;
    for(int v=0;v<4;++v) {
        ah_pose p=s->enemy;
        int launch=v==3?5:enemy_fired?2:1;
        for(int j=0;j<launch;++j){
            int tr=v;
            if(v==3) {
                int d=ah_diff(ah_bearing(s->me.x-p.x,s->me.y-p.y),p.a);
                tr=1+(kf_abs((kf_real)d)>20?ah_sign(d):0);
            }
            ah_step(s,&p,throttle*3+tr,0);
        }
        ah_bullet b=ah_fire(p,1-s->seat);
        kf_real weight=v==s->motion%3?KF_C(.90):v==3?KF_C(.60):KF_C(.56);
        for(int t=launch+1;t<=AH_H;++t){
            ah_advance(s,&b);
            ah_push(s,t,b,-weight/(1+KF_C(.035)*(t-launch)));
        }
    }
}
#endif
AH_FN void ah_escape_paths(ah_state *s) {
    const int follow[5]={1,4,7,6,8};
    for(int e=AH_FIRST;e<45;e+=AH_STRIDE) {
        int m=e/5,next=follow[e%5];
        ah_pose p=s->enemy;
        int fixed_move=-1;
        s->covered[e]=255;
        for(int t=1;t<=AH_ESC_T;++t){
            int move=next>=6 && next!=7 ? (t<=2?m:t<=7?next:7) : (t<=5?m:next);
            if(move!=fixed_move){
                ah_pose old=p;
                ah_step(s,&p,move,0);
                fixed_move=ah_same_pose(p,old)?move:-1;
            }
            AH_AT(s,escape,25*e+t)=p;
            for(int k=0;k<s->field_size[t];++k) {
                ah_threat b=AH_AT(s,field,14*t+k);
                if(b.w<2 || kf_abs(b.x-p.x)>16 || kf_abs(b.y-p.y)>16) continue;
                if(ah_clearance(p,b.x,b.y)<=0){s->covered[e]=t;break;}
            }
            if(s->covered[e]!=255) break;
        }
    }
}
typedef struct { kf_real score,direct,rapid; int self_return; } ah_estimate;
AH_FN ah_estimate ah_assess(ah_state *s,ah_pose p,int delay,int root,int escapes) {
    ah_bullet b=ah_fire(p,0);
    kf_real best[5]={0,0,0,0,0},coverage=0;
    unsigned long long caught=0;
    int direct=0,rapid=0,self_return=9999;
    if(root>=0) s->shots[root].bounce=9999;
    for(int t=1;t<=AH_RAY;++t) {
        ah_advance(s,&b);
        if(root>=0 && t+1<=AH_H && b.bounced){
            AH_AT(s,returns,root*29+t+1)=ah_point(b.x,b.y);
            if(s->shots[root].bounce>t+1) s->shots[root].bounce=t+1;
        }
        if(b.bounced && t<self_return && kf_abs(b.x-p.x)<16 && kf_abs(b.y-p.y)<16 &&
           ah_clearance(p,b.x,b.y)<1) self_return=t;
        int future=t+delay<AH_TARGET?t+delay:AH_TARGET;
        if(escapes && future<=AH_ESC_T){
            for(int j=0;j<AH_ESC;++j) {
                unsigned long long bit=1ull<<j;
                if((caught&bit) || future>=s->covered[j]) continue;
                ah_pose q=AH_AT(s,escape,j*25+future);
                if(kf_abs(b.x-q.x)>16 || kf_abs(b.y-q.y)>16 || ah_clearance(q,b.x,b.y)>0) continue;
                caught|=bit;coverage+=1/(1+KF_C(.026)*future);
                direct+=!b.bounced && future<=13;rapid+=!b.bounced && future<=7;
            }
        }
        for(int j=0;j<5;++j){
            ah_pose q=AH_AT(s,prediction,j*93+future);
            if(kf_abs(q.x-b.x)>24 || kf_abs(q.y-b.y)>24) continue;
            kf_real gap=ah_clearance(q,b.x,b.y);
            if(gap>=8) continue;
            kf_real quality=gap<=0?KF_C(.86)+KF_C(.14)*kf_min(1,-gap/3):KF_C(.52)*(1-gap/8);
            kf_real value=quality/(1+KF_C(.032)*(t+delay)+KF_C(.00040)*t*t);
            if(value>best[j]) best[j]=value;
        }
    }
    const kf_real weights[2][5]={{KF_C(.47),KF_C(.13),KF_C(.18),KF_C(.13),KF_C(.09)},{KF_C(.17),KF_C(.40),KF_C(.20),KF_C(.13),KF_C(.10)}};
    kf_real score=0;
    for(int j=0;j<5;++j) score+=weights[s->motion/3!=1][j]*best[j];
    if(escapes){
        kf_real frac=coverage/AH_ESC;
        score=KF_C(.77)*score+KF_C(.23)*frac+KF_C(.38)*frac*frac;
    }
    ah_estimate e={score,escapes?(kf_real)direct/AH_ESC:0,escapes?(kf_real)rapid/AH_ESC:0,self_return};
    return e;
}
AH_FN ah_xy ah_danger(ah_state *s,ah_pose p,int t) {
    kf_real real=0,hyp=0;
    for(int k=0;k<s->field_size[t];++k) {
        ah_threat b=AH_AT(s,field,t*14+k);
        if(b.w==2 || kf_abs(b.x-p.x)>24 || kf_abs(b.y-p.y)>24) continue;
        kf_real gap=ah_clearance(p,b.x,b.y);
        if(gap>=7) continue;
        if(b.w>0) real=kf_max(real,gap<=0?480+kf_min(4,-gap):gap<KF_C(1.2)?20*(KF_C(1.2)-gap)+3:(7-gap)*KF_C(.55));
        else hyp=kf_max(hyp,-b.w*(gap<=0?32+kf_min(4,-gap):(7-gap)*KF_C(1.5)));
    }
    return ah_point(real,hyp);
}
AH_FN ah_xy ah_cover(ah_state *s) {
    int list[13],count=1;
    list[0]=ah_cell(s,s->me.x,s->me.y);
    for(int pass=0;pass<2;++pass){
        int end=count;
        for(int i=pass==0?0:1;i<end;++i) for(int d=0;d<4;++d) if(s->links[list[i]]&(1<<d)){
            int j=ah_neighbour(s,list[i],d), seen=0;
            for(int k=0;k<count;++k) seen|=list[k]==j;
            if(!seen) list[count++]=j;
        }
    }
    kf_real best=-KF_FAR_SCORE;
    ah_xy goal=ah_point(s->me.x,s->me.y);
    for(int i=0;i<count;++i){
        int id=list[i];
        kf_real x=(id%s->w)*50+25,y=(id/s->w)*50+25,dx=x-s->enemy.x,dy=y-s->enemy.y;
        kf_real d=ah_len(dx,dy),cover=0;
        for(int n=3;n<d;n+=2) if(ah_wall(s,s->enemy.x+dx*n/d,s->enemy.y+dy*n/d)){cover=38;break;}
        int exits=0;
        for(int j=0;j<4;++j) exits+=(s->links[id]>>j)&1;
        kf_real v=cover+KF_C(.36)*kf_min(d,125)-KF_C(.29)*ah_len(x-s->me.x,y-s->me.y)+KF_C(1.3)*exits;
        if(v>best){best=v;goal=ah_point(x,y);}
    }
    return goal;
}
AH_FN kf_real ah_race(ah_state *s,ah_pose p,ah_pose enemy,int allowance,int own_ready,int enemy_ready) {
    kf_real dx=enemy.x-p.x,dy=enemy.y-p.y,d=kf_sqrt(dx*dx+dy*dy);
    if(d>=110 || !ah_visible(s,p,enemy,d)) return 0;
    int a=ah_bearing(dx,dy);
    kf_real slack=kf_atan2(AH_BW,kf_max(d,1))*720/AH_PI;
    kf_real mine=own_ready?kf_max(0,kf_abs((kf_real)ah_diff(a,p.a))-slack)/40:22;
    kf_real theirs=enemy_ready?kf_max(0,kf_abs((kf_real)ah_diff(ah_wrap(a+720),enemy.a))-slack-allowance)/40:22;
    kf_real flight=kf_max(1,(d-AH_MUZZLE-AH_BW)/KF_C(4.5)),near=kf_clamp((110-d)/65,0,1);
    kf_real window=1/(1+KF_C(.11)*flight);
    kf_real attack=own_ready?32*window/(1+KF_C(.34)*mine):0,danger=enemy_ready?39*window/(1+KF_C(.28)*theirs):0;
    kf_real advantage=kf_clamp((theirs-mine)/5,-1,1);
    kf_real overlap=enemy_ready?kf_max(0,31-d)*(KF_C(.35)+KF_C(.40)*(1-advantage)):0;
    return near*(attack-danger+17*advantage*window-overlap);
}

AH_FN ah_node ah_choice(ah_state *s,ah_xy goal,int aim_a,kf_real aim,int own,int enemy_count,ah_memory *mem) {
    kf_real range=ah_len(s->enemy.x-s->me.x,s->enemy.y-s->me.y);
    kf_real force=s->fighting?kf_clamp((aim-KF_C(.08))*KF_C(2.6),0,1):0;
    kf_real approach=s->fighting?kf_clamp((range-22)/48,KF_C(.30),1):0;
    int duel=s->fighting && range<145,direct=duel && ah_visible(s,s->me,s->enemy,range);
    kf_real static_aim=direct?force*kf_clamp((range-40)/90,KF_C(.12),1):force;
    ah_node start={0};
    start.p=s->me; start.hunter=s->enemy; start.root=-1;
    if(!AH_FIRST) AH_AT(s,beam,0)=start;
    AH_SYNC();
    int width=1,time=0;
    const int lengths[2][6]={{3,5,5,5,5,5},{1,3,4,5,7,8}};
    for(int stage=0;stage<6;++stage){
        int duration=lengths[duel][stage],end=time+duration,count=width*9;
#if AH_WARP
        if(AH_FIRST<width){
            ah_pose p=AH_AT(s,beam,AH_FIRST).p;
            ah_xy wp=ah_waypoint(s,p,goal);
            s->hot->waypoint[AH_FIRST]=wp;
            s->hot->desired[AH_FIRST]=ah_bearing(wp.x-p.x,wp.y-p.y);
            s->hot->navigation[AH_FIRST]=s->dist[ah_cell(s,p.x,p.y)]>0 || !force;
            s->hot->initial[AH_FIRST]=ah_len(p.x-wp.x,p.y-wp.y);
        }
        AH_SYNC();
        for(int candidate=AH_FIRST;candidate<count;candidate+=32){
            int i=candidate/9,m=candidate%9;
            ah_node parent=AH_AT(s,beam,i);
            ah_xy wp=s->hot->waypoint[i];
            int desired=s->hot->desired[i],nav=s->hot->navigation[i];
            kf_real x0=parent.p.x,y0=parent.p.y,initial=s->hot->initial[i];
#else
        for(int i=0;i<width;++i){
            ah_node parent=AH_AT(s,beam,i);
            ah_xy wp=ah_waypoint(s,parent.p,goal);
            int desired=ah_bearing(wp.x-parent.p.x,wp.y-parent.p.y);
            int nav=s->dist[ah_cell(s,parent.p.x,parent.p.y)]>0 || !force;
            kf_real x0=parent.p.x,y0=parent.p.y,initial=ah_len(x0-wp.x,y0-wp.y);
            for(int m=0;m<9;++m){
                int candidate=i*9+m;
#endif
            ah_node q=parent;
            q.root=time==0?m:parent.root;
            ah_shot info=s->shots[q.root];
            int fixed=0;
            for(int j=1;j<=duration;++j){
                int t=time+j;
                if(t==1) q.p=s->roots[m];
                else if(!fixed){
                    ah_pose old=q.p;
                    ah_step(s,&q.p,m,0);
                    fixed=ah_same_pose(q.p,old);
                }
                if(duel && t<=13) ah_step(s,&q.hunter,ah_pursuit(q.hunter,q.p),0);
                ah_xy risk=ah_danger(s,q.p,t);
                kf_real discount=1/(1+KF_C(.055)*t);
                q.real=kf_max(q.real,risk.x*discount);
                q.hyp=kf_max(q.hyp,risk.y*discount);
                q.exposure+=discount*(kf_min(risk.x,12)*KF_C(.065)+risk.y*KF_C(.021));
                if(info.reward && t>=info.bounce){
                    ah_xy b=AH_AT(s,returns,29*q.root+t);
                    if(kf_abs(q.p.x-b.x)<22 && kf_abs(q.p.y-b.y)<22){
                        kf_real gap=ah_clearance(q.p,b.x,b.y);
                        q.return_risk=kf_max(q.return_risk,(gap<=0?220:kf_max(0,4-gap)*3)*discount);
                    }
                }
            }
            if(!time) q.first_changed=mem->last_move==m?0:KF_C(.18);
            kf_real progress=initial-ah_len(q.p.x-wp.x,q.p.y-wp.y);
            q.travel+=progress*(nav?KF_C(.52):KF_C(.34))*approach/(1+KF_C(.055)*time);
            kf_real reward=info.reward-q.return_risk;
            q.fire=reward>0;
            kf_real heading=kf_abs((kf_real)ah_diff(q.p.a,desired))/40;
            kf_real aim_error=kf_abs((kf_real)ah_diff(q.p.a,aim_a))/40;
            q.aim_cost+=static_aim*aim_error*KF_C(.24)/(1+KF_C(.07)*time);
            kf_real alignment=approach*(nav?KF_C(1.05):KF_C(.58))*kf_min(heading,18-heading*KF_C(.48));
            if(mem->roaming) alignment*=KF_C(.6);
            if(direct) alignment*=KF_C(.4);
            kf_real standoff=s->fighting?kf_max(0,32-ah_len(q.p.x-s->enemy.x,q.p.y-s->enemy.y))*KF_C(.46):0;
            if(duel && end<=13){
                int ready=own+q.fire<5;
                kf_real hunt=ah_race(s,q.p,q.hunter,0,ready,enemy_count<5);
                kf_real hold=ah_race(s,q.p,s->enemy,40*end,ready,enemy_count<5);
                kf_real race=KF_C(.75)*kf_min(hunt,hold)+KF_C(.25)*kf_max(hunt,hold);
                if(race<0 && q.fire && end>=8) race*=1-KF_C(.85)*info.rapid*info.rapid;
                q.exchange+=(kf_real)duration/(4+end)*race;
                q.worst_race=kf_min(q.worst_race,race/(1+KF_C(.045)*end));
            }
            kf_real score=q.travel-q.real-q.hyp-q.exposure+kf_max(0,reward)
                -alignment-static_aim*aim_error*KF_C(1.8)-q.aim_cost-standoff-q.first_changed
                +q.exchange+KF_C(.65)*q.worst_race;
            if(s->fighting && mem->still>12) score+=KF_C(.10)*kf_min(ah_len(q.p.x-s->me.x,q.p.y-s->me.y),30);
            if(!s->fighting) score-=KF_C(.006)*ah_len(q.p.x-s->me.x,q.p.y-s->me.y);
            score-=KF_C(.002)*(m%3==1?0:40)/40+KF_C(.00002)*end;
            q.rank=score;
            if(end<AH_H){
                int look=AH_H-end<5?AH_H-end:5;
                kf_real u=(q.p.x-x0)/duration,v=(q.p.y-y0)/duration;
                ah_pose coast=q.p;
                for(int t=1;t<=look;++t) if(t==2 || t==look){
                    kf_real x=q.p.x+u*t,y=q.p.y+v*t;
                    if(!ah_blocked(s,x,y,q.p.a,0,21)){coast.x=x;coast.y=y;}
                    ah_xy risk=ah_danger(s,coast,end+t);
                    q.rank=kf_min(q.rank,score-(KF_C(.13)*risk.x+KF_C(.12)*risk.y)/(1+KF_C(.08)*end));
                }
            }
            AH_AT(s,ranks,candidate)=q.rank;
            AH_AT(s,candidates,candidate)=q;
#if !AH_WARP
            }
#endif
        }
        /* Strict maximum in insertion order reproduces the stable JS sort.
         * Remove all duplicates of the accepted node before taking the next. */
        AH_SYNC();
        unsigned long long removed=0;
        int spacing=duel && !time?2:5,angle_spacing=duel && !time?20:65;
        width=0;
        while(width<AH_WIDTH){
            int best=-1; kf_real rank=-KF_FAR_SCORE;
            for(int i=AH_FIRST;i<count;i+=AH_STRIDE) if(!(removed&(1ull<<i)) && AH_AT(s,ranks,i)>rank){
                rank=AH_AT(s,ranks,i);best=i;
            }
#if AH_WARP
            // XOR all-reduce. A tie selects the serial insertion index.
            for(int d=16;d;d>>=1){
                int j=__shfl_xor_sync(0xffffffffu,best,d);
                kf_real r=__shfl_xor_sync(0xffffffffu,rank,d);
                if(j>=0 && (r>rank || (r==rank && (best<0 || j<best)))) {rank=r;best=j;}
            }
#endif
            if(best<0) break;
            ah_node accepted=AH_AT(s,candidates,best);
            if(!AH_FIRST) AH_AT(s,beam,width)=accepted;
            ++width;
            if(end==AH_H) return accepted;
            for(int base=0;base<count;base+=AH_STRIDE){
                int i=base+AH_FIRST,duplicate=0;
                if(i<count && !(removed&(1ull<<i))){
                    const ah_node *q=&AH_AT(s,candidates,i);
                    duplicate=q->fire==accepted.fire && kf_abs(q->p.x-accepted.p.x)<spacing &&
                        kf_abs(q->p.y-accepted.p.y)<spacing &&
                        kf_abs((kf_real)ah_diff(q->p.a,accepted.p.a))<angle_spacing;
                }
#if AH_WARP
                removed|=(unsigned long long)__ballot_sync(0xffffffffu,duplicate)<<base;
#else
                if(duplicate) removed|=1ull<<i;
#endif
            }
        }
        AH_SYNC();
        time=end;
    }
    return AH_AT(s,beam,0);
}

AH_FN unsigned int ah_random_bits(ah_memory *m) {
    unsigned int v=m->rng;
    v^=v<<13;v^=v>>17;v^=v<<5;
    m->rng=v;
    return v;
}
AH_FN void ah_reset(ah_memory *m,unsigned int seed,int round,int seat) {
    ah_memory fresh={0};
    fresh.initialized=1;fresh.round=round; fresh.last_shot=-1000;fresh.last_move=4;fresh.last_aim=-1;
    fresh.rng=seed^(((unsigned int)round+1u)*0x9e3779b9u)^(unsigned int)seat;
    if(!fresh.rng) fresh.rng=1;
    *m=fresh;
}
/* The audit vector is optional in live play. It represents decision memory
 * immediately after bullet tracking and before generating the root moves. */
AH_FN void ah_snapshot(const ah_memory *m,int motion,double *v) {
    v[0]=m->fired; v[1]=m->last_shot; v[2]=m->last_move; v[3]=m->last_aim;
    v[4]=m->has_origin; v[5]=m->origin.x; v[6]=m->origin.y; v[7]=m->still;
    v[8]=m->roaming; v[9]=m->roam_goal.x; v[10]=m->roam_goal.y; v[11]=m->rng; v[12]=motion;
}
AH_FN void ah_restore(ah_memory *m,const double *v) {
    m->fired=(int)v[0];m->last_shot=(int)v[1];m->last_move=(int)v[2];m->last_aim=(int)v[3];
    m->has_origin=(int)v[4];m->origin.x=v[5];m->origin.y=v[6];m->still=(int)v[7];
    m->roaming=(int)v[8];m->roam_goal.x=v[9];m->roam_goal.y=v[10];m->rng=(unsigned int)v[11];
}
AH_FN int kf_heur_astra_act(ah_state *s,ah_memory *m) {
    int own=0,near_expiry=0,enemy_fired=0;
    for(int j=0;j<s->count;++j) {
        ah_bullet b=s->bullets[j];
        if(b.owner==s->seat){++own;near_expiry|=b.age>=238;}
        else enemy_fired|=b.age==0;
    }
    int enemy_count=s->count-own,can_fire=s->fighting && !m->fired && own<5;
    kf_real range=ah_len(s->me.x-s->enemy.x,s->me.y-s->enemy.y);
    for(int i=AH_FIRST;i<9;i+=AH_STRIDE){s->roots[i]=s->me;ah_step(s,&s->roots[i],i,1);}
    if(s->fighting) ah_predict(s);
    ah_forecast(s,enemy_count,enemy_fired);
    AH_SYNC();
    int aim_a=s->me.a;
    kf_real aim=0;
    if(s->fighting) {
        int focus=range<80 && ah_visible(s,s->me,s->enemy,range);
        int direct=ah_bearing(s->enemy.x-s->me.x,s->enemy.y-s->me.y);
        for(int i=AH_FIRST;i<37;i+=AH_STRIDE){
            int a=i==36?s->me.a:i*40;
            if(i==36 && s->me.a%40==0) continue;
            if(focus && kf_abs((kf_real)ah_diff(a,direct))>200 && a!=m->last_aim && a!=s->me.a) continue;
            int delay=1+(int)kf_ceil(kf_abs((kf_real)ah_diff(a,s->me.a))/40);
            ah_pose p=s->me;p.a=a;
            ah_estimate shot=ah_assess(s,p,delay,-1,0);
            kf_real utility=shot.score/(1+KF_C(.030)*(delay-1));
            if(shot.self_return<7) utility*=KF_C(.18); else if(shot.self_return<15) utility*=KF_C(.72);
            if(m->last_aim>=0 && kf_abs((kf_real)ah_diff(a,m->last_aim))<=20) utility*=KF_C(1.04);
            if(utility>aim){aim=utility;aim_a=a;}
        }
    }
#if AH_WARP
    // Bearing 36 is the extra unsnapped heading. Zero utility retains me.a.
    int order=aim==0 ? -1 : aim_a%40==0 ? aim_a/40 : 36;
    for(int d=16;d;d>>=1){
        kf_real v=__shfl_xor_sync(0xffffffffu,aim,d);
        int j=__shfl_xor_sync(0xffffffffu,order,d);
        if(v>aim || (v==aim && j<order)){aim=v;order=j;}
    }
    aim_a=(order<0 || order==36)?s->me.a:40*order;
#endif
    int escapes=can_fire && range<145;
    if(escapes) ah_escape_paths(s);
    AH_SYNC();
    for(int i=AH_FIRST;i<9;i+=AH_STRIDE){
        s->shots[i].reward=s->shots[i].rapid=0;s->shots[i].bounce=9999;
        if(!can_fire) continue;
        /* Blocked roots can have identical release poses. Their forecasts,
         * kill scores and return hazards are identical for this decision. */
        int same=0;
        while(same<i && !ah_same_pose(s->roots[same],s->roots[i])) ++same;
        if(same<i){
#if !AH_WARP
            s->shots[i]=s->shots[same];
            if(s->shots[i].reward) for(int t=s->shots[i].bounce;t<=AH_H;++t)
                AH_AT(s,returns,29*i+t)=AH_AT(s,returns,29*same+t);
#endif
            continue;
        }
        ah_estimate q=ah_assess(s,s->roots[i],1,i,escapes);
        int occupied=own-near_expiry;
        int reserve=occupied<3 || (occupied==3?q.direct>=KF_C(.40):q.rapid>=KF_C(.54) || q.direct>=KF_C(.82));
        kf_real spacing=kf_max(0,9-(s->frame-m->last_shot))*KF_C(.026)*(1-q.rapid);
        kf_real threshold=KF_C(.13)+KF_C(.055)*occupied+spacing,value=q.score+KF_C(.30)*q.direct+KF_C(.60)*q.rapid*q.rapid;
        kf_real reward=reserve && value>threshold?2+31*(value-threshold)+60*kf_pow(q.rapid,3):0;
        if(q.self_return<=4 && q.rapid<KF_C(.7)) reward=0;
        s->shots[i].reward=reward;s->shots[i].rapid=q.rapid;
    }
    AH_SYNC();
#if AH_WARP
    if(can_fire && AH_FIRST<9){
        int i=AH_FIRST, same=0;
        while(same<i && !ah_same_pose(s->roots[same],s->roots[i])) ++same;
        if(same<i){
            s->shots[i]=s->shots[same];
            if(s->shots[i].reward) for(int t=s->shots[i].bounce;t<=AH_H;++t)
                AH_AT(s,returns,29*i+t)=AH_AT(s,returns,29*same+t);
        }
    }
    AH_SYNC();
#endif
    ah_xy goal={0,0};
    if(!AH_FIRST){
        if(!m->has_origin || ah_len(s->me.x-(kf_real)m->origin.x,s->me.y-(kf_real)m->origin.y)>24) {
            m->origin.x=s->me.x;m->origin.y=s->me.y;m->has_origin=1;m->still=0;
        } else ++m->still;
        if(s->fighting && m->still>52 && aim<KF_C(.36) && !m->roaming){
            int cell=ah_cell(s,s->me.x,s->me.y),neighbours[4],n=0;
            for(int d=0;d<4;++d) if(s->links[cell]&(1<<d)) neighbours[n++]=ah_neighbour(s,cell,d);
            if(n){
                /* Exactly floor((bits / 2^32) * n), including bits=UINT32_MAX. */
                int pick=(int)(((unsigned long long)ah_random_bits(m)*(unsigned int)n)>>32);
                int j=neighbours[pick];
                m->roam_goal.x=(j%s->w)*50+25;m->roam_goal.y=(j/s->w)*50+25;
                m->roaming=19;m->still=0;
            }
        }
        if(m->roaming && (aim>KF_C(.42) || ah_len(s->me.x-(kf_real)m->roam_goal.x,s->me.y-(kf_real)m->roam_goal.y)<9)) m->roaming=0;
        int reload=s->fighting && own==5 && enemy_count<5 && range<130 && !near_expiry;
        goal=reload?ah_cover(s):s->fighting?(m->roaming?ah_point((kf_real)m->roam_goal.x,(kf_real)m->roam_goal.y):ah_point(s->enemy.x,s->enemy.y)):
                                                   ah_point(s->me.x,s->me.y);
        if(reload) aim*=KF_C(.25);
        ah_route(s,goal);
    }
#if AH_WARP
    goal.x=__shfl_sync(0xffffffffu,goal.x,0);goal.y=__shfl_sync(0xffffffffu,goal.y,0);
    aim=__shfl_sync(0xffffffffu,aim,0);
#endif
    AH_SYNC();
    ah_node choice=ah_choice(s,goal,aim_a,aim,own,enemy_count,m);
    if(AH_FIRST) return 2*choice.root+choice.fire;
    if(s->diagnostics){
        double *v=s->diagnostics;
        v[0]=aim_a;v[1]=aim;v[2]=goal.x;v[3]=goal.y;v[4]=choice.rank;
        for(int i=0;i<9;++i){v[5+2*i]=s->shots[i].reward;v[6+2*i]=s->shots[i].rapid;}
    }
    m->fired=choice.fire;if(choice.fire) m->last_shot=s->frame;
    m->last_move=choice.root;m->last_aim=aim_a;
    if(m->roaming) --m->roaming;
    return 2*choice.root+choice.fire;
}
#endif
