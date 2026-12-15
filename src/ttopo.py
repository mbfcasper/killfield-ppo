"""Contract 3 maze geometry and per-seat features, shared by host, CUDA and WASM.

The cache is scoped to a MazeBank's lifetime, outside checkpoints. The first
v3 FeatureState prepares it before a rollout or CUDA graph capture.
"""
from weakref import WeakKeyDictionary

import torch

import tobs as O


_tables = WeakKeyDictionary()

# Each row stores six bytes: nearest junction, component size, dead ends,
# first and second mouth (255 if absent), and reachable count. Directional
# edge masks use two 64-bit words per compass direction for the whole maze.
HELPERS = r"""
enum { TOPO_N=KF_MAX_W*KF_MAX_H, TOPO_STRIDE=6, NO_MOUTH=255 };
typedef unsigned long long TopoWord;
typedef struct { TopoWord lo, hi; } TopoSet;

KF_INLINE TopoSet topo_bit(int cell) {
    TopoWord bit=1ull<<(cell%64);
    TopoSet result={cell<64 ? bit : 0, cell<64 ? 0 : bit};
    return result;
}

KF_INLINE int topo_neighbor(int cell,int dir) {
    const int step[4]={-1,KF_MAX_H,1,-KF_MAX_H}; /* N,E,S,W */
    return cell+step[dir];
}

KF_INLINE TopoSet topo_expand(TopoSet s,const TopoWord *edges) {
    /* Source masks encode walls and padding, including the ends of columns. */
    TopoWord nl=s.lo&edges[0], nh=s.hi&edges[1], el=s.lo&edges[2], eh=s.hi&edges[3];
    TopoWord sl=s.lo&edges[4], sh=s.hi&edges[5], wl=s.lo&edges[6], wh=s.hi&edges[7];
    TopoSet out={(nl>>1)|(nh<<63)|(el<<KF_MAX_H)|(sl<<1)|(wl>>KF_MAX_H)|(wh<<(64-KF_MAX_H)),
                 (nh>>1)|(eh<<KF_MAX_H)|(el>>(64-KF_MAX_H))|(sh<<1)|(sl>>63)|(wh>>KF_MAX_H)};
    return out;
}

KF_INLINE int topo_pop(TopoWord bits) {
#ifdef __CUDA_ARCH__
    return __popcll(bits);
#else
    return __builtin_popcountll(bits);
#endif
}

KF_INLINE int topo_flood(TopoSet start,TopoSet blocked,const TopoWord *edges) {
    TopoSet seen=start;
    for (;;) {
        TopoSet next=topo_expand(seen,edges);
        next.lo=(next.lo&~blocked.lo)|seen.lo;
        next.hi=(next.hi&~blocked.hi)|seen.hi;
        if (next.lo==seen.lo && next.hi==seen.hi) return topo_pop(seen.lo)+topo_pop(seen.hi);
        seen=next;
    }
}

KF_INLINE void topo_build(const unsigned char *path,unsigned char *table,TopoWord *edges) {
    unsigned char links[TOPO_N],degree[TOPO_N],core[TOPO_N],seen[TOPO_N],queue[TOPO_N];
    int tail=0,alive=0;
    for (int d=0;d<8;d++) edges[d]=0;
    for (int c=0;c<TOPO_N;c++) {
        const unsigned char *dist=path+c*TOPO_N;
        int count=0,mask=0,reachable=0;
        for (int i=0;i<TOPO_N;i++) reachable+=dist[i]!=255;
        for (int d=0;d<4;d++) {
            int nb=topo_neighbor(c,d);
            if (nb>=0 && nb<TOPO_N && dist[nb]==1) {
                edges[2*d+c/64]|=1ull<<(c%64);
                mask|=1<<d;
                count++;
            }
        }
        links[c]=mask;
        core[c]=degree[c]=count;
        alive+=count>0;
        if (count==1) queue[tail++]=c;
        seen[c]=!reachable;
        table[c*TOPO_STRIDE+5]=reachable;
    }
    /* Peel until no vertices of degree one remain. A queued vertex
     * can fall to degree zero before it is popped (the middle of a tree). */
    for (int head=0;head<tail;head++) {
        int c=queue[head];
        core[c]=0;
        alive--;
        for (int d=0;d<4;d++) if (links[c]&(1<<d)) {
            int nb=topo_neighbor(c,d);
            if (core[nb] && --core[nb]==1) queue[tail++]=nb;
        }
    }
    for (int c=0;c<TOPO_N;c++) {
        unsigned char *row=table+c*TOPO_STRIDE;
        int junction=(alive ? core[c] : degree[c])>=3;
        row[0]=junction ? 0 : 20;
        row[1]=row[2]=0;
        row[3]=junction ? c : NO_MOUTH;
        row[4]=NO_MOUTH;
        seen[c]|=junction;
    }
    for (int start=0;start<TOPO_N;start++) {
        if (seen[start]) continue;
        int first=NO_MOUTH,second=NO_MOUTH,dead=0;
        queue[0]=start;
        seen[start]=1;
        tail=1;
        for (int head=0;head<tail;head++) {
            int c=queue[head];
            dead+=degree[c]==1;
            for (int d=0;d<4;d++) if (links[c]&(1<<d)) {
                int nb=topo_neighbor(c,d);
                if (table[nb*TOPO_STRIDE]==0) {
                    /* Each passage is a degree-two core path with pendant
                     * trees, or a path in the tree fallback: at most two mouths. */
                    if (nb<first) { second=first; first=nb; }
                    else if (nb!=first && nb<second) second=nb;
                } else if (!seen[nb]) {
                    seen[nb]=1;
                    queue[tail++]=nb;
                }
            }
        }
        for (int i=0;i<tail;i++) {
            int c=queue[i], nearest=20;
            unsigned char *row=table+c*TOPO_STRIDE;
            const unsigned char *dist=path+c*TOPO_N;
            if (first!=NO_MOUTH && dist[first]<nearest) nearest=dist[first];
            if (second!=NO_MOUTH && dist[second]<nearest) nearest=dist[second];
            row[0]=nearest;
            row[1]=tail<30 ? tail : 30;
            row[2]=dead<2 ? dead : 2;
            row[3]=first;
            row[4]=second;
        }
    }
}

KF_INLINE void topo_seat(const unsigned char *path,const unsigned char *table,const TopoWord *edges,
                         int a,int b,kf_real rotation,kf_storage *pub,kf_storage *rel) {
    const unsigned char *da=path+a*TOPO_N,*db=path+b*TOPO_N,*row=table+a*TOPO_STRIDE;
    int mouths=(row[3]!=NO_MOUTH)+(row[4]!=NO_MOUTH),full=row[5];
    pub[0]=(kf_real)row[0]/20;
    pub[1]=(kf_real)row[1]/30;
    pub[2]=(kf_real)row[2]/2;
    pub[3]=row[0]==0 ? 1 : (kf_real)mouths/2;
    int strict=0;
    for (int i=0;i<TOPO_N;i++) strict+=da[i]<db[i];
    rel[5]=(kf_real)strict/full;
    if (a==b || da[b]==255) rel[0]=rel[1]=1;
    else {
        TopoSet start=topo_bit(a),blocked=topo_bit(b);
        rel[0]=(kf_real)topo_flood(start,blocked,edges)/full;
        TopoSet ring=topo_expand(blocked,edges);
        blocked.lo|=ring.lo&~start.lo;
        blocked.hi|=ring.hi&~start.hi;
        rel[1]=(kf_real)topo_flood(start,blocked,edges)/full;
    }
    int best=-1000,second=-1000,target=a,wins=0;
    for (int i=0;i<mouths;i++) {
        int m=row[3+i],margin=(int)db[m]-da[m];
        wins+=margin>0;
        if (margin>best) { second=best; best=margin; target=m; }
        else second=margin;
    }
    rel[2]=mouths ? kf_clamp((kf_real)best/10,-1,1) : 0;
    rel[3]=mouths==2 ? kf_clamp((kf_real)second/10,-1,1) : -1;
    rel[4]=(kf_real)wins/2;
    rel[6]=rel[7]=0;
    for (int d=0;target!=a && d<4;d++) {
        if (!(edges[2*d+a/64]&(1ull<<(a%64)))) continue;
        int nb=topo_neighbor(a,d);
        if (path[nb*TOPO_N+target]+1!=da[target]) continue;
        int dx=(d==1)-(d==3),dy=(d==2)-(d==0);
        kf_basis axis=kf_axes(rotation-90,1);
        rel[6]=dx*axis.c+dy*axis.s;
        rel[7]=-dx*axis.s+dy*axis.c;
        break;
    }
}
"""


def tables(sim):
    import tkern as K
    bank = sim.bank
    if bank not in _tables:
        if bank.path.is_cuda and not K.cupy_available():
            raise RuntimeError("CUDA topology features require CuPy for the fused graph kernel")
        cells = bank.path.new_empty((len(bank), O.CELLS, 6))
        edges = bank.w.new_empty((len(bank), 8))
        K._launch("topo_build_bank", sim, len(bank), paths=bank.path, cells=cells, edges=edges)
        ready = torch.cuda.current_stream(cells.device).record_event() if cells.is_cuda else None
        _tables[bank] = cells, edges, ready
    cells, edges, ready = _tables[bank]
    if ready is not None:
        torch.cuda.current_stream(cells.device).wait_event(ready)
    return cells, edges


def fill(sim, cell, pub, rel):
    """Write the v3 suffix directly into caller-owned contiguous outputs."""
    import tkern as K
    p, r = O.widths(O.TOPO_VERSION)
    if cell.shape != (sim.n, 2) or pub.shape != (sim.n, 2, p) or rel.shape != (sim.n, 2, r):
        raise ValueError("unexpected cell, pub or rel shape for v3 topology")
    cells, edges = tables(sim)
    K._launch("topo_observe", sim, cell.numel(), cell=cell, cells=cells, edges=edges,
              paths=sim.bank.path, pub=pub, rel=rel)


def append(sim, cell, pub, rel):
    p, r = (x.new_empty((*x.shape[:-1], width)) for x, width in
            zip((pub, rel), O.widths(O.TOPO_VERSION)))
    p[..., :O.PUB], r[..., :O.REL] = pub, rel
    fill(sim, cell, p, r)
    return p, r


def trap_flags(sim, lanes, cell):
    """Return [lane, seat] mouth and inside masks for the selected frame boundaries."""
    import tkern as K
    cells, edges = tables(sim)
    mid = sim.maze_id[lanes]
    cell = cell.long().contiguous()
    pub, rel = (sim.tx.new_empty((len(mid), 2, width)) for width in O.widths(O.TOPO_VERSION))
    K._launch("topo_observe", sim, cell.numel(), cell=cell, cells=cells, edges=edges,
              paths=sim.bank.path, maze_id=mid, trot=sim.trot[lanes].contiguous(), pub=pub, rel=rel)
    # A pre-entry seat stands on the junction itself. Check its four open
    # edges for an adjacent component whose sole mouth is that junction.
    neighbors = cell[..., None] + cell.new_tensor([-1, O.MAX_H, 1, -O.MAX_H])
    neighbors = neighbors.clamp(0, O.CELLS - 1)
    rows = cells[mid[:, None, None], neighbors]
    adjacent = sim.bank.path[mid[:, None, None], cell[..., None], neighbors] == 1
    mouth = (adjacent & (rows[..., 1] >= 3) & (rows[..., 3] == cell[..., None])
             & (rows[..., 4] == 255)).any(-1)
    near = sim.bank.path[mid, cell[:, 0], cell[:, 1]] <= 4
    inside = (rel[..., O.REL + 1] < .5) | ((pub[..., O.PUB + 1] > 0) & (rel[..., O.REL + 2] <= 0))
    return mouth & near[:, None], inside


def best_passage_mouth(sim, cell):
    """Match topo_seat's maximum peer-minus-own margin and first-mouth tie break."""
    table, _ = tables(sim)
    mid = sim.maze_id[:, None]
    row = table[mid, cell]
    mouths = row[..., 3:5].long()
    index = mouths.clamp_max(O.CELLS - 1)
    path = sim.bank.path
    margin = (path[mid[..., None], cell.flip((1,))[..., None], index].long()
              - path[mid[..., None], cell[..., None], index].long())
    best = margin.masked_fill(mouths == 255, -1000).argmax(-1, keepdim=True)
    return index.gather(-1, best).squeeze(-1), (row[..., 1] > 0) & (mouths[..., 0] != 255)
