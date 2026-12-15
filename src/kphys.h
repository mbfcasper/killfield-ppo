/* Scalar Killfield button physics. Pose units are pixels and clockwise degrees.
 * KF_REAL is float by default. Compile without reassociation or FMA contraction.
 * The maze view borrows the same floored grid lines and square-cap bands as TensorSim.
 */
#ifndef KILLFIELD_KPHYS_H
#define KILLFIELD_KPHYS_H

/* NVRTC supplies device math functions as builtins, without the host C headers. */
#ifndef __CUDACC_RTC__
#include <math.h>
#endif
#ifndef KF_REAL
#define KF_REAL float
#endif
#ifdef __CUDACC__
#define KF_INLINE static __device__ __forceinline__
#else
#define KF_INLINE static inline
#endif

typedef KF_REAL kf_real;
/* Cast literals before they participate in arithmetic. Host double builds
 * keep their original precision, including thresholds and geometry constants. */
#define KF_C(value) ((kf_real)(value))
/* Finite search sentinel, beyond any arena score in either precision. */
#define KF_FAR_SCORE KF_C(sizeof(kf_real) == sizeof(float) ? 1e30f : 1e300)
typedef struct {
    const kf_real *gx, *gy;
    const unsigned char *bands;
    int max_x, max_y, stride;
    kf_real scale, half;
} kf_maze;

typedef struct { kf_real x, y, rot; } kf_pose;
typedef struct { int hit, slide; } kf_contact;
typedef struct { kf_real c, s, display; } kf_basis;

#define KF_DEG ((kf_real)0.017453292519943295)
#define KF_UNARY(fn, v) ((sizeof(kf_real) == sizeof(float)) ? \
    (kf_real)fn##f((float)(v)) : (kf_real)fn((double)(v)))

KF_INLINE kf_real kf_mod(kf_real a, kf_real b) {
    return sizeof(kf_real) == sizeof(float) ? (kf_real)fmodf((float)a, (float)b)
                                             : (kf_real)fmod((double)a, (double)b);
}
KF_INLINE kf_real kf_hypot(kf_real x, kf_real y) {
    return sizeof(kf_real) == sizeof(float) ? (kf_real)hypotf((float)x, (float)y)
                                             : (kf_real)hypot((double)x, (double)y);
}
KF_INLINE kf_real kf_floor(kf_real x) { return KF_UNARY(floor, x); }
KF_INLINE kf_real kf_ceil(kf_real x) { return KF_UNARY(ceil, x); }
KF_INLINE kf_real kf_sqrt(kf_real x) { return KF_UNARY(sqrt, x); }
KF_INLINE kf_real kf_sin(kf_real x) { return KF_UNARY(sin, x); }
KF_INLINE kf_real kf_cos(kf_real x) { return KF_UNARY(cos, x); }
#define KF_BINARY(fn, x, y) ((sizeof(kf_real) == sizeof(float)) ? \
    (kf_real)fn##f((float)(x), (float)(y)) : (kf_real)fn((double)(x), (double)(y)))
KF_INLINE kf_real kf_min(kf_real x, kf_real y) { return KF_BINARY(fmin, x, y); }
KF_INLINE kf_real kf_max(kf_real x, kf_real y) { return KF_BINARY(fmax, x, y); }
KF_INLINE kf_real kf_atan2(kf_real y, kf_real x) { return KF_BINARY(atan2, y, x); }
KF_INLINE kf_real kf_pow(kf_real x, kf_real y) { return KF_BINARY(pow, x, y); }
#undef KF_BINARY
KF_INLINE kf_real kf_abs(kf_real x) { return KF_UNARY(fabs, x); }
KF_INLINE kf_real kf_clamp(kf_real x, kf_real lo, kf_real hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
/* Public tobs event time. A hit exactly at the horizon stays distinguishable
 * from the sentinel horizon+1. */
KF_INLINE kf_real kf_urgency(int frame, int horizon) {
    return frame <= horizon ? KF_C(12) / (12 + frame) : 0;
}
KF_INLINE kf_real kf_norm(kf_real x) {
    if (x > -180 && x <= 180) return x;
    x = kf_mod(x, 360);
    if (x > 180) x -= 360;
    if (x <= -180) x += 360;
    return x;
}
KF_INLINE kf_basis kf_axes(kf_real degrees, kf_real display) {
    kf_real a = degrees * KF_DEG;
    kf_basis b = {KF_UNARY(cos, a), KF_UNARY(sin, a), display};
    return b;
}

/* The band for a closed stroke is odd; its adjacent open gaps are even. */
KF_INLINE int kf_line(kf_real p, kf_real scale, int last) {
    kf_real i = KF_UNARY(nearbyint, p / scale);  /* torch.round: ties to even */
    return (int)kf_clamp(i, 0, (kf_real)last);
}
KF_INLINE int kf_side(kf_real delta, kf_real half) {
    return (delta > half) - (delta < -half);
}
KF_INLINE int kf_band(kf_real p, kf_real scale, kf_real half, const kf_real *grid, int last) {
    int i = kf_line(p, scale, last);
    return 2 * i + 1 + kf_side(p - grid[i], half);
}
KF_INLINE int kf_wall_hit(const kf_maze *m, kf_real x, kf_real y) {
    int i = kf_band(x, m->scale, m->half, m->gx, m->max_x);
    int j = kf_band(y, m->scale, m->half, m->gy, m->max_y);
    return m->bands[i * m->stride + j] != 0;
}

/* Around a tank centre, every probe is within 0.31 cells. A separation adds
 * at most 0.02 cells, and a translation substep at most 0.016. Even allowing
 * one pixel for floor(grid), an adjacent grid line's stroke cannot reach
 * these points (engine scale >= 39 px). Thus all probe addresses lie in the
 * 3x3 bands about this one grid intersection. The centre bit is the union
 * of the incident strokes' square caps: if clear, all nine bits are clear.
 */
typedef struct {
    const unsigned char *centre;
    kf_real gx, gy, half;
    int stride;
} kf_patch;
KF_INLINE kf_patch kf_patch_at(const kf_maze *m, kf_real x, kf_real y) {
    int i = kf_line(x, m->scale, m->max_x), j = kf_line(y, m->scale, m->max_y);
    kf_patch p = {m->bands + (2*i + 1) * m->stride + 2*j + 1,
                  m->gx[i], m->gy[j], m->half, m->stride};
    return p;
}
KF_INLINE int kf_probe(kf_patch p, kf_basis b, kf_real x, kf_real y, kf_real lx, kf_real ly) {
    kf_real px = x + b.display * (lx * b.c - ly * b.s);
    kf_real py = y + b.display * (lx * b.s + ly * b.c);
    int i = kf_side(px - p.gx, p.half), j = kf_side(py - p.gy, p.half);
    return p.centre[i * p.stride + j] != 0;
}
enum { KF_ALL_PROBES, KF_FRONT_PROBES, KF_REAR_PROBES };
KF_INLINE int kf_probe_hit(kf_patch p, kf_basis b, kf_real x, kf_real y, int group) {
    if (!*p.centre) return 0;
    /* The farthest probe is <54 sprite units from the centre. If all
     * probes are on one side of a grid line, only that arm can hit. */
    kf_real reach = 54 * b.display + p.half;
    kf_real dx = x - p.gx, dy = y - p.gy;
    if (kf_abs(dx) > reach &&
        (kf_abs(dy) > reach || !p.centre[dx > 0 ? p.stride : -p.stride])) return 0;
    if (kf_abs(dy) > reach && !p.centre[dy > 0 ? 1 : -1]) return 0;
    if (group != KF_REAR_PROBES) {
        if (kf_probe(p,b,x,y,-30.5,-40.5) || kf_probe(p,b,x,y,-15.25,-40.5) ||
            kf_probe(p,b,x,y, 15.25,-40.5) || kf_probe(p,b,x,y, 30.5,-40.5) ||
            kf_probe(p,b,x,y,-7.5,-53.28125) || kf_probe(p,b,x,y,7.5,-53.28125)) return 1;
    }
    if (group != KF_FRONT_PROBES) {
        for (int i = -2; i <= 2; ++i)
            if (kf_probe(p,b,x,y,(kf_real)15.25 * i,40.5)) return 1;
    }
    if (group == KF_ALL_PROBES) {
        for (int side = 1; side >= -1; side -= 2)
            for (int i = -2; i <= 2; ++i)
                if (kf_probe(p,b,x,y,(kf_real)30.5 * side,(kf_real)13.5 * i)) return 1;
    }
    return 0;
}

/* On entry a probe hit this wall. Search rings first, then +x,-x,+y,-y,
 * followed by the four diagonals. Always offset the original centre. */
KF_INLINE int kf_separate(kf_patch p, kf_basis b, kf_real base, kf_pose *v) {
    const kf_real diagonal = (kf_real)0.70710678118654752440;
    for (int ring = 1; ring <= 5; ++ring) {
        kf_real radius = (kf_real)ring / 5;
        kf_real axial = radius * base, diag = (radius * diagonal) * base;
        for (int d = 0; d < 8; ++d) {
            kf_real dx, dy;
            switch (d) {
            case 0: dx = axial; dy = 0; break;
            case 1: dx = -axial; dy = 0; break;
            case 2: dx = 0; dy = axial; break;
            case 3: dx = 0; dy = -axial; break;
            case 4: dx = diag; dy = diag; break;
            case 5: dx = diag; dy = -diag; break;
            case 6: dx = -diag; dy = diag; break;
            default: dx = -diag; dy = -diag; break;
            }
            kf_real x = v->x + dx, y = v->y + dy;
            if (!kf_probe_hit(p, b, x, y, KF_ALL_PROBES)) {
                v->x = x; v->y = y;
                return 1;
            }
        }
    }
    return 0;
}

KF_INLINE void kf_careful(const kf_maze *m, kf_pose *v, kf_real move, kf_real turn,
                          kf_real base, kf_real display, kf_contact *contact) {
    int tangent = 0;
    kf_real eps = m->scale * (kf_real)1e-9;
    if (eps < (kf_real)1e-9) eps = (kf_real)1e-9;
    for (int sub = 0; sub < 5; ++sub) {
        kf_pose old = *v;
        kf_patch p = kf_patch_at(m, v->x, v->y);
        v->rot = kf_norm(v->rot + turn);
        kf_basis hull = kf_axes(v->rot, display);
        if (kf_probe_hit(p, hull, v->x, v->y, KF_ALL_PROBES)) {
            if (kf_separate(p, hull, base, v)) contact->slide = 1;
            else {
                *v = old;
                hull = kf_axes(v->rot, display);
                contact->hit = 1;
            }
        }
        if (move == 0) continue;
        kf_basis travel = kf_axes(v->rot - 90, display);
        kf_real dx = travel.c * move, dy = travel.s * move;
        if (!kf_probe_hit(p, hull, v->x + dx, v->y + dy, move > 0 ? KF_FRONT_PROBES : KF_REAR_PROBES)) {
            v->x += dx; v->y += dy;
            continue;
        }
        int xb = kf_abs(dx) > eps && kf_probe_hit(p,hull,v->x + dx,v->y,KF_ALL_PROBES);
        int yb = kf_abs(dy) > eps && kf_probe_hit(p,hull,v->x,v->y + dy,KF_ALL_PROBES);
        kf_real tx = xb ? 0 : dx, ty = yb ? 0 : dy;
        kf_real remaining = kf_hypot(dx, dy);
        if (xb != yb && kf_hypot(tx, ty) > eps && remaining > eps) {
            kf_real normal = xb ? kf_abs(dx) : kf_abs(dy);
            kf_real retention = kf_clamp(1 - (kf_real)0.30 * normal / remaining,
                                         (kf_real)0.70, (kf_real)0.96);
            tx *= retention; ty *= retention;
            v->x += tx; v->y += ty;
            if (kf_hypot(tx, ty) > eps) {
                contact->slide = 1;
                tangent = xb ? 2 : 1;
                continue;
            }
        }
        contact->hit = 1;
    }
    if (tangent) {
        kf_real heading = tangent == 1 ? 90 : 0;
        kf_real first = kf_norm(heading - v->rot);
        kf_real second = kf_norm(kf_norm(heading + 180) - v->rot);
        kf_real twist = kf_clamp(kf_abs(first) <= kf_abs(second) ? first : second, -2, 2);
        kf_real candidate = kf_norm(v->rot + twist);
        kf_patch p = kf_patch_at(m, v->x, v->y);
        if (kf_abs(twist) >= (kf_real)1e-9 &&
            !kf_probe_hit(p, kf_axes(candidate, display), v->x, v->y, KF_ALL_PROBES))
            v->rot = candidate;
    }
}

KF_INLINE kf_contact kf_tank_step(const kf_maze *m, kf_pose *v, int buttons, int active,
                                  int continuous_turn) {
    kf_contact contact = {0, 0};
    if (!active) return contact;
    int throttle = buttons / 3;
    kf_real base = m->scale / 50;
    kf_real display = (kf_real)(0.55 / 100.0) * m->scale;
    kf_real move = (throttle == 2 ? (kf_real)4 : throttle == 0 ? (kf_real)-2.5 : (kf_real)0) * base / 5;
    kf_real turn = (kf_real)((buttons % 3 - 1) * 10) / 5;

    kf_patch p = kf_patch_at(m, v->x, v->y);
    if (buttons != 4 && *p.centre) {
        kf_basis hull = kf_axes(v->rot, display);
        if (kf_probe_hit(p, hull, v->x, v->y, KF_ALL_PROBES)) kf_separate(p, hull, base, v);
    }
    kf_pose old = *v;
    if (turn == 0) {
        v->rot = kf_norm(v->rot);
        kf_basis travel = kf_axes(v->rot - 90, display);
        /* Keep five additions, even when the displacement is identical. */
        for (int sub = 0; sub < 5; ++sub) {
            v->x += travel.c * move;
            v->y += travel.s * move;
        }
    } else {
        for (int sub = 0; sub < 5; ++sub) {
            v->rot = kf_norm(v->rot + turn);
            if (move != 0) {
                kf_basis travel = kf_axes(v->rot - 90, display);
                v->x += travel.c * move;
                v->y += travel.s * move;
            }
        }
    }
    p = kf_patch_at(m, v->x, v->y);
    if (*p.centre && kf_probe_hit(p, kf_axes(v->rot, display), v->x, v->y, KF_ALL_PROBES)) {
        *v = old;
        kf_careful(m, v, move, turn, base, display, &contact);
    }
    if (!continuous_turn && !contact.hit && turn != 0) {
        kf_real offset = kf_mod(360 + v->rot, 10);
        if (offset != 0)
            v->rot = kf_norm(offset < 5 ? v->rot - offset : v->rot + (10 - offset));
    }
    return contact;
}

/* Public frame state for a two-seat button duel. Velocities are per bullet
 * substep, and bullet slots retain their last contents when vacated. */
enum { KF_SEATS = 2, KF_AMMO = 5, KF_SLOTS = 10, KF_LIFE = 250,
       KF_END = 125, KF_SCORE_AT = 50 };
typedef struct { kf_real x, y, vx, vy; int bounced; } kf_projectile;
typedef struct {
    kf_projectile p;
    int active, just, owner, life;
    long long id;
} kf_slot;
typedef struct {
    kf_pose pose;
    int alive, released, fired, hit, slide;
} kf_tank;
typedef struct {
    kf_tank tanks[KF_SEATS];
    kf_slot slots[KF_SLOTS];
    long long depth, frame, end_count;
    int frozen, winner;
} kf_round;

KF_INLINE kf_projectile kf_muzzle(const kf_maze *m, kf_pose v) {
    kf_basis b = kf_axes(v.rot - 90, 1);
    kf_projectile p = {v.x + b.c * m->scale * (kf_real)4.5 / 16,
                       v.y + b.s * m->scale * (kf_real)4.5 / 16,
                       b.c * (kf_real)4.5 / 7 * (m->scale / 50),
                       b.s * (kf_real)4.5 / 7 * (m->scale / 50), 0};
    return p;
}
KF_INLINE int kf_bullet_step(const kf_maze *m, kf_projectile *p) {
    int count = 0;
    for (int sub = 0; sub < 7; ++sub) {
        kf_real x = p->x, y = p->y;
        p->x = x + p->vx; p->y = y + p->vy;
        if (kf_wall_hit(m, p->x, p->y)) {
            int on_x = kf_wall_hit(m, x - p->vx, y + p->vy);
            int on_y = kf_wall_hit(m, x + p->vx, y - p->vy);
            if (!on_x || on_y) p->vx = -p->vx;
            if (!on_y || on_x) p->vy = -p->vy;
            p->x = x + p->vx; p->y = y + p->vy;
            p->bounced = 1;
            ++count;
        }
    }
    return count;
}
KF_INLINE int kf_point_in_shape(kf_real dx, kf_real dy, kf_basis b) {
    kf_real lx = (dx*b.c + dy*b.s) / b.display, ly = (-dx*b.s + dy*b.c) / b.display;
    return (kf_abs(lx) <= (kf_real)30.5 && kf_abs(ly) <= (kf_real)40.5) ||
           (kf_abs(lx) <= (kf_real)8.5 && ly >= -55 && ly <= 0);
}
KF_INLINE kf_basis kf_hull(kf_real scale, kf_real rot) {
    return kf_axes(rot, (kf_real)(0.55 / 100.0) * scale);
}

KF_INLINE kf_slot kf_new_shot(const kf_maze *m, kf_pose pose, int seat, long long id, int just) {
    kf_slot b = {kf_muzzle(m, pose), 1, just, seat, KF_LIFE, id};
    return b;
}

KF_INLINE int kf_can_fire(int released, long long fired) {
    return released && fired < KF_AMMO;
}

KF_INLINE int kf_snap_clear(const kf_maze *m, kf_pose pose, kf_real target) {
    kf_patch p = kf_patch_at(m, pose.x, pose.y);
    return !kf_probe_hit(p, kf_hull(m->scale, target), pose.x, pose.y, KF_ALL_PROBES);
}

KF_INLINE int kf_frame_step(const kf_maze *m, kf_round *r, const long long *actions,
                            const unsigned char *continuous_turn, unsigned char *events) {
    ++r->frame;
    int ending = !(r->tanks[0].alive && r->tanks[1].alive);
    if (ending && r->end_count >= 0) --r->end_count;
    int scored = ending && r->end_count == KF_SCORE_AT && !r->frozen;
    if (events) *events = scored ? 64 : 0;
    if (scored) {
        r->frozen = 1;
        r->winner = r->tanks[0].alive ? 0 : (r->tanks[1].alive ? 1 : 2);
    }
    kf_basis hull[KF_SEATS];
    for (int seat = 0; seat < KF_SEATS; ++seat) {
        kf_tank *t = &r->tanks[seat];
        if (t->alive && !r->frozen) {
            kf_contact c = kf_tank_step(m, &t->pose, (int)(actions[seat]/2), 1,
                                        continuous_turn && continuous_turn[seat]);
            t->hit = c.hit; t->slide = c.slide;
            if (!(actions[seat] & 1)) t->released = 1;
            else if (kf_can_fire(t->released, t->fired)) {
                int s = 0;
                while (s < KF_SLOTS && r->slots[s].active) ++s;
                if (s == KF_SLOTS) s = 0; /* tensor argmax on all-false */
                r->slots[s] = kf_new_shot(m, t->pose, seat, ++r->depth, 1);
                if (events) *events |= 2;
                ++t->fired; t->released = 0;
            }
        }
        hull[seat] = kf_hull(m->scale, t->pose.rot);
    }
    int first[KF_SEATS] = {-1, -1};
    int expired[KF_SLOTS] = {0};
    for (int s = 0; s < KF_SLOTS; ++s) {
        kf_slot *b = &r->slots[s];
        int moving = b->active && !b->just && !r->frozen;
        b->just = 0;
        if (!moving) continue;
        int bounces = kf_bullet_step(m, &b->p);
        if (events && bounces) *events |= 4;
        --b->life;
        expired[s] = b->life <= 0;
        for (int seat = 0; seat < KF_SEATS; ++seat) {
            kf_tank *t = &r->tanks[seat];
            if (t->alive && (b->owner != seat || b->p.bounced) &&
                (first[seat] < 0 || b->id < r->slots[first[seat]].id) &&
                kf_point_in_shape(b->p.x - t->pose.x, b->p.y - t->pose.y, hull[seat]))
                first[seat] = s;
        }
    }
    /* Same projectile may kill both seats; the engine returns ammo per kill.
     * Expiry happens after the hit test, including on the last lifetime tick. */
    for (int seat = 0; seat < KF_SEATS; ++seat) {
        if (first[seat] < 0) continue;
        if (events) *events |= 24;  /* hit and destroy */
        kf_slot *b = &r->slots[first[seat]];
        b->active = 0; --r->tanks[b->owner].fired;
        r->tanks[seat].alive = 0; r->end_count = KF_END;
    }
    if (!r->frozen) {
        for (int s = 0; s < KF_SLOTS; ++s) {
            kf_slot *b = &r->slots[s];
            if (b->active && expired[s]) {
                b->active = 0; --r->tanks[b->owner].fired;
                if (events) *events |= 32;
            }
        }
    }
    return scored;
}

#undef KF_UNARY
#undef KF_DEG
#endif
