/* Pooled-root actor. KFR2 v1 implies R2.1 dimensions. V2 appends six
 * little-endian u32s: width, seat/pair block counts, bullet/maze widths, gated.
 * Int8 stores seat/pair/actor matrices as signed rows followed by f32 scales.
 * Coefficient code 3 stores the same matrices as raw bfloat16 with no scales.
 * Both layouts keep all other coefficients in f32. V3 adds utility and
 * outcome after the actor. V4 adds per-matrix precision
 * tags to a headed int8 payload, with optional input-channel gains; a tag
 * can also keep a matrix in f32 or in bfloat16. */
#include <stdlib.h>
#include <wasm_simd128.h>

enum { KFR2_BFLOAT16 = 3 };
typedef struct {
    float *w, *b, *scale, *input_gain;
    int8_t *q;
    uint16_t *bf16;
    int in, out;
} Linear;
typedef struct { Linear a, b; float *lnw, *lnb, *gate; } Block;
typedef struct {
    int width, seat_blocks, pair_blocks, bw, mw, gated, has_heads;
    float *mean[5], *var[5], *unknown, *encoded, *scratch, *public_pair;
    Linear map[4], project, pool, seat, pr[2], pair, actor, utility, outcome;
    Block *seatb, *pairb;
} Network;
static Network net;
static void *coeffs;
/* Two-Worker forward without shared memory (the user, 2026-11-29: a page that is faster when opened as a file).
 * While split_rows is set (only inside a WebAssembly.promising call), each bf16 or int8 matrix of 64 rows or more
 * is cut at a row: rows_post hands the input and the upper rows to a helper Worker that holds the same network,
 * this instance computes the lower rows, and rows_wait (a WebAssembly.Suspending import) waits for the helper's
 * rows. Every row goes through the arithmetic of a whole-matrix call, so the outputs are bit-identical. */
__attribute__((import_module("kfbot"), import_name("rows_post")))
extern void rows_post(int layer, int inputs, const float *x0, const float *x1, const float *x2, int in,
                      int from, int to, int relu);
__attribute__((import_module("kfbot"), import_name("rows_wait")))
extern void rows_wait(float *y0, float *y1, float *y2, int from, int to);
enum { LARGE_MAX = 64 };
static const Linear *large[LARGE_MAX];
static int large_count, rows_in_max, rows_out_max, split_rows;
static double split_local = .5;
static float *rows_in, *rows_out;
static float logits[18];
/* Four focal outcome probabilities in training order followed by focal v. */
static float evaluation[5];
static int use_heads;
static int map_cached;
static float half_value(uint16_t h) {
    unsigned exp=(h>>10)&31, mant=h&1023;
    if (!exp) return (h&32768 ? -(float)mant : (float)mant)*0x1p-24f;
    uint32_t bits=((uint32_t)(h&32768)<<16) | ((exp==31 ? 255u : exp+112)<<23) | (mant<<13);
    float value;
    memcpy(&value,&bits,4);
    return value;
}

/* The first pass checks every tensor against the file and sizes the owned
 * arena. The second pass decodes into it, including reusable map storage. */
typedef struct {
    const uint8_t *p, *end;
    uint8_t *base;
    size_t used;
    int word, mixed, error;
} Reader;

static void *reserve(Reader *r, size_t count, size_t size) {
    size_t pos = (r->used + 3) & ~(size_t)3;
    if (r->error || pos > INT32_MAX || count > (INT32_MAX - pos) / size) {
        r->error = 1;
        return NULL;
    }
    r->used = pos + count * size;
    return r->base ? r->base + pos : NULL;
}

static void *take(Reader *r, size_t count, int encoding) {
    size_t bytes = encoding == KFR2_BFLOAT16 ? sizeof(uint16_t) : (size_t)encoding;
    if (r->error || count > (size_t)(r->end - r->p) / bytes) {
        r->error = 1;
        return NULL;
    }
    void *out = reserve(r, count, encoding == 2 ? sizeof(float) : bytes);
    if (out && encoding == 2) {
        for (size_t i = 0; i < count; i++) {
            uint16_t h;
            memcpy(&h, r->p + 2*i, 2);
            ((float *)out)[i] = half_value(h);
        }
    } else if (out) memcpy(out, r->p, count * bytes);
    r->p += count * bytes;
    return out;
}

static int float_word(const Reader *r) { return r->word == 2 ? 2 : 4; }

static Linear layer(Reader *r, int in, int out, int large) {
    Linear l = {.in=in, .out=out};
    if ((size_t)out > SIZE_MAX / (size_t)in) { r->error = 1; return l; }
    size_t count = (size_t)in * out;
    /* KFR2 v4 is a headed int8 file. Each formerly quantized weight starts
     * with a u32 mode: 0 = original, 1 = balanced, 2 = float32, 3 = raw
     * bfloat16 rows (no scales, widened to f32 like coefficient code 3). */
    if (large && r->mixed) {
        uint32_t mode;
        if (r->error || r->end-r->p<4) { r->error=1; return l; }
        memcpy(&mode,r->p,4); r->p+=4;
        if (mode>3) { r->error=1; return l; }
        if (mode==1) l.input_gain=take(r,in,4);
        if (mode==2) large=0;
        if (mode==3) {
            l.bf16 = take(r, count, KFR2_BFLOAT16);
            l.b = take(r, out, float_word(r));
            return l;
        }
    }
    if (large && r->word == 1) {
        if (in > INT32_MAX / (128*127)) { r->error = 1; return l; }
        l.q = take(r, count, 1);
        l.scale = take(r, out, 4);
    } else if (large && r->word == KFR2_BFLOAT16) {
        l.bf16 = take(r, count, KFR2_BFLOAT16);
    } else l.w = take(r, count, float_word(r));
    l.b = take(r, out, float_word(r));
    return l;
}

static Block *read_blocks(Reader *r, const Network *n, int count) {
    Block *blocks = reserve(r, count, sizeof(Block));
    for (int i = 0; i < count && !r->error; i++) {
        Block b = {0};
        if (n->gated) {
            b.lnw = take(r, n->width, float_word(r));
            b.lnb = take(r, n->width, float_word(r));
            b.gate = take(r, 1, float_word(r));
        }
        b.a = layer(r, n->width, n->width, 1);
        b.b = layer(r, n->width, n->width, 1);
        if (blocks) blocks[i] = b;
    }
    return blocks;
}

static void read_network(Reader *r, Network *n) {
    const int dims[] = {KF_PUB, 6, KF_REL, 6, KF_BUL};
    for (int i = 0; i < 5; i++) {
        n->mean[i] = take(r, dims[i], 4);
        n->var[i] = take(r, dims[i], 4);
    }
    n->unknown = take(r, n->width, float_word(r));
    for (int i = 0; i < 4; i++) n->map[i] = layer(r, 9*(i ? n->mw : 6), n->mw, 0);
    n->project = layer(r, KF_BUL, n->bw, 0);
    n->pool = layer(r, n->bw, n->bw, 0);
    n->seat = layer(r, KF_PUB+n->mw, n->width, 1);
    n->seatb = read_blocks(r, n, n->seat_blocks);
    n->pr[0] = layer(r, 6, 32, 0);
    n->pr[1] = layer(r, 32, n->width, 0);
    n->pair = layer(r, 2*n->width+2*n->bw+KF_REL+6, n->width, 1);
    n->pairb = read_blocks(r, n, n->pair_blocks);
    n->actor = layer(r, n->width, 18, 1);
    if (n->has_heads) {
        n->utility = layer(r, n->width, 1, 0);
        n->outcome = layer(r, n->width, 4, 0);
    }
    n->encoded = reserve(r, CELLS*n->mw, sizeof(float));
    n->scratch = reserve(r, CELLS*n->mw, sizeof(float));
    if (n->has_heads) n->public_pair = reserve(r, n->pair.in, sizeof(float));
}

/* The large matrices in a fixed order, so a helper that loaded the same file finds a matrix by its index, and
 * staging for the helper's inputs (up to three vectors of the widest input) and outputs. */
static void index_large(void) {
    large_count = rows_in_max = rows_out_max = 0;
    split_rows = 0;
    const Linear *all[LARGE_MAX];
    int n = 0;
    all[n++] = &net.seat;
    for (int i = 0; i < net.seat_blocks && n + 2 < LARGE_MAX; i++) { all[n++] = &net.seatb[i].a; all[n++] = &net.seatb[i].b; }
    all[n++] = &net.pair;
    for (int i = 0; i < net.pair_blocks && n + 3 < LARGE_MAX; i++) { all[n++] = &net.pairb[i].a; all[n++] = &net.pairb[i].b; }
    all[n++] = &net.actor;
    for (int i = 0; i < n; i++) {
        large[large_count++] = all[i];
        if (all[i]->in > rows_in_max) rows_in_max = all[i]->in;
        if (all[i]->out > rows_out_max) rows_out_max = all[i]->out;
    }
    free(rows_in); free(rows_out);
    rows_in = malloc(3 * (size_t)rows_in_max * sizeof(float));
    rows_out = malloc(3 * (size_t)rows_out_max * sizeof(float));
    if (!rows_in || !rows_out) large_count = 0;
}

static int load_net(const uint8_t *blob, size_t size) {
    if (size < 16 || size > 512u*1024*1024 || memcmp(blob, "KFR2", 4)) return 0;
    uint32_t hdr[3], dims[6] = {1088, 5, 4, 128, 64, 0};
    memcpy(hdr, blob+4, sizeof hdr);
    const uint8_t *payload = blob+16;
    if (hdr[0] >= 2 && hdr[0] <= 4) {
        if (size < 16 + sizeof dims) return 0;
        memcpy(dims, payload, sizeof dims);
        payload += sizeof dims;
    } else if (hdr[0] != 1 || (hdr[1] != 2 && hdr[1] != 4)) return 0;
    if (hdr[0]==4 && hdr[1]!=1) return 0;
    if ((hdr[1] != 1 && hdr[1] != 2 && hdr[1] != KFR2_BFLOAT16 && hdr[1] != 4) ||
        hdr[2] != KF_CONTRACT) return 0;
    /* Each width participates in a square (or wider) matrix. Beyond these
     * bounds even the smallest possible payload exceeds the file size cap. */
    if (!dims[0] || dims[0] > 32768 || !dims[3] || dims[3] > 32768 ||
        !dims[4] || dims[4] > 32768 || dims[1] > size || dims[2] > size || dims[5] > 1) return 0;
    Network next = {.width=dims[0], .seat_blocks=dims[1], .pair_blocks=dims[2],
                    .bw=dims[3], .mw=dims[4], .gated=dims[5], .has_heads=hdr[0]>=3};
    Reader r = {.p=payload, .end=blob+size, .word=hdr[1], .mixed=hdr[0]==4};
    read_network(&r, &next);
    if (r.error || r.p != r.end) return 0;
    r.base = malloc(r.used);
    if (!r.base) return 0;
    r.p = payload;
    r.used = 0;
    read_network(&r, &next);
    free(coeffs);
    coeffs = r.base;
    net = next;
    map_cached = 0;
    index_large();
    return 1;
}
static float dot(const float *x,const float *w,int n) {
    v128_t a=wasm_f32x4_splat(0), b=a, c=a, d=a;
    int i=0;
    for (;i+16<=n;i+=16) {
#define ACC(v,k) v=wasm_f32x4_add(v,wasm_f32x4_mul(wasm_v128_load(x+i+k),wasm_v128_load(w+i+k)))
        ACC(a,0); ACC(b,4); ACC(c,8); ACC(d,12);
#undef ACC
    }
    a=wasm_f32x4_add(wasm_f32x4_add(a,b),wasm_f32x4_add(c,d));
    float sum=(wasm_f32x4_extract_lane(a,0)+wasm_f32x4_extract_lane(a,1))+
              (wasm_f32x4_extract_lane(a,2)+wasm_f32x4_extract_lane(a,3));
    for (;i<n;i++) sum+=w[i]*x[i];
    return sum;
}
static float quantize(const Linear *l, const float *x, int8_t *q) {
    int n=l->in;
    float balanced[l->input_gain ? n : 1];
    float peak = 0;
    if (l->input_gain) {
        for (int i=0;i<n;i++) {
            balanced[i]=x[i]*l->input_gain[i];
            peak=fmaxf(peak,fabsf(balanced[i]));
        }
        x=balanced;
    } else for (int i = 0; i < n; i++) peak = fmaxf(peak, fabsf(x[i]));
    float scale = peak / 127.0f;
    if (scale == 0) { memset(q, 0, (size_t)n); return 0; }
    for (int i = 0; i < n; i++) {
        float v = roundf(x[i] / scale);
        q[i] = (int8_t)fminf(127, fmaxf(-127, v));
    }
    return scale;
}
typedef v128_t QVec;
#define qload(p) wasm_v128_load(p)
#define qlow(v) wasm_i16x8_extend_low_i8x16(v)
#define qhigh(v) wasm_i16x8_extend_high_i8x16(v)
#define qmadd(a,b) wasm_i32x4_dot_i16x8(a,b)
#define qadd(a,b) wasm_i32x4_add(a,b)
static inline QVec qproducts(QVec x, QVec lo, QVec hi) {
    return qadd(qmadd(qlow(x), lo), qmadd(qhigh(x), hi));
}
static inline int32_t qsum(QVec v) {
    int32_t lanes[4];
    memcpy(lanes, &v, sizeof(lanes));
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}
static inline void qdots(const int8_t *row, const int8_t *x, const int8_t *other, int n,
                         int32_t *first, int32_t *second) {
    int i = 0;
    int32_t a = 0, b = 0;
    QVec va = {0}, vb = {0};
    for (; i + 16 <= n; i += 16) {
        QVec w = qload(row + i), lo = qlow(w), hi = qhigh(w);
        va = qadd(va, qproducts(qload(x + i), lo, hi));
        if (other) vb = qadd(vb, qproducts(qload(other + i), lo, hi));
    }
    a = qsum(va);
    if (other) b = qsum(vb);
    for (; i < n; i++) {
        a += row[i] * x[i];
        if (other) b += row[i] * other[i];
    }
    *first = a;
    if (other) *second = b;
}

/* All three callers supply a constant input count. Widen each weight once
 * and use the same reduction order for private, fused and split passes. */
static inline __attribute__((always_inline)) int bf16_rows_until(
        const Linear *l, int inputs, const float *const x[], float *const y[],
        int relu, double deadline, int from, int to) {
    const v128_t zero = wasm_i32x4_splat(0);
    for (int j = from; j < to; j++) {
        if (deadline != INFINITY && j % 4 == 0 && optional_now(PUBLIC_ROWS) >= deadline) return 0;
        const uint16_t *row = l->bf16 + (size_t)j * l->in;
        v128_t low[3] = {0}, high[3] = {0};
        int i = 0;
        for (; i + 8 <= l->in; i += 8) {
            v128_t w = wasm_v128_load(row + i);
            v128_t lo = wasm_i16x8_shuffle(zero, w, 0, 8, 1, 9, 2, 10, 3, 11);
            v128_t hi = wasm_i16x8_shuffle(zero, w, 4, 12, 5, 13, 6, 14, 7, 15);
            for (int k = 0; k < inputs; k++) {
                low[k] = wasm_f32x4_add(low[k], wasm_f32x4_mul(lo, wasm_v128_load(x[k] + i)));
                high[k] = wasm_f32x4_add(high[k], wasm_f32x4_mul(hi, wasm_v128_load(x[k] + i + 4)));
            }
        }
        float total[3];
        for (int k = 0; k < inputs; k++) {
            v128_t v = wasm_f32x4_add(low[k], high[k]);
            total[k] = (wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1)) +
                       (wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3));
        }
        for (; i < l->in; i++) {
            uint32_t bits = (uint32_t)row[i] << 16;
            float w;
            memcpy(&w, &bits, sizeof w);
            for (int k = 0; k < inputs; k++) total[k] += w * x[k][i];
        }
        for (int k = 0; k < inputs; k++) {
            float value = l->b[j] + total[k];
            y[k][j] = relu && value < 0 ? 0 : value;
        }
    }
    return 1;
}
#define bf16_affine_until(l, inputs, x, y, relu, deadline) \
    bf16_rows_until(l, inputs, x, y, relu, deadline, 0, (l)->out)

/* Rows [from, to) of a bf16 or int8 matrix for one to three inputs, with the same arithmetic as affine_until,
 * affine2_until and affine3 (int8 row sums are exact integers, so their order does not matter). */
static void matrix_rows(const Linear *l, int inputs, const float *const x[], float *const y[], int relu,
                        int from, int to) {
    if (l->bf16) {
        if (inputs == 1) bf16_rows_until(l, 1, x, y, relu, INFINITY, from, to);
        else if (inputs == 2) bf16_rows_until(l, 2, x, y, relu, INFINITY, from, to);
        else bf16_rows_until(l, 3, x, y, relu, INFINITY, from, to);
        return;
    }
    const int n = l->in;
    int8_t q[3][n];
    float scales[3];
    for (int k = 0; k < inputs; k++) scales[k] = quantize(l, x[k], q[k]);
    for (int j = from; j < to; j++) {
        const int8_t *row = l->q + (size_t)j * n;
        int32_t total[3];
        if (inputs <= 2) qdots(row, q[0], inputs > 1 ? q[1] : NULL, n, &total[0], &total[1]);
        else {
            QVec sums[3] = {0};
            int i = 0;
            for (; i + 16 <= n; i += 16) {
                QVec w = qload(row+i), lo = qlow(w), hi = qhigh(w);
                for (int k = 0; k < 3; k++) sums[k] = qadd(sums[k], qproducts(qload(q[k]+i), lo, hi));
            }
            for (int k = 0; k < 3; k++) total[k] = qsum(sums[k]);
            for (; i < n; i++) for (int k = 0; k < 3; k++) total[k] += row[i]*q[k][i];
        }
        for (int k = 0; k < inputs; k++) {
            float value = l->b[j] + scales[k] * l->scale[j] * total[k];
            y[k][j] = relu && value < 0 ? 0 : value;
        }
    }
}
static int split_layer(const Linear *l) {
    if (!split_rows || !(l->bf16 || l->q) || l->out < 64) return -1;
    for (int i = 0; i < large_count; i++) if (large[i] == l) return i;
    return -1;
}
static void split_affine(const Linear *l, int layer, int inputs, const float *const x[], float *const y[], int relu) {
    int cut = ((int)(l->out * split_local) + 2) & ~3;
    if (cut < 4) cut = 4;
    if (cut > l->out - 4) cut = l->out - 4;
    rows_post(layer, inputs, x[0], inputs > 1 ? x[1] : NULL, inputs > 2 ? x[2] : NULL, l->in, cut, l->out, relu);
    matrix_rows(l, inputs, x, y, relu, 0, cut);
    rows_wait(y[0], inputs > 1 ? y[1] : NULL, inputs > 2 ? y[2] : NULL, cut, l->out);
}

static int affine_until(const Linear *l,const float *x,float *y,int relu,double deadline) {
    if (l->bf16) return bf16_affine_until(l, 1, &x, &y, relu, deadline);
    if (l->q) {
        int8_t q[l->in];
        float scale = quantize(l, x, q);
        for (int j = 0; j < l->out; j++) {
            if (deadline!=INFINITY && j%4==0 && optional_now(PUBLIC_ROWS)>=deadline) return 0;
            int32_t sum;
            qdots(l->q + (size_t)j * l->in, q, NULL, l->in, &sum, NULL);
            float v = l->b[j] + scale * l->scale[j] * sum;
            y[j] = relu && v < 0 ? 0 : v;
        }
        return 1;
    }
    for (int j = 0; j < l->out; j++) {
        if (deadline!=INFINITY && j%4==0 && optional_now(PUBLIC_ROWS)>=deadline) return 0;
        float v = l->b[j] + dot(x, l->w + (size_t)j * l->in, l->in);
        y[j] = relu && v < 0 ? 0 : v;
    }
    return 1;
}
static void affine(const Linear *l,const float *x,float *y,int relu) {
    int layer = split_layer(l);
    if (layer >= 0) { split_affine(l, layer, 1, &x, &y, relu); return; }
    affine_until(l,x,y,relu,INFINITY);
}
/* Two inputs through the same matrix: each weight row is read once while it is in cache. */
static int affine2_until(const Linear *l, const float *x0, const float *x1, float *y0, float *y1,
                         int relu, double deadline) {
    if (deadline!=INFINITY && optional_now(PUBLIC_SETUP)>=deadline) return 0;
    if (l->bf16) {
        const float *x[] = {x0, x1};
        float *y[] = {y0, y1};
        return bf16_affine_until(l, 2, x, y, relu, deadline);
    }
    if (l->q) {
        int8_t q0[l->in], q1[l->in];
        float s0 = quantize(l, x0, q0), s1 = quantize(l, x1, q1);
        for (int j = 0; j < l->out; j++) {
            if (deadline!=INFINITY && j%4==0 && optional_now(PUBLIC_ROWS)>=deadline) return 0;
            int32_t sum0, sum1;
            qdots(l->q + (size_t)j * l->in, q0, q1, l->in, &sum0, &sum1);
            float a = l->b[j] + s0 * l->scale[j] * sum0, b = l->b[j] + s1 * l->scale[j] * sum1;
            y0[j] = relu && a < 0 ? 0 : a; y1[j] = relu && b < 0 ? 0 : b;
        }
        return 1;
    }
    for (int j = 0; j < l->out; j++) {
        if (deadline!=INFINITY && j%4==0 && optional_now(PUBLIC_ROWS)>=deadline) return 0;
        const float *row = l->w + (size_t)j * l->in;
        float a = l->b[j] + dot(x0, row, l->in), b = l->b[j] + dot(x1, row, l->in);
        y0[j] = relu && a < 0 ? 0 : a; y1[j] = relu && b < 0 ? 0 : b;
    }
    return 1;
}
static void affine2(const Linear *l, const float *x0, const float *x1, float *y0, float *y1, int relu) {
    int layer = split_layer(l);
    if (layer >= 0) {
        const float *x[] = {x0, x1};
        float *y[] = {y0, y1};
        split_affine(l, layer, 2, x, y, relu);
        return;
    }
    affine2_until(l,x0,x1,y0,y1,relu,INFINITY);
}
/* The first input is private, the other two public. Share each SIMD load
 * (and its sign extension) before advancing to the next group of weights. */
static void affine3(const Linear *l, const float x[3][l->in], float y[3][l->out], int relu) {
    const int n = l->in;
    int layer = split_layer(l);
    if (layer >= 0) {
        const float *src[] = {x[0], x[1], x[2]};
        float *dst[] = {y[0], y[1], y[2]};
        split_affine(l, layer, 3, src, dst, relu);
        return;
    }
    if (l->bf16) {
        const float *src[] = {x[0], x[1], x[2]};
        float *dst[] = {y[0], y[1], y[2]};
        bf16_affine_until(l, 3, src, dst, relu, INFINITY);
        return;
    }
    if (l->q) {
        int8_t q[3][n];
        float scales[3];
        for (int k = 0; k < 3; k++) scales[k] = quantize(l, x[k], q[k]);
        for (int j = 0; j < l->out; j++) {
            const int8_t *row = l->q + (size_t)j*n;
            QVec sums[3] = {0};
            int i = 0;
            for (; i + 16 <= n; i += 16) {
                QVec w = qload(row+i), lo = qlow(w), hi = qhigh(w);
                for (int k = 0; k < 3; k++)
                    sums[k] = qadd(sums[k], qproducts(qload(q[k]+i), lo, hi));
            }
            int32_t total[3];
            for (int k = 0; k < 3; k++) total[k] = qsum(sums[k]);
            for (; i < n; i++) {
                int w = row[i];
                for (int k = 0; k < 3; k++) total[k] += w*q[k][i];
            }
            for (int k = 0; k < 3; k++) {
                float value = l->b[j] + scales[k]*l->scale[j]*total[k];
                y[k][j] = relu && value < 0 ? 0 : value;
            }
        }
        return;
    }
    for (int j = 0; j < l->out; j++) {
        const float *row = l->w + (size_t)j*n;
        /* Match dot()'s four accumulators and summation order. */
        v128_t sums[3][4] = {0};
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            for (int part = 0; part < 4; part++) {
                int at = i + 4*part;
                v128_t w = wasm_v128_load(row+at);
                for (int k = 0; k < 3; k++)
                    sums[k][part] = wasm_f32x4_add(sums[k][part], wasm_f32x4_mul(w, wasm_v128_load(x[k]+at)));
            }
        }
        float total[3];
        for (int k = 0; k < 3; k++) {
            v128_t v = wasm_f32x4_add(wasm_f32x4_add(sums[k][0], sums[k][1]),
                                      wasm_f32x4_add(sums[k][2], sums[k][3]));
            float lanes[4];
            memcpy(lanes, &v, sizeof lanes);
            total[k] = (lanes[0]+lanes[1]) + (lanes[2]+lanes[3]);
        }
        for (; i < n; i++) {
            float w = row[i];
            for (int k = 0; k < 3; k++) total[k] += w*x[k][i];
        }
        for (int k = 0; k < 3; k++) {
            float value = l->b[j] + total[k];
            y[k][j] = relu && value < 0 ? 0 : value;
        }
    }
}
static void gated_norm(const Block *k, const float *x, float *h) {
    int n = net.width;
    double m = 0, v = 0;
    for (int i = 0; i < n; i++) m += x[i];
    m /= n;
    for (int i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
    float inv = 1.0f / sqrtf((float)(v / n) + 1e-5f);
    for (int i = 0; i < n; i++) {
        float ln = ((float)(x[i] - m)) * inv * k->lnw[i] + k->lnb[i];
        h[i] = x[i] + (*k->gate) * (ln - x[i]);
    }
}
static void blocks2(Block *bs, int count, float *x0, float *x1, float *h0, float *h1, float *a0, float *a1) {
    for (int k = 0; k < count; k++) {
        const float *in0 = x0, *in1 = x1;
        if (net.gated) { gated_norm(&bs[k], x0, h0); gated_norm(&bs[k], x1, h1); in0 = h0; in1 = h1; }
        affine2(&bs[k].a, in0, in1, a0, a1, 1);
        affine2(&bs[k].b, a0, a1, h0, h1, 0);
        for (int i = 0; i < net.width; i++) { x0[i] += h0[i]; x1[i] += h1[i]; }
    }
}
static void blocks1(Block *bs, int count, float *x, float *h, float *a) {
    for (int k = 0; k < count; k++) {
        const float *in = x;
        if (net.gated) { gated_norm(&bs[k], x, h); in = h; }
        affine(&bs[k].a, in, a, 1); affine(&bs[k].b, a, h, 0);
        for (int i = 0; i < net.width; i++) x[i] += h[i];
    }
}
static void normalize(int key,const double *x,float *out,int n) {
    for (int i=0;i<n;i++) out[i]=((float)x[i]-net.mean[key][i]) *
        (1.0f/sqrtf(fmaxf(net.var[key][i],1e-4f)));
}

static void encode_map(void) {
    const int mw = net.mw;
    float neighbors[9*(mw > 6 ? mw : 6)];
    const int dilation[] = {1, 1, 2, 4};
    for (int l = 0; l < 4; l++) {
        int ch = l ? mw : 6;
        for (int x = 0; x < W; x++) for (int y = 0; y < H; y++) {
            int index = 0;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                int xx = x + dx*dilation[l], yy = y + dy*dilation[l];
                for (int k = 0; k < ch; k++)
                    neighbors[index++] = xx < 0 || xx >= W || yy < 0 || yy >= H ? 0 :
                        (l ? net.encoded[(xx*H+yy)*mw+k] : (float)obs.maze[k][yy][xx]);
            }
            int offset = (x*H+y)*mw;
            float *dst = net.scratch + offset;
            affine(&net.map[l], neighbors, dst, 0);
            for (int k = 0; k < mw; k++)
                dst[k] = fmaxf(0, dst[k] + (l ? net.encoded[offset+k] : 0));
        }
        float *old = net.encoded;
        net.encoded = net.scratch;
        net.scratch = old;
    }
    map_cached = 1;
}

static int fill_pair_tail(int seat, float *avg,double deadline) {
    const int bw = net.bw;
    float *maxima = avg+bw;
    memset(avg, 0, 2*bw*sizeof(float));
    int count = 0;
    for (int i = 0; i < B; i++) {
        if (!obs.mask[seat][i]) continue;
        if (deadline!=INFINITY && optional_now(PUBLIC_SETUP)>=deadline) return 0;
        float row[KF_BUL], projected[bw], pooled[bw];
        normalize(4, obs.bullets[seat][i], row, KF_BUL);
        affine(&net.project, row, projected, 1);
        affine(&net.pool, projected, pooled, 1);
        ++count;
        for (int k = 0; k < bw; k++) {
            avg[k] += pooled[k];
            maxima[k] = fmaxf(maxima[k], pooled[k]);
        }
    }
    if (count) for (int k = 0; k < bw; k++) avg[k] /= count;
    normalize(2, obs.rel[seat], maxima+bw, KF_REL);
    normalize(3, obs.glob, maxima+bw+KF_REL, 6);
    return 1;
}

static int public_outputs(const float *own,const float *peer,double deadline) {
    if (matrix_root && !affine_until(&net.actor,peer,peer_logits,0,deadline)) return 0;
    float u[2], raw[2][4];
    if (!affine2_until(&net.utility,own,peer,&u[0],&u[1],0,deadline) ||
        !affine2_until(&net.outcome,own,peer,raw[0],raw[1],0,deadline)) return 0;
    evaluation[4] = tanhf((u[0]-u[1])*0.5f);
    const int swap[] = {1, 0, 2, 3};
    float peak = -INFINITY, sum = 0;
    for (int i = 0; i < 4; i++) {
        evaluation[i] = (raw[0][i] + raw[1][swap[i]])*0.5f;
        peak = fmaxf(peak, evaluation[i]);
    }
    for (int i = 0; i < 4; i++) sum += (evaluation[i] = expf(evaluation[i]-peak));
    for (int i = 0; i < 4; i++) evaluation[i] /= sum;
    return 1;
}

static int search_heads(int seat, double deadline) {
    const int w=net.width;
    float *own=net.public_pair, peer[net.pair.in], z[2][w], h[2][w], a[2][w];
    for (int i=0;i<w;i++) {
        own[i]+=net.unknown[i];
        peer[i]=own[w+i];
        peer[w+i]=own[i];
    }
    if (!fill_pair_tail(1-seat,peer+2*w,deadline)) return 0;
    if (!affine2_until(&net.pair,own,peer,z[0],z[1],1,deadline)) return 0;
    for (int j=0;j<net.pair_blocks;j++) {
        const Block *b=&net.pairb[j];
        if (deadline!=INFINITY && optional_now(PUBLIC_SETUP)>=deadline) return 0;
        if (net.gated) for (int s=0;s<2;s++) gated_norm(b,z[s],h[s]);
        if (!affine2_until(&b->a,net.gated ? h[0] : z[0],net.gated ? h[1] : z[1],
                           a[0],a[1],1,deadline) ||
            !affine2_until(&b->b,a[0],a[1],h[0],h[1],0,deadline)) return 0;
        for (int s=0;s<2;s++) for (int i=0;i<w;i++) z[s][i]+=h[s][i];
    }
    if (optional_now(PUBLIC_SETUP)>=deadline) return 0;
    return public_outputs(z[0],z[1],deadline) && optional_now(CONTROL)<deadline;
}

static void forward_heads(int seat, const float *pair, const float *private_code) {
    const int w = net.width, n = net.pair.in;
    float inputs[3][n], hidden[3][w], h[3][w], a[3][w];
    memcpy(inputs[0], pair, n*sizeof(float));
    memcpy(inputs[1], pair, n*sizeof(float));
    for (int i = 0; i < w; i++) {
        inputs[0][i] += private_code[i];
        inputs[1][i] += net.unknown[i];
        inputs[2][i] = pair[w+i];
        inputs[2][w+i] = inputs[1][i];
    }
    fill_pair_tail(1-seat, inputs[2]+2*w,INFINITY);
    affine3(&net.pair, inputs, hidden, 1);
    for (int j = 0; j < net.pair_blocks; j++) {
        const Block *block = &net.pairb[j];
        if (net.gated)
            for (int k = 0; k < 3; k++) gated_norm(block, hidden[k], h[k]);
        affine3(&block->a, net.gated ? h : hidden, a, 1);
        affine3(&block->b, a, h, 0);
        for (int k = 0; k < 3; k++)
            for (int i = 0; i < w; i++) hidden[k][i] += h[k][i];
    }
    affine(&net.actor, hidden[0], logits, 0);
    public_outputs(hidden[1],hidden[2],INFINITY);
}

static void forward(int seat,int save_public) {
    if (!map_cached) encode_map();
    const int width = net.width, mw = net.mw;
    float seat_input[2][KF_PUB+mw], pair[net.pair.in], hidden[width];
    float h[2][width], a[2][width], private_code[32], pr[6];
    for (int s = 0; s < 2; s++) {
        normalize(0, obs.pub[s], seat_input[s], KF_PUB);
        memcpy(seat_input[s]+KF_PUB, net.encoded+(int)obs.cell[s]*mw, mw*sizeof(float));
    }
    affine2(&net.seat, seat_input[seat], seat_input[1-seat], pair, pair+width, 1);
    blocks2(net.seatb, net.seat_blocks, pair, pair+width, h[0], h[1], a[0], a[1]);
    normalize(1, obs.priv[seat], pr, 6);
    affine(&net.pr[0], pr, private_code, 1);
    affine(&net.pr[1], private_code, hidden, 0);
    for (int i = 0; i < width; i++) pair[width+i] += net.unknown[i];
    fill_pair_tail(seat, pair+2*width,INFINITY);
    if (use_heads) {
        forward_heads(seat, pair, hidden);
        return;
    }
    if (save_public) memcpy(net.public_pair,pair,sizeof pair);
    for (int i = 0; i < width; i++) pair[i] += hidden[i];
    affine(&net.pair, pair, hidden, 1);
    blocks1(net.pairb, net.pair_blocks, hidden, h[0], a[0]);
    affine(&net.actor, hidden, logits, 0);
}

/* A shared uniform draw couples the shadow sample and the filtered policy.
 * Subtract the best eligible logit even when the veto removed the peak. */
static int policy_button(int veto,int greedy,double temperature,double uniform) {
    int best=-1,last=0;
    for (int i=0;i<18;i++) if (!(veto & (1<<i))) {
        if (best<0 || logits[i]>logits[best]) best=i;
        last=i;
    }
    if (greedy || temperature==0) return best;
    double mass[18],sum=0;
    for (int i=0;i<18;i++) if (!(veto & (1<<i))) {
        mass[i]=exp(((double)logits[i]-logits[best])/temperature);
        sum+=mass[i];
    }
    double draw=uniform*sum;
    for (int i=0;i<last;i++) if (!(veto & (1<<i))) {
        if (draw<mass[i]) return i;
        draw-=mass[i];
    }
    return last;
}
