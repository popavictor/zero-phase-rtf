/* zprt - real-time zero-phase IIR equalizer. See zprt.h. */
#include "zprt.h"
#include <math.h>
#include <string.h>

#ifdef ZP_USE_DOUBLE
#define ZP_TANH tanh
#define ZP_SQRT sqrt
#define ZP_LOG10 log10
#else
#define ZP_TANH tanhf
#define ZP_SQRT sqrtf
#define ZP_LOG10 log10f
#endif
/* Burg stops when the residual energy is below this fraction of the signal energy. */
#ifndef ZP_BURG_FLOOR
#if defined(ZP_USE_DOUBLE) || defined(ZP_LPC_DOUBLE)
#define ZP_BURG_FLOOR 1e-20
#else
#define ZP_BURG_FLOOR 1e-8
#endif
#endif

#ifdef ZP_DESIGN_FLOAT
typedef float zp_dfloat;
#define ZP_DTOL 1e-7f
#else
typedef double zp_dfloat;
#define ZP_DTOL 1e-15
#endif

#define ZP_LPC_GUARD 4.0     /* a predicted sample may not exceed 4x the window peak */

#if ZP_ENABLE_LPC
#if ZP_SHARED_WORK
#if defined(ZP_WORK_SECTION) && defined(__GNUC__)
/* e.g. -DZP_WORK_SECTION='".dtcmram_bss"' puts the scratch in the Daisy Seed's DTCM */
static zp_work_t zp_shared_work __attribute__((section(ZP_WORK_SECTION)));
#else
static zp_work_t zp_shared_work;
#endif
#define ZP_WORK(zp) (&zp_shared_work)
#else
#define ZP_WORK(zp) (&(zp)->work)
#endif
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------------------- */
/* biquad cascade (transposed direct form II), forward or time-reversed       */
/* ------------------------------------------------------------------------- */
/* One biquad step, transposed direct form II. Every implementation below uses exactly
 * these expressions, so all of them give bit-identical results when the compiler does not
 * fuse multiply-adds (-ffp-contract=off, implied by -std=c99 with gcc). With fusion the
 * compiler picks which products to fuse from the code layout, so individual roundings
 * may differ, as they do between any two compilers. */
#define ZP_BQ(c, s0, s1, x, y)                          \
    do {                                                \
        (y) = (c)[0] * (x) + (s0);                      \
        (s0) = (c)[1] * (x) - (c)[3] * (y) + (s1);      \
        (s1) = (c)[2] * (x) - (c)[4] * (y);             \
    } while (0)

/* G consecutive sections over one block, staggered: in step i section j works on sample
 * i - j, with the value section j-1 produced in step i-1. The G recursions are
 * independent within a step, so an in-order core (Cortex-M7, ESP32) overlaps their
 * floating-point latencies instead of waiting on one recursion at a time. b[i*st] is
 * sample i of the block (st = -1 for the time-reversed pass); processed in place.
 * Coefficients and states are copied into local arrays that the compiler keeps in
 * registers (the loops over j have a constant trip count and are unrolled). */
#define ZP_WAVE_STEP(j, smp)                                                         \
    do {                                                                             \
        zp_float xin_ = (j) == 0 ? b[(long)(smp) * st] : p[j], y_;                   \
        ZP_BQ(c[j], s0[j], s1[j], xin_, y_);                                         \
        if ((j) == G - 1) b[(long)(smp) * st] = y_; else p[(j) + 1] = y_;            \
    } while (0)

#define ZP_WAVE_FN(NAME, G_)                                                          \
static void NAME(const zp_float sos[][5], zp_float z[][2], zp_float *b, int n, long st) \
{                                                                                    \
    enum { G = G_ };                                                                 \
    zp_float c[G][5], s0[G], s1[G], p[G];                                            \
    int i, j, k;                                                                     \
    for (j = 0; j < G; j++) {                                                        \
        for (k = 0; k < 5; k++) c[j][k] = sos[j][k];                                 \
        s0[j] = z[j][0]; s1[j] = z[j][1]; p[j] = 0;                                  \
    }                                                                                \
    for (i = 0; i < G - 1 && i < n + G - 1; i++)          /* pipeline filling */     \
        for (j = G - 1; j >= 0; j--)                                                 \
            if (i - j >= 0 && i - j < n) ZP_WAVE_STEP(j, i - j);                     \
    for (; i < n; i++)                                    /* all sections busy */    \
        for (j = G - 1; j >= 0; j--) ZP_WAVE_STEP(j, i - j);                         \
    for (; i < n + G - 1; i++)                            /* pipeline draining */    \
        for (j = G - 1; j >= 0; j--)                                                 \
            if (i - j >= 0 && i - j < n) ZP_WAVE_STEP(j, i - j);                     \
    for (j = 0; j < G; j++) { z[j][0] = s0[j]; z[j][1] = s1[j]; }                    \
}

ZP_WAVE_FN(zp_wave1, 1)
ZP_WAVE_FN(zp_wave2, 2)
ZP_WAVE_FN(zp_wave3, 3)
ZP_WAVE_FN(zp_wave4, 4)

/* Two channels through the same G sections, staggered as above: each step does section j
 * of channel a and of channel b. Twice as many independent recursions per step as the
 * mono version, so smaller groups (ZP_STEREO_GROUP) suffice to hide the latencies. */
#define ZP_WAVE2_STEP(j, smp)                                                        \
    do {                                                                             \
        zp_float xa_ = (j) == 0 ? ba[(long)(smp) * st] : pa[j], ya_;                 \
        zp_float xb_ = (j) == 0 ? bb[(long)(smp) * st] : pb[j], yb_;                 \
        ZP_BQ(c[j], sa0[j], sa1[j], xa_, ya_);                                       \
        ZP_BQ(c[j], sb0[j], sb1[j], xb_, yb_);                                       \
        if ((j) == G - 1) { ba[(long)(smp) * st] = ya_; bb[(long)(smp) * st] = yb_; } \
        else { pa[(j) + 1] = ya_; pb[(j) + 1] = yb_; }                               \
    } while (0)

#define ZP_WAVE2_FN(NAME, G_)                                                         \
static void NAME(const zp_float sos[][5], zp_float za[][2], zp_float zb[][2],          \
                 zp_float *ba, zp_float *bb, int n, long st)                          \
{                                                                                    \
    enum { G = G_ };                                                                 \
    zp_float c[G][5], sa0[G], sa1[G], sb0[G], sb1[G], pa[G], pb[G];                  \
    int i, j, k;                                                                     \
    for (j = 0; j < G; j++) {                                                        \
        for (k = 0; k < 5; k++) c[j][k] = sos[j][k];                                 \
        sa0[j] = za[j][0]; sa1[j] = za[j][1]; sb0[j] = zb[j][0]; sb1[j] = zb[j][1];  \
        pa[j] = 0; pb[j] = 0;                                                        \
    }                                                                                \
    for (i = 0; i < G - 1 && i < n + G - 1; i++)                                     \
        for (j = G - 1; j >= 0; j--)                                                 \
            if (i - j >= 0 && i - j < n) ZP_WAVE2_STEP(j, i - j);                    \
    for (; i < n; i++)                                                               \
        for (j = G - 1; j >= 0; j--) ZP_WAVE2_STEP(j, i - j);                        \
    for (; i < n + G - 1; i++)                                                       \
        for (j = G - 1; j >= 0; j--)                                                 \
            if (i - j >= 0 && i - j < n) ZP_WAVE2_STEP(j, i - j);                    \
    for (j = 0; j < G; j++) {                                                        \
        za[j][0] = sa0[j]; za[j][1] = sa1[j]; zb[j][0] = sb0[j]; zb[j][1] = sb1[j];  \
    }                                                                                \
}

ZP_WAVE2_FN(zp_wave2ch1, 1)
#if ZP_STEREO_GROUP >= 2
ZP_WAVE2_FN(zp_wave2ch2, 2)
#endif

/* same as zp_cascade for two channels with identical coefficients */
static void zp_cascade2(const zp_float sos[][5], int K, zp_float za[][2], zp_float zb[][2],
                        const zp_float *ina, const zp_float *inb, zp_float *outa, zp_float *outb,
                        int n, int reverse)
{
    zp_float *ba = reverse ? outa + (n - 1) : outa, *bb = reverse ? outb + (n - 1) : outb;
    const long st = reverse ? -1 : 1;
    int i, k = 0, groups = (K + ZP_STEREO_GROUP - 1) / ZP_STEREO_GROUP;
    if (n <= 0) return;
    if (ina != outa) for (i = 0; i < n; i++) outa[i] = ina[i];
    if (inb != outb) for (i = 0; i < n; i++) outb[i] = inb[i];
    while (k < K) {
        int g = (K - k + groups - 1) / groups;
        groups--;
        (void)g;
#if ZP_STEREO_GROUP >= 2
        if (g >= 2) { zp_wave2ch2(sos + k, za + k, zb + k, ba, bb, n, st); k += 2; continue; }
#endif
        zp_wave2ch1(sos + k, za + k, zb + k, ba, bb, n, st);
        k += 1;
    }
}

static void zp_cascade(const zp_float sos[][5], int K, zp_float z[][2],
                       const zp_float *in, zp_float *out, int n, int reverse)
{
    /* Sections in groups of at most 4 (balanced: 5 -> 3+2, 7 -> 4+3), each group
     * staggered as above, in place in out[]. Same arithmetic per sample and section as
     * the textbook sample-by-sample loop (bit-identical without multiply-add fusion). */
    zp_float *b = reverse ? out + (n - 1) : out;
    const long st = reverse ? -1 : 1;
    int i, k = 0, groups = (K + 3) / 4;
    if (n <= 0) return;
    if (in != out)
        for (i = 0; i < n; i++) out[i] = in[i];
    while (k < K) {
        int g = (K - k + groups - 1) / groups;
        groups--;
        switch (g) {
        case 1: zp_wave1(sos + k, z + k, b, n, st); break;
        case 2: zp_wave2(sos + k, z + k, b, n, st); break;
        case 3: zp_wave3(sos + k, z + k, b, n, st); break;
        default: zp_wave4(sos + k, z + k, b, n, st); g = 4; break;
        }
        k += g;
    }
}

/* ------------------------------------------------------------------------- */
/* design-time linear algebra (small dense matrices, n = 2K <= ZP_NS)         */
/* ------------------------------------------------------------------------- */
typedef struct {
    zp_dfloat A[ZP_NS][ZP_NS], B[ZP_NS], C[ZP_NS], D;
    zp_dfloat X[ZP_NS][ZP_NS], L[ZP_NS][ZP_NS], T[ZP_NS][ZP_NS], S[ZP_NS][ZP_NS];
#if ZP_ENABLE_NN
    zp_dfloat Gd[ZP_NS][ZP_MAX_NN_RANK];
#endif
} zp_design_ws_t;

static void zp_matmul(zp_dfloat out[][ZP_NS], zp_dfloat a[][ZP_NS], zp_dfloat b[][ZP_NS], int n)
{
    int i, j, k;
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            zp_dfloat acc = 0;
            for (k = 0; k < n; k++) acc += a[i][k] * b[k][j];
            out[i][j] = acc;
        }
}

/* state space of the cascade, same layout as scipy.signal.sosfilt (see statespace.py) */
static void zp_build_ss(const zprt_t *zp, zp_design_ws_t *w)
{
    int K = zp->K, n = 2 * K, i, j;
    zp_dfloat g;
    memset(w->A, 0, sizeof(w->A));
    for (i = 0; i < K; i++) {
        zp_dfloat b0 = zp->sos[i][0], b1 = zp->sos[i][1], b2 = zp->sos[i][2];
        zp_dfloat a1 = zp->sos[i][3], a2 = zp->sos[i][4];
        zp_dfloat Bi0 = b1 - a1 * b0, Bi1 = b2 - a2 * b0;
        w->A[2 * i][2 * i] = -a1;      w->A[2 * i][2 * i + 1] = 1;
        w->A[2 * i + 1][2 * i] = -a2;  w->A[2 * i + 1][2 * i + 1] = 0;
        g = 1;
        for (j = i - 1; j >= 0; j--) {          /* C_j = [1 0] */
            w->A[2 * i][2 * j] = Bi0 * g;
            w->A[2 * i + 1][2 * j] = Bi1 * g;
            g *= zp->sos[j][0];
        }
        w->B[2 * i] = Bi0 * g;
        w->B[2 * i + 1] = Bi1 * g;
    }
    g = 1;
    for (j = K - 1; j >= 0; j--) {
        w->C[2 * j] = g; w->C[2 * j + 1] = 0;
        g *= zp->sos[j][0];
    }
    w->D = g;
    (void)n;
}

/* X = sum_m A^m (B C) A^m  by Smith doubling */
static void zp_solve_xz(zp_design_ws_t *w, int n)
{
    int i, j, it;
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            w->X[i][j] = w->B[i] * w->C[j];
            w->L[i][j] = w->A[i][j];
        }
    for (it = 0; it < 64; it++) {
        zp_dfloat tmax = 0, xmax = 1;
        zp_matmul(w->S, w->L, w->X, n);
        zp_matmul(w->T, w->S, w->L, n);
        for (i = 0; i < n; i++)
            for (j = 0; j < n; j++) {
                zp_dfloat t = w->T[i][j], x;
                w->X[i][j] += t;
                x = w->X[i][j];
                if (t < 0) t = -t;
                if (x < 0) x = -x;
                if (t > tmax) tmax = t;
                if (x > xmax) xmax = x;
            }
        if (tmax <= ZP_DTOL * xmax) break;
        zp_matmul(w->S, w->L, w->L, n);
        memcpy(w->L, w->S, sizeof(w->L));
    }
}

static void zp_update_design(zprt_t *zp)
{
    static zp_design_ws_t w;
    int n = 2 * zp->K, i, j;
    zp_build_ss(zp, &w);
    zp_solve_xz(&w, n);
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) zp->Xz[i][j] = (zp_float)w.X[i][j];
#if ZP_ENABLE_PSI
    {   // Psi[:, m] = A^m psi0,  psi0 = B*D + A Xz B  (same columns as G below)
        zp_dfloat v[ZP_NS], t[ZP_NS];
        int m;
        for (i = 0; i < n; i++) {
            zp_dfloat acc = 0;
            for (j = 0; j < n; j++) acc += w.X[i][j] * w.B[j];
            t[i] = acc;
        }
        for (i = 0; i < n; i++) {
            zp_dfloat acc = w.B[i] * w.D;
            for (j = 0; j < n; j++) acc += w.A[i][j] * t[j];
            v[i] = acc;
        }
        memset(zp->psi, 0, sizeof(zp->psi));
        for (m = 0; m < ZP_PSI_HORIZON; m++) {
            for (i = 0; i < n; i++) zp->psi[i >> 2][m][i & 3] = (zp_float)v[i];
            for (i = 0; i < n; i++) {
                zp_dfloat acc = 0;
                for (j = 0; j < n; j++) acc += w.A[i][j] * v[j];
                t[i] = acc;
            }
            memcpy(v, t, sizeof(v));
        }
    }
#endif
#if ZP_ENABLE_NN
    if (zp->nn) {                            // G = Psi U,  Psi[:, m] = A^m psi0
        const zp_nn_t *nn = zp->nn;
        zp_dfloat v[ZP_NS], t[ZP_NS];
        zp_dfloat (*Gd)[ZP_MAX_NN_RANK] = w.Gd;
        int m, r = nn->rank;
        for (i = 0; i < n; i++) {            // psi0 = B*D + A Xz B
            zp_dfloat acc = 0;
            for (j = 0; j < n; j++) acc += w.X[i][j] * w.B[j];
            t[i] = acc;
        }
        for (i = 0; i < n; i++) {
            zp_dfloat acc = w.B[i] * w.D;
            for (j = 0; j < n; j++) acc += w.A[i][j] * t[j];
            v[i] = acc;
            for (j = 0; j < r; j++) Gd[i][j] = 0;
        }
        for (m = 0; m < nn->P; m++) {
            const float *u = nn->U + (long)m * r;
            for (i = 0; i < n; i++)
                for (j = 0; j < r; j++) Gd[i][j] += v[i] * (zp_dfloat)u[j];
            for (i = 0; i < n; i++) {
                zp_dfloat acc = 0;
                for (j = 0; j < n; j++) acc += w.A[i][j] * v[j];
                t[i] = acc;
            }
            memcpy(v, t, sizeof(v));
        }
        for (i = 0; i < n; i++)
            for (j = 0; j < r; j++) zp->G[i][j] = (zp_float)Gd[i][j];
    }
#endif
}

/* ------------------------------------------------------------------------- */
/* public: setup                                                              */
/* ------------------------------------------------------------------------- */
unsigned zp_sizeof(void) { return (unsigned)sizeof(zprt_t); }
int zp_latency(const zprt_t *zp) { return zp->lookahead; }

void zp_reset(zprt_t *zp)
{
    memset(zp->zf, 0, sizeof(zp->zf));
    memset(zp->v_tail, 0, sizeof(zp->v_tail));
    memset(zp->old, 0, sizeof(zp->old));
    zp->have_old = 0;
#if ZP_ENABLE_LPC
    memset(zp->hist, 0, sizeof(zp->hist));
    zp->hist_pos = 0;
    memset(zp->a, 0, sizeof(zp->a));
    zp->a[0] = 1;
    zp->lpc_ratio = 1;
    zp->lpc_count = 0;
#if ZP_ENABLE_SPREAD
    zp->spread_phase = 0;
#endif
#endif
}

int zp_init(zprt_t *zp, int hop, int lookahead, int crossfade)
{
    int i;
    if (hop < 1 || hop > ZP_MAX_HOP || lookahead < 0 || lookahead > ZP_MAX_LOOKAHEAD) return -1;
    memset(zp, 0, sizeof(*zp));
    zp->hop = hop;
    zp->lookahead = lookahead;
    if (crossfade == 1) crossfade = hop / 2;             // default length: half a hop
    if (crossfade > hop) crossfade = hop;
    if (crossfade > lookahead) crossfade = lookahead;
    zp->xf = crossfade > 0 ? crossfade : 0;
    for (i = 0; i < zp->xf; i++) {
        double s = sin(0.5 * M_PI * (double)i / (double)zp->xf);
        zp->w_new[i] = (zp_float)(s * s);
    }
    zp->K = 1;
    zp->sos[0][0] = 1;                       // identity section until zp_set_sos
    zp->est = ZP_EST_ZIR;
#if ZP_ENABLE_LPC
    zp->lpc_order = ZP_MAX_LPC_ORDER < 32 ? ZP_MAX_LPC_ORDER : 32;
    zp->lpc_window = ZP_MAX_LPC_WINDOW;
    zp->lpc_horizon = ZP_MAX_HORIZON;
    zp->lpc_update_every = 1;
    zp->lpc_method = ZP_LPC_BURG;
#endif
    zp_reset(zp);
    zp_update_design(zp);
    return 0;
}

void zp_design_band(zp_float out5[5], zp_kind_t kind, double f0, double gain_db, double q, double fs)
{
    double A = pow(10.0, (0.5 * gain_db) / 40.0);       // half the dB gain: |H|^2 has gain_db
    double w0 = 2.0 * M_PI * f0 / fs, cw = cos(w0), sw = sin(w0), alpha = sw / (2.0 * q);
    double b0, b1, b2, a0, a1, a2, k;
    switch (kind) {
    case ZP_LOWSHELF:
        k = 2.0 * sqrt(A) * alpha;
        b0 = A * ((A + 1) - (A - 1) * cw + k); b1 = 2 * A * ((A - 1) - (A + 1) * cw);
        b2 = A * ((A + 1) - (A - 1) * cw - k);
        a0 = (A + 1) + (A - 1) * cw + k; a1 = -2 * ((A - 1) + (A + 1) * cw);
        a2 = (A + 1) + (A - 1) * cw - k;
        break;
    case ZP_HIGHSHELF:
        k = 2.0 * sqrt(A) * alpha;
        b0 = A * ((A + 1) + (A - 1) * cw + k); b1 = -2 * A * ((A - 1) + (A + 1) * cw);
        b2 = A * ((A + 1) + (A - 1) * cw - k);
        a0 = (A + 1) - (A - 1) * cw + k; a1 = 2 * ((A - 1) - (A + 1) * cw);
        a2 = (A + 1) - (A - 1) * cw - k;
        break;
    case ZP_LOWPASS:
        b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = (1 - cw) / 2;
        a0 = 1 + alpha; a1 = -2 * cw; a2 = 1 - alpha;
        break;
    case ZP_HIGHPASS:
        b0 = (1 + cw) / 2; b1 = -(1 + cw); b2 = (1 + cw) / 2;
        a0 = 1 + alpha; a1 = -2 * cw; a2 = 1 - alpha;
        break;
    case ZP_PEAK:
    default:
        b0 = 1 + alpha * A; b1 = -2 * cw; b2 = 1 - alpha * A;
        a0 = 1 + alpha / A; a1 = -2 * cw; a2 = 1 - alpha / A;
        break;
    }
    out5[0] = (zp_float)(b0 / a0); out5[1] = (zp_float)(b1 / a0); out5[2] = (zp_float)(b2 / a0);
    out5[3] = (zp_float)(a1 / a0); out5[4] = (zp_float)(a2 / a0);
}

int zp_set_sos(zprt_t *zp, const zp_float *sos5, int K)
{
    int k;
    if (K < 1 || K > ZP_MAX_SECTIONS) return -1;
    if (K != zp->K) memset(zp->zf, 0, sizeof(zp->zf));
    zp->K = K;
    for (k = 0; k < K; k++) memcpy(zp->sos[k], sos5 + 5 * k, 5 * sizeof(zp_float));
    zp_update_design(zp);
    return 0;
}

void zp_set_reference(zprt_t *zp, int on) { zp->ref = on ? 1 : 0; zp_reset(zp); }

void zp_set_estimator(zprt_t *zp, zp_est_t est)
{
    int e = (int)est;
#if ZP_ENABLE_NN
    if (e == ZP_EST_NN && !zp->nn) e = ZP_EST_LPC;      // no model attached
#else
    if (e == ZP_EST_NN) e = ZP_EST_LPC;
#endif
#if !ZP_ENABLE_LPC
    if (e == ZP_EST_LPC) e = ZP_EST_ZIR;
#endif
    zp->est = e;
}

#if ZP_ENABLE_LPC
int zp_config_lpc(zprt_t *zp, int order, int window, int horizon, int update_every, zp_lpc_method_t method)
{
    if (order < 1 || order > ZP_MAX_LPC_ORDER || window <= order || window > ZP_MAX_LPC_WINDOW ||
        horizon < 1 || horizon > ZP_MAX_HORIZON || update_every < 1)
        return -1;
#if ZP_ENABLE_NN
    if (zp->nn && horizon != zp->nn->P) return -2;
#endif
    zp->lpc_order = order; zp->lpc_window = window; zp->lpc_horizon = horizon;
    zp->lpc_update_every = update_every; zp->lpc_method = (int)method;
    zp->lpc_count = 0;
#if ZP_ENABLE_SPREAD
    zp->spread_phase = 0;
#endif
    return 0;
}
#endif

#if ZP_ENABLE_NN
int zp_attach_nn(zprt_t *zp, const zp_nn_t *nn)
{
    int l;
    if (!nn) { zp->nn = 0; return 0; }
    if (nn->P > ZP_MAX_HORIZON || nn->rank > ZP_MAX_NN_RANK || nn->n_layers > ZP_MAX_NN_LAYERS) return -1;
    for (l = 0; l <= nn->n_layers; l++)
        if (nn->sizes[l] > ZP_MAX_NN_WIDTH) return -1;
    if (nn->sizes[0] != 2 * nn->rank + 2 || nn->sizes[nn->n_layers] != nn->rank) return -1;
    if (nn->lpc_order > ZP_MAX_LPC_ORDER || nn->lpc_window > ZP_MAX_LPC_WINDOW) return -1;
    zp->nn = nn;
    zp->lpc_horizon = nn->P;
    zp->lpc_order = nn->lpc_order;
    zp->lpc_window = nn->lpc_window;
    zp->lpc_method = ZP_LPC_BURG;
    zp->lpc_count = 0;
    zp_update_design(zp);
    return 0;
}
#endif

/* ------------------------------------------------------------------------- */
/* linear prediction                                                          */
/* ------------------------------------------------------------------------- */
#if ZP_ENABLE_LPC
/* ---- reference path (first implementation, kept for speed comparisons) ---- */
static void zp_burg_ref(zprt_t *zp, zp_work_t *w, const zp_float *x, int N, int p)
{
    zp_lfloat *f = w->wf, *b = w->wb, *a = zp->a;
    zp_lfloat tmp[ZP_MAX_LPC_ORDER + 1];
    zp_lfloat e0 = 0, ratio = 1;
    int n, m, i;
    for (n = 0; n < N; n++) { f[n] = x[n]; b[n] = x[n]; e0 += f[n] * f[n]; }
    a[0] = 1;
    for (i = 1; i <= p; i++) a[i] = 0;
    if (e0 > 0) {
        for (m = 1; m <= p; m++) {
            zp_lfloat num = 0, den = 0, k;
            for (n = m; n < N; n++) {
                zp_lfloat ff = f[n], bb = b[n - 1];
                num += ff * bb;
                den += ff * ff + bb * bb;
            }
            if (den <= (zp_lfloat)(2.0 * ZP_BURG_FLOOR) * e0) break;   // only rounding noise left
            k = (zp_lfloat)-2 * num / den;
            for (i = 1; i < m; i++) tmp[i] = a[i] + k * a[m - i];
            for (i = 1; i < m; i++) a[i] = tmp[i];
            a[m] = k;
            ratio *= (1 - k * k);
            if (ratio < 0) ratio = 0;
            for (n = N - 1; n >= m; n--) {
                zp_lfloat ff = f[n], bb = b[n - 1];
                f[n] = ff + k * bb;
                b[n] = bb + k * ff;
            }
        }
    }
    zp->lpc_ratio = (zp_float)ratio;
}

static void zp_autocorr_ref(zprt_t *zp, zp_work_t *w, const zp_float *x, int N, int p)
{
    zp_lfloat *xw = w->wf, *a = zp->a;
    zp_lfloat r[ZP_MAX_LPC_ORDER + 1], tmp[ZP_MAX_LPC_ORDER + 1], err, ratio = 1;
    int n, k, i;
    {   /* Hann window (numpy.hanning). cos(n*d) by rotation: no libm call and no double
           arithmetic per sample (matters on single-precision FPUs: ESP32, Cortex-M4F). */
        const zp_lfloat cd = (zp_lfloat)cos(2.0 * M_PI / (double)(N - 1));
        const zp_lfloat sd = (zp_lfloat)sin(2.0 * M_PI / (double)(N - 1));
        zp_lfloat c = 1, sn = 0, t;
        for (n = 0; n < N; n++) {
            xw[n] = (zp_lfloat)x[n] * ((zp_lfloat)0.5 - (zp_lfloat)0.5 * c);
            t = c * cd - sn * sd;
            sn = sn * cd + c * sd;
            c = t;
        }
    }
    for (k = 0; k <= p; k++) {
        zp_lfloat acc = 0;
        for (n = 0; n < N - k; n++) acc += xw[n] * xw[n + k];
        r[k] = acc;
    }
    a[0] = 1;
    for (i = 1; i <= p; i++) a[i] = 0;
    if (r[0] > 0) {
        r[0] *= (zp_lfloat)(1.0 + 1e-5);                 // white-noise correction
        err = r[0];
        for (i = 1; i <= p; i++) {
            zp_lfloat acc = r[i], kk;
            for (k = 1; k < i; k++) acc += a[k] * r[i - k];
            kk = -acc / err;
            if (!(kk > (zp_lfloat)-1 && kk < (zp_lfloat)1)) break;   // rounding: keep the lower-order model
            for (k = 1; k < i; k++) tmp[k] = a[k] + kk * a[i - k];
            for (k = 1; k < i; k++) a[k] = tmp[k];
            a[i] = kk;
            err *= (1 - kk * kk);
            ratio *= (1 - kk * kk);
            if (err <= 0) break;
        }
    }
    zp->lpc_ratio = (zp_float)ratio;
}

/* x^(m), m = 0..P-1: free response of 1/A(z) continuing the history */
static void zp_predict_ref(zprt_t *zp, zp_work_t *w)
{
    const zp_float *h = zp->hist + zp->hist_pos + ZP_HIST_LEN;   // h[-1] is the newest sample
    zp_float *xp = w->xpred;
    const zp_lfloat *a = zp->a;
    const zp_float *win = h - zp->lpc_window;
    zp_float lim = 0;
    int p = zp->lpc_order, P = zp->lpc_horizon, m, k, bad = 0;
    if (zp->lpc_count % zp->lpc_update_every == 0) {
        if (zp->lpc_method == ZP_LPC_AUTOCORR) zp_autocorr_ref(zp, w, win, zp->lpc_window, p);
        else zp_burg_ref(zp, w, win, zp->lpc_window, p);
    }
    zp->lpc_count++;
    for (m = 0; m < zp->lpc_window; m++) {
        zp_float v = win[m] < 0 ? -win[m] : win[m];
        if (v > lim) lim = v;
    }
    lim *= (zp_float)ZP_LPC_GUARD;
    for (m = 0; m < P; m++) {
        zp_lfloat acc = 0;
        for (k = 1; k <= p; k++) {
            int j = m - k;
            acc -= a[k] * (zp_lfloat)(j >= 0 ? xp[j] : h[j]);
        }
        xp[m] = (zp_float)acc;
        if (!(xp[m] <= lim && xp[m] >= -lim)) { bad = 1; break; }   // runaway or NaN
    }
    if (bad)                                             // discard: estimate falls back to ZIR
        for (m = 0; m < P; m++) xp[m] = 0;
}

/* exact backward state at the edge given the predicted input in w->xpred (destroyed):
   the predicted future is filtered by the cascade and then by the time-reversed cascade */
static void zp_future_to_state(zprt_t *zp, zp_work_t *w, zp_float s[][2])
{
    zp_float zt[ZP_MAX_SECTIONS][2];
    int K = zp->K, n = 2 * K, i, j, P = zp->lpc_horizon;
    for (i = 0; i < K; i++) { zt[i][0] = zp->zf[i][0]; zt[i][1] = zp->zf[i][1]; }
    zp_cascade((const zp_float (*)[5])zp->sos, K, zt, w->xpred, w->xpred, P, 0);
    for (i = 0; i < n; i++) {
        zp_float acc = 0;
        for (j = 0; j < n; j++) acc += zp->Xz[i][j] * zt[j / 2][j % 2];
        s[i / 2][i % 2] = acc;
    }
    zp_cascade((const zp_float (*)[5])zp->sos, K, s, w->xpred, w->xpred, P, 1);
}

/* ---- optimised path ---- */
/* Burg with the update of order m and the sums of order m+1 in one pass over the window
   (the reference makes two passes per order), and split accumulators, so that the sums
   are not one long chain of dependent additions. Same model up to rounding. */
static void zp_burg_opt(zprt_t *zp, zp_work_t *w, const zp_float *x, int N, int p)
{
    zp_lfloat *f = w->wf, *b = w->wb, *a = zp->a;
    zp_lfloat tmp[ZP_MAX_LPC_ORDER + 1];
    zp_lfloat e0 = 0, e1 = 0, ratio = 1, num = 0, den = 0, n0 = 0, n1 = 0, d0 = 0, d1 = 0;
    int n, m, i;
    a[0] = 1;
    for (i = 1; i <= p; i++) a[i] = 0;
    f[0] = b[0] = x[0];
    e0 = (zp_lfloat)x[0] * (zp_lfloat)x[0];
    for (n = 1; n < N; n++) {                         // copy, energy, sums of order 1
        zp_lfloat xn = x[n], xm = f[n - 1];
        f[n] = xn; b[n] = xn;
        if (n & 1) { e1 += xn * xn; n1 += xn * xm; d1 += xm * xm; }
        else       { e0 += xn * xn; n0 += xn * xm; d0 += xm * xm; }
    }
    e0 += e1;
    num = n0 + n1;
    den = (e0 - f[0] * f[0]) + (d0 + d1);              // sum f[n]^2 (n>=1) + b[n-1]^2
    if (e0 > 0) {
        for (m = 1; m <= p; m++) {
            zp_lfloat k, bpo, bnp, s0 = 0, s1 = 0, q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            if (den <= (zp_lfloat)(2.0 * ZP_BURG_FLOOR) * e0) break;   // only rounding noise left
            k = (zp_lfloat)-2 * num / den;
            for (i = 1; i < m; i++) tmp[i] = a[i] + k * a[m - i];
            for (i = 1; i < m; i++) a[i] = tmp[i];
            a[m] = k;
            ratio *= (1 - k * k);
            if (ratio < 0) ratio = 0;
            if (m == p) break;
            /* f[n] += k b_old[n-1], b[n] = b_old[n-1] + k f_old[n] for n >= m, ascending;
               bpo = old b[n-1], bnp = new b[n-1] (for the sums of order m+1, n >= m+1) */
            bpo = b[m - 1];
            {
                zp_lfloat ff = f[m], bo = b[m];
                f[m] = ff + k * bpo;
                bnp = bpo + k * ff;
                b[m] = bnp;
                bpo = bo;
            }
            for (n = m + 1; n + 1 < N; n += 2) {
                zp_lfloat ff0 = f[n], bo0 = b[n], ff1 = f[n + 1], bo1 = b[n + 1];
                zp_lfloat fn0 = ff0 + k * bpo, bn0 = bpo + k * ff0;
                zp_lfloat fn1 = ff1 + k * bo0, bn1 = bo0 + k * ff1;
                f[n] = fn0; b[n] = bn0; f[n + 1] = fn1; b[n + 1] = bn1;
                s0 += fn0 * bnp; q0 += fn0 * fn0; q1 += bnp * bnp;
                s1 += fn1 * bn0; q2 += fn1 * fn1; q3 += bn0 * bn0;
                bpo = bo1; bnp = bn1;
            }
            for (; n < N; n++) {
                zp_lfloat ff = f[n], bo = b[n];
                zp_lfloat fn = ff + k * bpo, bn = bpo + k * ff;
                f[n] = fn; b[n] = bn;
                s0 += fn * bnp; q0 += fn * fn; q1 += bnp * bnp;
                bpo = bo; bnp = bn;
            }
            num = s0 + s1;
            den = (q0 + q2) + (q1 + q3);
        }
    }
    zp->lpc_ratio = (zp_float)ratio;
}

/* Levinson-Durbin recursion with white-noise correction; r is modified (r[0]). */
static void zp_levinson_opt(zprt_t *zp, zp_lfloat *r, int p)
{
    zp_lfloat *a = zp->a;
    zp_lfloat tmp[ZP_MAX_LPC_ORDER + 1], err, ratio = 1;
    int k, i;
    a[0] = 1;
    for (i = 1; i <= p; i++) a[i] = 0;
    if (r[0] > 0) {
        r[0] *= (zp_lfloat)(1.0 + 1e-5);                 // white-noise correction
        err = r[0];
        for (i = 1; i <= p; i++) {
            zp_lfloat acc = r[i], kk;
            for (k = 1; k < i; k++) acc += a[k] * r[i - k];
            kk = -acc / err;
            if (!(kk > (zp_lfloat)-1 && kk < (zp_lfloat)1)) break;
            for (k = 1; k < i; k++) tmp[k] = a[k] + kk * a[i - k];
            for (k = 1; k < i; k++) a[k] = tmp[k];
            a[i] = kk;
            err *= (1 - kk * kk);
            ratio *= (1 - kk * kk);
            if (err <= 0) break;
        }
    }
    zp->lpc_ratio = (zp_float)ratio;
}

/* autocorrelation method with four partial sums per lag */
static void zp_autocorr_opt(zprt_t *zp, zp_work_t *w, const zp_float *x, int N, int p)
{
    zp_lfloat *xw = w->wf;
    zp_lfloat r[ZP_MAX_LPC_ORDER + 1];
    int n, k;
    {   /* Hann window as in the reference */
        const zp_lfloat cd = (zp_lfloat)cos(2.0 * M_PI / (double)(N - 1));
        const zp_lfloat sd = (zp_lfloat)sin(2.0 * M_PI / (double)(N - 1));
        zp_lfloat c = 1, sn = 0, t;
        for (n = 0; n < N; n++) {
            xw[n] = (zp_lfloat)x[n] * ((zp_lfloat)0.5 - (zp_lfloat)0.5 * c);
            t = c * cd - sn * sd;
            sn = sn * cd + c * sd;
            c = t;
        }
    }
    for (k = 0; k <= p; k++) {
        zp_lfloat a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const zp_lfloat *u = xw + k;
        int M = N - k;
        for (n = 0; n + 3 < M; n += 4) {
            a0 += xw[n] * u[n];         a1 += xw[n + 1] * u[n + 1];
            a2 += xw[n + 2] * u[n + 2]; a3 += xw[n + 3] * u[n + 3];
        }
        for (; n < M; n++) a0 += xw[n] * u[n];
        r[k] = (a0 + a1) + (a2 + a3);
    }
    zp_levinson_opt(zp, r, p);
}

#if ZP_ENABLE_SPREAD
void zp_set_lpc_spread(zprt_t *zp, int on) { zp->lpc_spread = on ? 1 : 0; zp->spread_phase = 0; }

/* The same analysis as zp_autocorr_opt, spread over R = update_every hops (phase 0..R-1):
   phase 0 windows the current analysis window into spread_w; every phase computes its share
   of the lags; the last phase runs the Levinson recursion and installs the predictor. */
static void zp_autocorr_spread(zprt_t *zp, const zp_float *x, int N, int p)
{
    const int R = zp->lpc_update_every, ph = zp->spread_phase;
    zp_lfloat *xw = zp->spread_w, *r = zp->spread_r;
    int n, k, k0 = ((p + 1) * ph) / R, k1 = ((p + 1) * (ph + 1)) / R;
    if (ph == 0) {
        const zp_lfloat cd = (zp_lfloat)cos(2.0 * M_PI / (double)(N - 1));
        const zp_lfloat sd = (zp_lfloat)sin(2.0 * M_PI / (double)(N - 1));
        zp_lfloat c = 1, sn = 0, t;
        for (n = 0; n < N; n++) {
            xw[n] = (zp_lfloat)x[n] * ((zp_lfloat)0.5 - (zp_lfloat)0.5 * c);
            t = c * cd - sn * sd;
            sn = sn * cd + c * sd;
            c = t;
        }
    }
    for (k = k0; k < k1; k++) {
        zp_lfloat a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const zp_lfloat *u = xw + k;
        int M = N - k;
        for (n = 0; n + 3 < M; n += 4) {
            a0 += xw[n] * u[n];         a1 += xw[n + 1] * u[n + 1];
            a2 += xw[n + 2] * u[n + 2]; a3 += xw[n + 3] * u[n + 3];
        }
        for (; n < M; n++) a0 += xw[n] * u[n];
        r[k] = (a0 + a1) + (a2 + a3);
    }
    if (ph == R - 1) zp_levinson_opt(zp, r, p);
    zp->spread_phase = (ph + 1) % R;
}
#endif

/* Prediction into w->xbuf: xbuf[0..p-1] = last p samples, xbuf[p+m] = x^(m). The terms
   that do not involve the newest value are summed first, in four partial sums, so that
   one predicted sample waits for the previous one by a single multiply-add. Returns 0 if
   the prediction ran away and was discarded (the estimate is then the ZIR one). */
static int zp_predict_opt(zprt_t *zp, zp_work_t *w)
{
    const zp_float *h = zp->hist + zp->hist_pos + ZP_HIST_LEN;   // h[-1] is the newest sample
    const zp_float *win = h - zp->lpc_window;
    const zp_lfloat *a = zp->a;
    zp_lfloat *x = w->xbuf + zp->lpc_order, lim;
    int p = zp->lpc_order, P = zp->lpc_horizon, m, k;
#if ZP_ENABLE_SPREAD
    if (zp->lpc_spread && zp->lpc_method == ZP_LPC_AUTOCORR && zp->lpc_update_every > 1)
        zp_autocorr_spread(zp, win, zp->lpc_window, p);
    else
#endif
    if (zp->lpc_count % zp->lpc_update_every == 0) {
        if (zp->lpc_method == ZP_LPC_AUTOCORR) zp_autocorr_opt(zp, w, win, zp->lpc_window, p);
        else zp_burg_opt(zp, w, win, zp->lpc_window, p);
    }
    zp->lpc_count++;
    {   // runaway limit from the current window, as in the reference (four partial maxima)
        zp_float m0 = 0, m1 = 0, m2 = 0, m3 = 0, v;
        int nw = zp->lpc_window;
        for (m = 0; m + 3 < nw; m += 4) {
            v = win[m] < 0 ? -win[m] : win[m];             if (v > m0) m0 = v;
            v = win[m + 1] < 0 ? -win[m + 1] : win[m + 1]; if (v > m1) m1 = v;
            v = win[m + 2] < 0 ? -win[m + 2] : win[m + 2]; if (v > m2) m2 = v;
            v = win[m + 3] < 0 ? -win[m + 3] : win[m + 3]; if (v > m3) m3 = v;
        }
        for (; m < nw; m++) { v = win[m] < 0 ? -win[m] : win[m]; if (v > m0) m0 = v; }
        if (m1 > m0) m0 = m1;
        if (m3 > m2) m2 = m3;
        if (m2 > m0) m0 = m2;
        zp->lpc_lim = m0 * (zp_float)ZP_LPC_GUARD;
    }
    lim = zp->lpc_lim;
    for (k = 0; k < p; k++) w->xbuf[k] = (zp_lfloat)h[k - p];
    for (m = 0; m < P; m++) {
        const zp_lfloat *xx = x + m;                     // xx[-k] = x(m - k)
        zp_lfloat s0 = 0, s1 = 0, s2 = 0, s3 = 0, v;
        k = p;
        for (; k >= 5; k -= 4) {
            s0 += a[k] * xx[-k];         s1 += a[k - 1] * xx[1 - k];
            s2 += a[k - 2] * xx[2 - k];  s3 += a[k - 3] * xx[3 - k];
        }
        for (; k >= 2; k--) s0 += a[k] * xx[-k];
        v = -((s0 + s1) + (s2 + s3)) - a[1] * xx[-1];
        x[m] = v;
        if (!(v <= lim && v >= -lim)) {                  // runaway or NaN: estimate = ZIR
            for (m = 0; m < P; m++) x[m] = 0;
            return 0;
        }
    }
    return 1;
}

#if ZP_ENABLE_PSI
/* s = Xz zf + Psi x^ : the state produced by the predicted input, from the table computed
   at design time (replaces the two passes of the cascade over the predicted future). */
static void zp_psi_state(const zprt_t *zp, const zp_lfloat *xh, int have, zp_float s[][2])
{
    int n = 2 * zp->K, P = zp->lpc_horizon, i, j, g, m;
    zp_float flat[ZP_NG * 4];
    for (i = 0; i < n; i++) {
        zp_float acc = 0;
        for (j = 0; j < n; j++) acc += zp->Xz[i][j] * zp->zf[j / 2][j % 2];
        flat[i] = acc;
    }
    if (have)
        for (g = 0; 4 * g < n; g++) {
            const zp_float *q = &zp->psi[g][0][0];
            zp_float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (m = 0; m < P; m++, q += 4) {
                zp_float v = (zp_float)xh[m];
                a0 += q[0] * v; a1 += q[1] * v; a2 += q[2] * v; a3 += q[3] * v;
            }
            flat[4 * g] += a0;
            if (4 * g + 1 < n) flat[4 * g + 1] += a1;
            if (4 * g + 2 < n) flat[4 * g + 2] += a2;
            if (4 * g + 3 < n) flat[4 * g + 3] += a3;
        }
    for (i = 0; i < n; i++) s[i / 2][i % 2] = flat[i];
}
#endif
#endif /* ZP_ENABLE_LPC */

#if ZP_ENABLE_NN
static void zp_nn_correct(zprt_t *zp, zp_float s[][2], const zp_float *z_lpc)
{
    const zp_nn_t *nn = zp->nn;
    const zp_float *h = zp->hist + zp->hist_pos + ZP_HIST_LEN;   // h[-1] is the newest sample
    zp_float in0[ZP_MAX_NN_WIDTH], in1[ZP_MAX_NN_WIDTH], work[ZP_MAX_NN_WIDTH], work2[ZP_MAX_NN_WIDTH];
    zp_float dz[ZP_MAX_NN_RANK], *x = in0;
    zp_float e = 0, es = 0, lvl, sh;
    int P = nn->P, r = nn->rank, n = 2 * zp->K, m, j, i, l, pass;
    for (j = 0; j < r; j++) x[j] = 0;
    for (m = 0; m < P; m++) {                            // past code and level
        zp_float v = h[-1 - m];
        const float *u = nn->U + (long)m * r;
        e += v * v;
        for (j = 0; j < r; j++) x[j] += (zp_float)u[j] * v;
    }
    if (e <= 0) return;                                   // silence: keep the LPC estimate
    lvl = ZP_SQRT(e / (zp_float)P) + (zp_float)1e-9;
    for (m = 1; m <= ZP_NN_SHORT; m++) es += h[-m] * h[-m];
    sh = ZP_SQRT(es / (zp_float)ZP_NN_SHORT) + (zp_float)1e-9;
    for (j = 0; j < r; j++) {
        x[j] = x[j] / lvl / (zp_float)nn->in_scale[j];
        x[r + j] = z_lpc[j] / lvl / (zp_float)nn->in_scale[r + j];
    }
    x[2 * r] = ZP_LOG10(zp->lpc_ratio + (zp_float)1e-9) / (zp_float)nn->in_scale[2 * r];
    x[2 * r + 1] = ZP_LOG10(sh / lvl) / (zp_float)nn->in_scale[2 * r + 1];
    /* tanh MLP, evaluated for the features and for the features with the two codes
       negated; the correction is the odd part 0.5*(f(x) - f(x~)) (see neural.py). */
    for (pass = 0; pass < 2; pass++) {
        zp_float *xi = pass ? in1 : in0, *yo = work, *t2;
        if (pass) {
            for (j = 0; j < 2 * r; j++) in1[j] = -in0[j];
            in1[2 * r] = in0[2 * r]; in1[2 * r + 1] = in0[2 * r + 1];
        }
        for (l = 0; l < nn->n_layers; l++) {
            int ni = nn->sizes[l], no = nn->sizes[l + 1];
            const float *W = nn->W[l], *b = nn->b[l];
            for (i = 0; i < no; i++) {
                zp_float acc = (zp_float)b[i];
                const float *wr = W + (long)i * ni;
                for (j = 0; j < ni; j++) acc += (zp_float)wr[j] * xi[j];
                yo[i] = (l < nn->n_layers - 1) ? ZP_TANH(acc) : acc;
            }
            t2 = xi; xi = yo; yo = (t2 == in0 || t2 == in1) ? work2 : t2;
        }
        for (j = 0; j < r; j++) dz[j] = pass ? (zp_float)0.5 * (dz[j] - xi[j]) : xi[j];
    }
    x = dz;
    lvl *= ZP_SQRT(zp->lpc_ratio > 0 ? zp->lpc_ratio : 0);               // LPC innovation level
    for (j = 0; j < r; j++) x[j] *= lvl * (zp_float)nn->out_scale[j];     // dz
    for (i = 0; i < n; i++) {
        zp_float acc = 0;
        for (j = 0; j < r; j++) acc += zp->G[i][j] * x[j];
        s[i / 2][i % 2] += acc;
    }
}
#endif

static void zp_estimate(zprt_t *zp, zp_float s[][2])
{
    int K = zp->K, n = 2 * K, i, j;
    if (zp->est == ZP_EST_ZERO) {
        for (i = 0; i < K; i++) { s[i][0] = 0; s[i][1] = 0; }
        return;
    }
#if ZP_ENABLE_LPC
    if (zp->est == ZP_EST_LPC || zp->est == ZP_EST_NN) {
        zp_work_t *w = ZP_WORK(zp);
#if ZP_ENABLE_NN
        zp_float z_lpc[ZP_MAX_NN_RANK];
        const int use_nn = zp->est == ZP_EST_NN && zp->nn;
#endif
        if (zp->ref) {                                   // reference path
            zp_predict_ref(zp, w);
#if ZP_ENABLE_NN
            if (use_nn) {                                // LPC code, before xpred is overwritten
                const zp_nn_t *nn = zp->nn;
                int m, r = nn->rank;
                for (j = 0; j < r; j++) z_lpc[j] = 0;
                for (m = 0; m < nn->P; m++) {
                    const float *u = nn->U + (long)m * r;
                    zp_float v = w->xpred[m];
                    for (j = 0; j < r; j++) z_lpc[j] += (zp_float)u[j] * v;
                }
            }
#endif
            zp_future_to_state(zp, w, s);
        } else {                                         // optimised path
            const zp_lfloat *xh = w->xbuf + zp->lpc_order;
            int have = zp_predict_opt(zp, w);
            (void)have;
#if ZP_ENABLE_NN
            if (use_nn) {
                const zp_nn_t *nn = zp->nn;
                int m, r = nn->rank;
                for (j = 0; j < r; j++) z_lpc[j] = 0;
                if (have)
                    for (m = 0; m < nn->P; m++) {
                        const float *u = nn->U + (long)m * r;
                        zp_float v = (zp_float)xh[m];
                        for (j = 0; j < r; j++) z_lpc[j] += (zp_float)u[j] * v;
                    }
            }
#endif
#if ZP_ENABLE_PSI
            if (zp->lpc_horizon <= ZP_PSI_HORIZON)
                zp_psi_state(zp, xh, have, s);
            else
#endif
            {                                            // horizon beyond the table
                for (i = 0; i < zp->lpc_horizon; i++) w->xpred[i] = (zp_float)xh[i];
                zp_future_to_state(zp, w, s);
            }
        }
#if ZP_ENABLE_NN
        if (use_nn) zp_nn_correct(zp, s, z_lpc);
#endif
        return;
    }
#endif
    for (i = 0; i < n; i++) {                            // ZIR: s = Xz zf
        zp_float acc = 0;
        for (j = 0; j < n; j++) acc += zp->Xz[i][j] * zp->zf[j / 2][j % 2];
        s[i / 2][i % 2] = acc;
    }
}

/* ------------------------------------------------------------------------- */
/* audio path                                                                 */
/* ------------------------------------------------------------------------- */
static void zp_push_history(zprt_t *zp, const zp_float *in)
{
#if ZP_ENABLE_LPC
    /* each sample is written twice, so the last ZP_HIST_LEN samples are always contiguous
       at hist + hist_pos: nothing has to be shifted */
    int pos = zp->hist_pos, i;
    for (i = 0; i < zp->hop; i++) {
        zp->hist[pos] = in[i];
        zp->hist[pos + ZP_HIST_LEN] = in[i];
        if (++pos == ZP_HIST_LEN) pos = 0;
    }
    zp->hist_pos = pos;
#else
    (void)zp; (void)in;
#endif
}

static void zp_finish_hop(zprt_t *zp, zp_float *out)
{
    int D = zp->hop, xf = zp->xf, i;
    const zp_float *seg = zp->seg;
    for (i = 0; i < D; i++) out[i] = seg[i];                                    // 4. output
    if (xf) {                                                                   // 5. crossfade
        if (zp->have_old)
            for (i = 0; i < xf; i++)
                out[i] = (1 - zp->w_new[i]) * zp->old[i] + zp->w_new[i] * out[i];
        for (i = 0; i < xf; i++) zp->old[i] = seg[D + i];
        zp->have_old = 1;
    }
}

void zp_process_hop(zprt_t *zp, const zp_float *in, zp_float *out)
{
    int D = zp->hop, L = zp->lookahead, K = zp->K, i;
    zp_float s[ZP_MAX_SECTIONS][2];
    zp_float *seg = zp->seg;

    zp_push_history(zp, in);
    for (i = 0; i < L; i++) seg[i] = zp->v_tail[i];
    zp_cascade((const zp_float (*)[5])zp->sos, K, zp->zf, in, seg + L, D, 0);   // 1. causal pass
    zp_estimate(zp, s);                                                         // 2. state at edge
    for (i = 0; i < L; i++) zp->v_tail[i] = seg[D + i];
    zp_cascade((const zp_float (*)[5])zp->sos, K, s, seg, seg, D + L, 1);       // 3. anticausal pass
    zp_finish_hop(zp, out);                                                     // 4.-5.
}

void zp_process_hop_stereo(zprt_t *l, zprt_t *r, const zp_float *in_l, const zp_float *in_r,
                           zp_float *out_l, zp_float *out_r)
{
    int D = l->hop, L = l->lookahead, K = l->K, i;
    zp_float sl[ZP_MAX_SECTIONS][2], sr[ZP_MAX_SECTIONS][2];
    zp_float *gl = l->seg, *gr = r->seg;
    if (r->hop != D || r->lookahead != L || r->K != K || r->xf != l->xf) {
        zp_process_hop(l, in_l, out_l);
        zp_process_hop(r, in_r, out_r);
        return;
    }
    zp_push_history(l, in_l);
    zp_push_history(r, in_r);
    for (i = 0; i < L; i++) { gl[i] = l->v_tail[i]; gr[i] = r->v_tail[i]; }
    zp_cascade2((const zp_float (*)[5])l->sos, K, l->zf, r->zf, in_l, in_r, gl + L, gr + L, D, 0);
    zp_estimate(l, sl);
    zp_estimate(r, sr);
    for (i = 0; i < L; i++) { l->v_tail[i] = gl[D + i]; r->v_tail[i] = gr[D + i]; }
    zp_cascade2((const zp_float (*)[5])l->sos, K, sl, sr, gl, gr, gl, gr, D + L, 1);
    zp_finish_hop(l, out_l);
    zp_finish_hop(r, out_r);
}
