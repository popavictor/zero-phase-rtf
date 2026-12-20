/*
 * zprt - real-time zero-phase IIR equalizer (portable C99 core)
 *
 * Same algorithm as the Python reference (zprt/core.py):
 *   1. exact causal biquad cascade H(z) over each hop (state carried forever)
 *   2. estimate of the backward-cascade state at the hop edge  (ZERO / ZIR / LPC / NN)
 *   3. anticausal pass H(1/z) over the last hop + lookahead samples
 *   4. overlapped-estimate crossfade (no block-rate discontinuities)
 * The zero-phase magnitude response is |H|^2, so sections are designed with half the
 * dB gain (zp_design_band does this for you).
 *
 * No malloc, no OS calls, no globals in the audio path. One zprt_t per audio channel.
 * Targets: PC, Raspberry Pi, Daisy Seed (STM32H750), STM32F4/F7/H7/G4.
 *
 * Compile-time configuration (override with -D...):
 *   ZP_MAX_SECTIONS    max biquads                         (8)
 *   ZP_MAX_HOP         max hop size in samples             (128)
 *   ZP_MAX_LOOKAHEAD   max lookahead in samples            (256)
 *   ZP_ENABLE_LPC      0 removes LPC + NN code and RAM     (1)
 *   ZP_ENABLE_NN       0 removes the neural estimator      (1)
 *   ZP_MAX_LPC_ORDER / ZP_MAX_LPC_WINDOW / ZP_MAX_HORIZON  (32 / 2048 / 1024)
 *   ZP_USE_DOUBLE      audio path in double (PC verification builds)
 *   ZP_LPC_DOUBLE      LPC analysis in double, audio path in float (M7 / Pi / PC)
 *   ZP_DESIGN_FLOAT    design-time math in float instead of double
 *   ZP_ENABLE_PSI      1: the LPC/NN estimators map the predicted input to the state with a
 *                      precomputed table Psi (2K x horizon) instead of filtering the predicted
 *                      future through the cascade twice (default 1; 0 saves the table's RAM)
 *   ZP_PSI_HORIZON     longest horizon covered by the Psi table (default ZP_MAX_HORIZON);
 *                      configurations with a longer horizon use the cascades
 *   ZP_SHARED_WORK     1: the LPC scratch arrays (Burg work, prediction buffer) are shared by
 *                      all instances (saves RAM with several channels; instances must then not
 *                      run concurrently in different threads)                    (0)
 *   ZP_WORK_SECTION    linker section of the shared scratch (gcc), e.g. '".dtcmram_bss"'
 *   ZP_STEREO_GROUP    sections processed together by zp_process_hop_stereo (1 or 2; default
 *                      2, 1 on Xtensa, whose FPU has only 16 registers)
 *   ZP_ENABLE_SPREAD   1: zp_set_lpc_spread() can spread the refit of the autocorrelation
 *                      method over the hops of a refit interval, so that no hop carries the
 *                      whole analysis (bounded worst-case time per hop). Adds a window-sized
 *                      buffer per instance.                                         (0)
 *
 * Two code paths are compiled in. The optimised path (default) and the reference path of
 * the first implementation (zp_set_reference(zp, 1)), kept to measure the speed-up; both
 * compute the same estimate up to rounding.
 *
 * RAM per instance with defaults: see sizeof(zprt_t) (zp_sizeof()) for your settings.
 */
#ifndef ZPRT_H
#define ZPRT_H

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ZP_MAX_SECTIONS
#define ZP_MAX_SECTIONS 8
#endif
#ifndef ZP_MAX_HOP
#define ZP_MAX_HOP 128
#endif
#ifndef ZP_MAX_LOOKAHEAD
#define ZP_MAX_LOOKAHEAD 256
#endif
#ifndef ZP_ENABLE_LPC
#define ZP_ENABLE_LPC 1
#endif
#ifndef ZP_ENABLE_NN
#define ZP_ENABLE_NN 1
#endif
#if !ZP_ENABLE_LPC
#undef ZP_ENABLE_NN
#define ZP_ENABLE_NN 0
#endif
#ifndef ZP_MAX_LPC_ORDER
#define ZP_MAX_LPC_ORDER 32
#endif
#ifndef ZP_MAX_LPC_WINDOW
#define ZP_MAX_LPC_WINDOW 2048
#endif
#ifndef ZP_MAX_HORIZON
#define ZP_MAX_HORIZON 1024
#endif
#ifndef ZP_MAX_NN_RANK
#define ZP_MAX_NN_RANK 32
#endif
#ifndef ZP_MAX_NN_WIDTH
#define ZP_MAX_NN_WIDTH 72          // widest layer, including the input (2*rank + 2)
#endif
#ifndef ZP_MAX_NN_LAYERS
#define ZP_MAX_NN_LAYERS 4
#endif
#ifndef ZP_ENABLE_PSI
#define ZP_ENABLE_PSI ZP_ENABLE_LPC
#endif
#if !ZP_ENABLE_LPC
#undef ZP_ENABLE_PSI
#define ZP_ENABLE_PSI 0
#endif
#ifndef ZP_PSI_HORIZON
#define ZP_PSI_HORIZON ZP_MAX_HORIZON
#endif
#ifndef ZP_SHARED_WORK
#define ZP_SHARED_WORK 0
#endif
#ifndef ZP_ENABLE_SPREAD
#define ZP_ENABLE_SPREAD 0
#endif
#if !ZP_ENABLE_LPC
#undef ZP_ENABLE_SPREAD
#define ZP_ENABLE_SPREAD 0
#endif
#ifndef ZP_STEREO_GROUP
#if defined(__XTENSA__)
#define ZP_STEREO_GROUP 1
#else
#define ZP_STEREO_GROUP 2
#endif
#endif
#define ZP_NN_SHORT 128             // samples of the short-term RMS feature
#define ZP_HIST_LEN ((ZP_MAX_LPC_WINDOW) > (ZP_MAX_HORIZON) ? (ZP_MAX_LPC_WINDOW) : (ZP_MAX_HORIZON))
#define ZP_NS (2 * ZP_MAX_SECTIONS)
#define ZP_NG ((ZP_NS + 3) / 4)     // groups of four state components (Psi table layout)

#ifdef ZP_USE_DOUBLE
typedef double zp_float;
#else
typedef float zp_float;
#endif
/* Precision of the LPC analysis (Burg/Levinson work arrays and coefficients).
 * float is fine for music; clean low-frequency tones are predicted more accurately in
 * double. Define ZP_LPC_DOUBLE on targets with a double-precision FPU (Cortex-M7,
 * Raspberry Pi, PC); it costs 8 bytes instead of 4 per sample of the LPC window. */
#if defined(ZP_USE_DOUBLE) || defined(ZP_LPC_DOUBLE)
typedef double zp_lfloat;
#else
typedef float zp_lfloat;
#endif

typedef enum { ZP_EST_ZERO = 0, ZP_EST_ZIR = 1, ZP_EST_LPC = 2, ZP_EST_NN = 3 } zp_est_t;
typedef enum { ZP_PEAK = 0, ZP_LOWSHELF = 1, ZP_HIGHSHELF = 2, ZP_LOWPASS = 3, ZP_HIGHPASS = 4 } zp_kind_t;
typedef enum { ZP_LPC_BURG = 0, ZP_LPC_AUTOCORR = 1 } zp_lpc_method_t;

/* Trained neural model (constants generated by scripts/train_nn.py -> models/zp_nn.h). */
typedef struct {
    int P, rank, n_layers;
    int lpc_order, lpc_window;           // LPC settings the model was trained with
    int sizes[ZP_MAX_NN_LAYERS + 1];
    const float *U;                      // P x rank, row-major
    const float *in_scale, *out_scale;
    const float *W[ZP_MAX_NN_LAYERS];    // W[l]: sizes[l+1] x sizes[l], row-major
    const float *b[ZP_MAX_NN_LAYERS];
} zp_nn_t;

#if ZP_ENABLE_LPC
/* scratch of the LPC analysis and prediction (contents not kept between hops) */
typedef struct {
    zp_lfloat wf[ZP_MAX_LPC_WINDOW], wb[ZP_MAX_LPC_WINDOW];     // Burg / windowed signal
    zp_float xpred[ZP_MAX_HORIZON];                             // reference path
    zp_lfloat xbuf[ZP_MAX_LPC_ORDER + ZP_MAX_HORIZON];          // optimised path: last p
                                                                // samples, then prediction
} zp_work_t;
#endif

typedef struct {
    int K, hop, lookahead, xf, est, have_old, ref;
    zp_float sos[ZP_MAX_SECTIONS][5];            // b0 b1 b2 a1 a2 (a0 = 1)
    zp_float zf[ZP_MAX_SECTIONS][2];             // forward cascade state
    zp_float Xz[ZP_NS][ZP_NS];                   // state at edge = Xz * zf for zero future input
    zp_float v_tail[ZP_MAX_LOOKAHEAD];
    zp_float old[ZP_MAX_HOP];
    zp_float w_new[ZP_MAX_HOP];
    zp_float seg[ZP_MAX_HOP + ZP_MAX_LOOKAHEAD];
#if ZP_ENABLE_LPC
    int lpc_order, lpc_window, lpc_horizon, lpc_update_every, lpc_method, lpc_count;
    zp_float lpc_ratio, lpc_lim;
    zp_lfloat a[ZP_MAX_LPC_ORDER + 1];
    int hist_pos;                                // oldest sample of the history window
    zp_float hist[2 * ZP_HIST_LEN];              // mirrored ring: window = hist[hist_pos ..
                                                 // hist_pos + ZP_HIST_LEN - 1], no shifting
#if !ZP_SHARED_WORK
    zp_work_t work;
#endif
#if ZP_ENABLE_SPREAD
    int lpc_spread, spread_phase;                // refit spread over update_every hops
    zp_lfloat spread_r[ZP_MAX_LPC_ORDER + 1];
    zp_lfloat spread_w[ZP_MAX_LPC_WINDOW];
#endif
#endif
#if ZP_ENABLE_PSI
    /* Psi[:, m] = A^m psi0: backward state produced by input sample m of the future.
       Stored in groups of four rows: psi[g][m][0..3] = rows 4g..4g+3 (padding rows zero). */
    zp_float psi[ZP_NG][ZP_PSI_HORIZON][4];
#endif
#if ZP_ENABLE_NN
    const zp_nn_t *nn;
    zp_float G[ZP_NS][ZP_MAX_NN_RANK];           // state correction = G * dz
#endif
} zprt_t;

/* hop: samples per call of zp_process_hop.  lookahead: latency in samples (>= 0).
 * crossfade: 0 = off, 1 = overlapped-estimate crossfade over min(hop/2, lookahead)
 * samples (recommended), n > 1 = fade over n samples (at most min(hop, lookahead)).
 * Returns 0 on success, <0 if a size exceeds the compile-time limits. */
int  zp_init(zprt_t *zp, int hop, int lookahead, int crossfade);
void zp_reset(zprt_t *zp);

/* Half-gain RBJ section for a zero-phase band: the |H|^2 response has gain_db at f0. */
void zp_design_band(zp_float out5[5], zp_kind_t kind, double f0, double gain_db, double q, double fs);

/* Install K sections (rows b0 b1 b2 a1 a2). Not for the audio interrupt: it solves a
 * small matrix equation (a few thousand to ~100k multiply-adds). Filter states are kept. */
int  zp_set_sos(zprt_t *zp, const zp_float *sos5, int K);

void zp_set_estimator(zprt_t *zp, zp_est_t est);
#if ZP_ENABLE_LPC
int  zp_config_lpc(zprt_t *zp, int order, int window, int horizon, int update_every, zp_lpc_method_t method);
#endif
#if ZP_ENABLE_SPREAD
/* 1 = spread the refit of the autocorrelation method over the update_every hops of a refit
 * interval: the window is taken at the first hop, (order+1)/update_every lags are computed per
 * hop, and the new predictor is installed at the last hop of the interval (it is therefore
 * update_every-1 hops older than with the default single-hop refit). Burg is not affected. */
void zp_set_lpc_spread(zprt_t *zp, int on);
#endif
#if ZP_ENABLE_NN
/* Attach a trained model. Also sets the LPC order/window/horizon to the model's values
 * (Burg). Call zp_set_estimator(zp, ZP_EST_NN) afterwards. */
int  zp_attach_nn(zprt_t *zp, const zp_nn_t *nn);
#endif

/* Process exactly `hop` samples. in and out may be the same buffer.
 * out[i] is the zero-phase EQ output delayed by zp_latency() samples. */
void zp_process_hop(zprt_t *zp, const zp_float *in, zp_float *out);

/* Two channels with the same equalizer, hop, look-ahead and crossfade (e.g. left/right):
 * the two cascades of every hop are processed together, which hides the latency of the
 * biquad recursions on in-order cores. Each channel's output is the one zp_process_hop
 * gives (bit-identical without multiply-add fusion). If the two instances differ in
 * hop, look-ahead, crossfade or number of sections, it calls zp_process_hop twice. */
void zp_process_hop_stereo(zprt_t *l, zprt_t *r, const zp_float *in_l, const zp_float *in_r,
                           zp_float *out_l, zp_float *out_r);

/* 1 = reference path of the first implementation (for speed comparisons), 0 = optimised. */
void zp_set_reference(zprt_t *zp, int on);

int  zp_latency(const zprt_t *zp);
unsigned zp_sizeof(void);

#ifdef __cplusplus
}
#endif
#endif /* ZPRT_H */
