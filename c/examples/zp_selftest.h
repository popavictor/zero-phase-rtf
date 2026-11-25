/*
 * zp_selftest.h - the timing and consistency test that every platform runs (PC and
 * Raspberry Pi through zp_bench, Daisy Seed, ESP32 and STM32 through their projects).
 *
 * For each configuration (estimator, hop, look-ahead) it will measure the time of one hop in
 * three modes:
 *   ref     one channel, reference path (zp_set_reference)
 *   mono    one channel, optimised path
 *   stereo  two channels through zp_process_hop_stereo (time for both channels together)
 * and prints one line per measurement:
 *   ZP|T|<config>|<mode>|<run>|<us per hop>|<checksum of the first 500 hops>
 * plus ZP|I|... information lines.
 *
 * Header-only, no malloc, no printf. The caller supplies a clock (any tick unit; give the
 * ticks per microsecond) and a function that prints one line.
 * Only zp_process_hop / zp_process_hop_stereo are timed. Per-hop tick differences are
 * accumulated in 64 bits.
 */
#ifndef ZP_SELFTEST_H
#define ZP_SELFTEST_H

#include "zprt.h"

typedef unsigned long (*zp_now_us_fn)(void);     // returns ticks (wrap-around allowed)
typedef void (*zp_print_fn)(const char *line);

typedef struct {
    const char *name;
    int hop, lookahead, est;                     // est: 1 ZIR, 2 LPC, 3 NN
    int order, window, horizon, every, method;   // LPC settings (est 2)
} zp_selftest_cfg_t;

#define ZP_SELFTEST_NCFG 7
static const zp_selftest_cfg_t zp_selftest_cfgs[ZP_SELFTEST_NCFG] = {
    { "zir",          64,  64, 1,  0,    0,    0, 0, 0 },
    { "zir-L128",     64, 128, 1,  0,    0,    0, 0, 0 },
    { "lpctiny",      64,  64, 2,  8,  512,  256, 8, 1 },   // autocorrelation, refit 512 samples
    { "lpctiny-D128", 128, 64, 2,  8,  512,  256, 4, 1 },   // same model, hop 128
    { "lpclite",      64,  64, 2, 16, 1024,  512, 4, 1 },
    { "lpc",          64,  64, 2, 32, 2048, 1024, 1, 0 },   // Burg every hop
    { "nn",           64,  64, 3,  0,    0,    0, 0, 0 },
};
static const char *const zp_selftest_modes[3] = { "ref", "mono", "stereo" };
/* The checksum sums the first output sample of the first 500 hops (left channel), so that
   it can be compared between platforms that run different numbers of hops. */
#define ZP_SELFTEST_CHK_HOPS 500

/* ---- formatting without printf ---- */
static char *zp_st_puts(char *p, const char *s) { while (*s) *p++ = *s++; *p = 0; return p; }
static char *zp_st_putu(char *p, unsigned long long v)
{
    char t[24];
    int n = 0;
    do { t[n++] = (char)('0' + (int)(v % 10u)); v /= 10u; } while (v && n < 23);
    while (n) *p++ = t[--n];
    *p = 0;
    return p;
}
static char *zp_st_putf(char *p, double x, int decimals)   // fixed point 
{
    unsigned long long scale = 1, v;
    int i;
    if (x != x) return zp_st_puts(p, "nan");
    if (x < 0) { *p++ = '-'; x = -x; }
    for (i = 0; i < decimals; i++) scale *= 10u;
    if (x > 1e12) x = 1e12;
    v = (unsigned long long)(x * (double)scale + 0.5);
    p = zp_st_putu(p, v / scale);
    if (decimals) {
        unsigned long long f = v % scale, d = scale / 10u;
        *p++ = '.';
        for (; d; d /= 10u) *p++ = (char)('0' + (int)((f / d) % 10u));
        *p = 0;
    }
    return p;
}

/* the 5-band demo equalizer (zprt.demo_bands, setting A) */
static void zp_selftest_eq(zprt_t *zp, double fs)
{
    zp_float sos[5][5];
    zp_design_band(sos[0], ZP_LOWSHELF, 90.0, 4.0, 0.707, fs);
    zp_design_band(sos[1], ZP_PEAK, 250.0, -3.0, 1.4, fs);
    zp_design_band(sos[2], ZP_PEAK, 1000.0, 3.0, 1.0, fs);
    zp_design_band(sos[3], ZP_PEAK, 3500.0, -2.5, 2.0, fs);
    zp_design_band(sos[4], ZP_HIGHSHELF, 9000.0, 4.0, 0.707, fs);
    zp_set_sos(zp, &sos[0][0], 5);
}

/* 0 = ready, -1 = this configuration cannot run with the compile-time limits / model */
static int zp_selftest_setup(zprt_t *zp, const zp_selftest_cfg_t *c, const zp_nn_t *nn,
                             double fs, int ref)
{
    if (zp_init(zp, c->hop, c->lookahead, 1) != 0) return -1;
#if ZP_ENABLE_NN
    if (c->est == 3 && (!nn || zp_attach_nn(zp, nn) != 0)) return -1;
#else
    (void)nn;
    if (c->est == 3) return -1;
#endif
    zp_selftest_eq(zp, fs);
#if ZP_ENABLE_LPC
    if (c->est == 2 && zp_config_lpc(zp, c->order, c->window, c->horizon, c->every,
                                     c->method ? ZP_LPC_AUTOCORR : ZP_LPC_BURG) != 0) return -1;
#else
    if (c->est >= 2) return -1;
#endif
    zp_set_estimator(zp, c->est == 1 ? ZP_EST_ZIR : c->est == 3 ? ZP_EST_NN : ZP_EST_LPC);
    zp_set_reference(zp, ref);
    return 0;
}

/* One measurement. Returns 0 and fills *us / *chk, or -1 (n/a). */
static int zp_selftest_one(zprt_t *l, zprt_t *r, const zp_selftest_cfg_t *c, int mode,
                           const zp_nn_t *nn, zp_now_us_fn now, double ticks_per_us,
                           double fs, int n_hops, double *us, float *chk)
{
    static zp_float xl[ZP_MAX_HOP], xr[ZP_MAX_HOP], yl[ZP_MAX_HOP], yr[ZP_MAX_HOP];
    /* rotation oscillators (cos/sin of the phase increments at 48 kHz):
       left 110 Hz + 1375 Hz, right 220 Hz + 2750 Hz, plus noise of different seeds */
    const zp_float c1 = (zp_float)0.99989634, s1 = (zp_float)0.01439847;
    const zp_float c2 = (zp_float)0.98384712, s2 = (zp_float)0.17901011;
    const zp_float c3 = (zp_float)0.99958537, s3 = (zp_float)0.02879395;
    const zp_float c4 = (zp_float)0.93590593, s4 = (zp_float)0.35225005;
    zp_float a1 = (zp_float)0.3, b1 = 0, a2 = (zp_float)0.2, b2 = 0, t;
    zp_float a3 = (zp_float)0.3, b3 = 0, a4 = (zp_float)0.1, b4 = 0;
    unsigned lcg = 12345u, lcg2 = 67890u;
    unsigned long long acc = 0;
    unsigned long t0;
    float sum = 0;
    int h, i, D = c->hop;
    if (D > ZP_MAX_HOP) return -1;
    if (mode == 2 && !r) return -1;
    if (zp_selftest_setup(l, c, nn, fs, mode == 0) != 0) return -1;
    if (mode == 2 && zp_selftest_setup(r, c, nn, fs, 0) != 0) return -1;
    for (h = 0; h < n_hops; h++) {
        for (i = 0; i < D; i++) {
            lcg = lcg * 1664525u + 1013904223u;
            xl[i] = b1 + b2 + (zp_float)0.05 * ((zp_float)(lcg >> 8) * (zp_float)(1.0 / 8388608.0) - 1);
            t = a1 * c1 - b1 * s1; b1 = b1 * c1 + a1 * s1; a1 = t;
            t = a2 * c2 - b2 * s2; b2 = b2 * c2 + a2 * s2; a2 = t;
            if (mode == 2) {
                lcg2 = lcg2 * 1664525u + 1013904223u;
                xr[i] = b3 + b4 + (zp_float)0.05 * ((zp_float)(lcg2 >> 8) * (zp_float)(1.0 / 8388608.0) - 1);
                t = a3 * c3 - b3 * s3; b3 = b3 * c3 + a3 * s3; a3 = t;
                t = a4 * c4 - b4 * s4; b4 = b4 * c4 + a4 * s4; a4 = t;
            }
        }
        if (mode == 2) {
            t0 = now();
            zp_process_hop_stereo(l, r, xl, xr, yl, yr);
            acc += (unsigned long)(now() - t0);
        } else {
            t0 = now();
            zp_process_hop(l, xl, yl);
            acc += (unsigned long)(now() - t0);
        }
        if (h < ZP_SELFTEST_CHK_HOPS)
            sum += (float)yl[0];      // left channel: equal to "mono" up to rounding 
    }
    *us = (double)acc / (double)n_hops / ticks_per_us;
    *chk = sum;
    return 0;
}

/* Runs every configuration in every mode n_runs times and prints the ZP| lines.
 * r may be NULL (stereo not measured, e.g. when two instances do not fit in RAM).
 * nn may be NULL (no neural model). only: NULL = all configurations, otherwise the name
 * of the one configuration to run. Returns the number of measurements made. */
static int zp_selftest_run(zprt_t *l, zprt_t *r, const zp_nn_t *nn, zp_now_us_fn now,
                           double ticks_per_us, zp_print_fn print, int n_hops, int n_runs,
                           const char *platform, const char *only)
{
    char line[160], *p;
    int run, ci, mode, count = 0;
    const double fs = 48000.0;
    p = zp_st_puts(line, "ZP|I|platform|");
    zp_st_puts(p, platform);
    print(line);
    p = zp_st_puts(line, "ZP|I|engine bytes|");
    zp_st_putu(p, (unsigned long long)zp_sizeof());
    print(line);
    p = zp_st_puts(line, "ZP|I|hops per measurement|");
    zp_st_putu(p, (unsigned long long)n_hops);
    print(line);
    p = zp_st_puts(line, "ZP|I|build|");
#if defined(ZP_USE_DOUBLE)
    p = zp_st_puts(p, "audio double");
#else
    p = zp_st_puts(p, "audio float");
#endif
#if defined(ZP_USE_DOUBLE) || defined(ZP_LPC_DOUBLE)
    p = zp_st_puts(p, ", LPC double");
#else
    p = zp_st_puts(p, ", LPC float");
#endif
    p = zp_st_puts(p, ", Psi table ");
    if (ZP_ENABLE_PSI) {
        p = zp_st_puts(p, "up to horizon ");
        p = zp_st_putu(p, (unsigned long long)ZP_PSI_HORIZON);
    } else {
        p = zp_st_puts(p, "off");
    }
    p = zp_st_puts(p, ", stereo group ");
    p = zp_st_putu(p, (unsigned long long)ZP_STEREO_GROUP);
    p = zp_st_puts(p, nn ? ", neural model included" : ", no neural model");
    print(line);
    for (run = 1; run <= n_runs; run++)
        for (ci = 0; ci < ZP_SELFTEST_NCFG; ci++)
            for (mode = 0; mode < 3; mode++) {
                const zp_selftest_cfg_t *c = &zp_selftest_cfgs[ci];
                double us = 0;
                float chk = 0;
                int ok;
                {   /* only one configuration? */
                    const char *u = only, *v = c->name;
                    if (u) {
                        while (*u && *u == *v) { u++; v++; }
                        if (*u || *v) continue;
                    }
                }
                ok = zp_selftest_one(l, r, c, mode, nn, now, ticks_per_us, fs, n_hops, &us, &chk);
                p = zp_st_puts(line, "ZP|T|");
                p = zp_st_puts(p, c->name); p = zp_st_puts(p, "|");
                p = zp_st_puts(p, zp_selftest_modes[mode]); p = zp_st_puts(p, "|");
                p = zp_st_putu(p, (unsigned long long)run); p = zp_st_puts(p, "|");
                if (ok == 0) {
                    p = zp_st_putf(p, us, 3); p = zp_st_puts(p, "|");
                    zp_st_putf(p, (double)chk, 6);
                    count++;
                } else {
                    zp_st_puts(p, "n/a|n/a");
                }
                print(line);
            }
    print("ZP|I|done|");
    return count;
}

#endif /* ZP_SELFTEST_H */
