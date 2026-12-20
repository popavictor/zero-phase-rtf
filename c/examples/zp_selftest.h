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
static inline int zp_selftest_run(zprt_t *l, zprt_t *r, const zp_nn_t *nn, zp_now_us_fn now,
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

/* ------------------------------------------------------------------------------------------
 * Worst-case test.
 * Continuous processing of n_hops_64 hops of 64 samples (n_hops_64 * 64 / 48000 s of audio;
 * hop 128: half as many hops), two channels through zp_process_hop_stereo when r != NULL.
 * Every hop is timed individually. Printed per configuration:
 *   ZP|W|<config>|<refit>|<mode>|<hops>|<mean us>|<p50>|<p99>|<p99.9>|<max us>|<hop us>|<misses>|<over 80 %>
 * refit: "single" = whole LPC analysis in one hop, "spread" = analysis spread
 * over the refit interval (zp_set_lpc_spread, needs ZP_ENABLE_SPREAD=1), "-" = no refit.
 * misses = hops that took longer than the hop period; over 80 % = hops above 80 % of it.
 * Percentiles come from a histogram with bins of 1/400 of the hop period (exact max).
 * ------------------------------------------------------------------------------------------ */
#define ZP_WCET_BINS 800                 /* up to twice the hop period, plus overflow */
#define ZP_WCET_NCFG 8
static const struct { const char *name; int cfg, spread; } zp_wcet_list[ZP_WCET_NCFG] = {
    { "zir", 0, 0 }, { "zir-L128", 1, 0 },
    { "lpctiny", 2, 0 }, { "lpctiny", 2, 1 },
    { "lpctiny-D128", 3, 0 }, { "lpctiny-D128", 3, 1 },
    { "lpclite", 4, 0 }, { "lpclite", 4, 1 },
};

static double zp_wcet_pct(const unsigned long *hist, unsigned long n, double q, double binw)
{
    unsigned long target = (unsigned long)(q * (double)n), acc = 0;
    int b;
    for (b = 0; b <= ZP_WCET_BINS; b++) {
        acc += hist[b];
        if (acc > target) return ((double)b + 0.5) * binw;
    }
    return (double)ZP_WCET_BINS * binw;
}

static inline int zp_selftest_wcet(zprt_t *l, zprt_t *r, zp_now_us_fn now, double ticks_per_us,
                            zp_print_fn print, long n_hops_64, const char *platform)
{
    static unsigned long hist[ZP_WCET_BINS + 1];
    static zp_float xl[ZP_MAX_HOP], xr[ZP_MAX_HOP], yl[ZP_MAX_HOP], yr[ZP_MAX_HOP];
    char line[200], *p;
    int li, count = 0;
    const double fs = 48000.0;
    p = zp_st_puts(line, "ZP|I|worst-case test|");
    p = zp_st_puts(p, platform);
    print(line);
    p = zp_st_puts(line, "ZP|I|columns|config|refit|mode|hops|mean|p50|p99|p99.9|max|hop period|misses|over 80%");
    print(line);
    for (li = 0; li < ZP_WCET_NCFG; li++) {
        const zp_selftest_cfg_t *c = &zp_selftest_cfgs[zp_wcet_list[li].cfg];
        const int spread = zp_wcet_list[li].spread, stereo = r != 0, D = c->hop;
        const double hop_us = (double)D / fs * 1e6, binw = hop_us / 400.0;
        const zp_float c1 = (zp_float)0.99989634, s1 = (zp_float)0.01439847;
        const zp_float c2 = (zp_float)0.98384712, s2 = (zp_float)0.17901011;
        zp_float a1 = (zp_float)0.3, b1 = 0, a2 = (zp_float)0.2, b2 = 0, t;
        unsigned lcg = 12345u, lcg2 = 67890u;
        unsigned long long acc = 0;
        unsigned long n_hops = (unsigned long)(n_hops_64 * 64 / D), h, maxt = 0, miss = 0, over = 0;
        int i, b;
        p = zp_st_puts(line, "ZP|W|");
        p = zp_st_puts(p, c->name); p = zp_st_puts(p, "|");
        p = zp_st_puts(p, c->est != 2 ? "-" : spread ? "spread" : "single"); p = zp_st_puts(p, "|");
        p = zp_st_puts(p, stereo ? "stereo|" : "mono|");
        if (zp_selftest_setup(l, c, 0, fs, 0) != 0 || (stereo && zp_selftest_setup(r, c, 0, fs, 0) != 0)) {
            zp_st_puts(p, "n/a");
            print(line);
            continue;
        }
#if ZP_ENABLE_SPREAD
        zp_set_lpc_spread(l, spread);
        if (stereo) zp_set_lpc_spread(r, spread);
#else
        if (spread) { zp_st_puts(p, "n/a (build without ZP_ENABLE_SPREAD)"); print(line); continue; }
#endif
        for (b = 0; b <= ZP_WCET_BINS; b++) hist[b] = 0;
        for (h = 0; h < n_hops; h++) {
            unsigned long t0, dt;
            double us;
            for (i = 0; i < D; i++) {
                lcg = lcg * 1664525u + 1013904223u;
                lcg2 = lcg2 * 1664525u + 1013904223u;
                xl[i] = b1 + b2 + (zp_float)0.05 * ((zp_float)(lcg >> 8) * (zp_float)(1.0 / 8388608.0) - 1);
                xr[i] = b2 - b1 + (zp_float)0.05 * ((zp_float)(lcg2 >> 8) * (zp_float)(1.0 / 8388608.0) - 1);
                t = a1 * c1 - b1 * s1; b1 = b1 * c1 + a1 * s1; a1 = t;
                t = a2 * c2 - b2 * s2; b2 = b2 * c2 + a2 * s2; a2 = t;
            }
            t0 = now();
            if (stereo) zp_process_hop_stereo(l, r, xl, xr, yl, yr);
            else zp_process_hop(l, xl, yl);
            dt = (unsigned long)(now() - t0);
            acc += dt;
            if (dt > maxt) maxt = dt;
            us = (double)dt / ticks_per_us;
            b = (int)(us / binw);
            if (b > ZP_WCET_BINS || b < 0) b = ZP_WCET_BINS;
            hist[b]++;
            if (us > hop_us) miss++;
            if (us > 0.8 * hop_us) over++;
        }
        p = zp_st_putu(p, (unsigned long long)n_hops); p = zp_st_puts(p, "|");
        p = zp_st_putf(p, (double)acc / (double)n_hops / ticks_per_us, 1); p = zp_st_puts(p, "|");
        p = zp_st_putf(p, zp_wcet_pct(hist, n_hops, 0.5, binw), 1); p = zp_st_puts(p, "|");
        p = zp_st_putf(p, zp_wcet_pct(hist, n_hops, 0.99, binw), 1); p = zp_st_puts(p, "|");
        p = zp_st_putf(p, zp_wcet_pct(hist, n_hops, 0.999, binw), 1); p = zp_st_puts(p, "|");
        p = zp_st_putf(p, (double)maxt / ticks_per_us, 1); p = zp_st_puts(p, "|");
        p = zp_st_putf(p, hop_us, 1); p = zp_st_puts(p, "|");
        p = zp_st_putu(p, (unsigned long long)miss); p = zp_st_puts(p, "|");
        zp_st_putu(p, (unsigned long long)over);
        print(line);
        count++;
    }
    print("ZP|I|done|");
    return count;
}

#endif /* ZP_SELFTEST_H */
