/* Calls zp_selftest_run() - the same test zp_bench runs on the PC and the Raspberry Pi -
 * and prints through main.cpp. Kept in C so that zp_selftest.h and zp_nn.h are compiled
 * exactly as on the other platforms. */
#include <stddef.h>
#include "zprt.h"
#include "zp_selftest.h"
#ifdef ZP_WITH_MODEL
#include "zp_nn.h"
#endif
#include "selftest_runner.h"

/* The instances and the LPC scratch live in DTCM (zero wait states, not cached).
 * Default build: two instances (stereo), limits of lpclite -> zir, zir-L128, lpctiny,
 * lpctiny-D128, lpclite (lpc and nn print n/a).
 * WITH_NN=1 build: one instance with the full limits -> lpc and nn, modes ref and mono. */
static zprt_t zl __attribute__((section(".dtcmram_bss")));
#ifndef ZP_WITH_MODEL
static zprt_t zr __attribute__((section(".dtcmram_bss")));
#endif

int zpd_run(zpd_clock_fn clock, double ticks_per_us, zpd_print_fn print, const char *platform)
{
#if defined(ZP_RUN_WCET) && !defined(ZP_WITH_MODEL)
    /* worst-case test (make WCET=1): two channels, every hop timed */
    return zp_selftest_wcet(&zl, &zr, (zp_now_us_fn)clock, ticks_per_us, (zp_print_fn)print,
                            ZPD_WCET_HOPS, platform);
#elif defined(ZP_WITH_MODEL)
    int n = zp_selftest_run(&zl, NULL, &zp_nn_model, (zp_now_us_fn)clock, ticks_per_us,
                            (zp_print_fn)print, ZPD_HOPS, ZPD_RUNS, platform, "lpc");
    n += zp_selftest_run(&zl, NULL, &zp_nn_model, (zp_now_us_fn)clock, ticks_per_us,
                         (zp_print_fn)print, ZPD_HOPS, ZPD_RUNS, platform, "nn");
    return n;
#else   /* every configuration; nn prints n/a (no model in this build) */
    return zp_selftest_run(&zl, &zr, NULL, (zp_now_us_fn)clock, ticks_per_us,
                           (zp_print_fn)print, ZPD_HOPS, ZPD_RUNS, platform, NULL);
#endif
}

unsigned zpd_sizeof_engine(void) { return (unsigned)sizeof(zprt_t); }

int zpd_has_model(void)
{
#ifdef ZP_WITH_MODEL
    return 1;
#else
    return 0;
#endif
}
