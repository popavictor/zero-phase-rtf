/* Calls zp_selftest_run() - the same test zp_bench runs on the PC and the Raspberry Pi and
 * the Daisy Seed and ESP32 projects run on their boards - and prints through main.c. */
#include <stddef.h>
#include "zprt.h"
#include "zp_selftest.h"
#include "selftest_runner.h"

/* One instance in .bss (the RAM has no room for a second one, so stereo prints n/a). */
static zprt_t zp;

int zpe_run(zpe_clock_fn clock, double ticks_per_us, zpe_print_fn print, const char *platform)
{
    return zp_selftest_run(&zp, NULL, NULL, (zp_now_us_fn)clock, ticks_per_us,
                           (zp_print_fn)print, ZPE_HOPS, ZPE_RUNS, platform, NULL);
}

unsigned long zpe_time_set_sos(zpe_clock_fn clock)
{
    unsigned long t0, t1;
    if (zp_init(&zp, 64, 64, 1) != 0) return 0;
    t0 = clock();
    zp_selftest_eq(&zp, ZPE_FS);    // 5 x zp_design_band + zp_set_sos, as in every test
    t1 = clock();
    return t1 - t0;
}

unsigned zpe_sizeof_engine(void) { return (unsigned)sizeof(zprt_t); }
