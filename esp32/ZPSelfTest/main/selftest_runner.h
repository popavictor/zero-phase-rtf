/* Bridge between the shared C self-test (c/examples/zp_selftest.h) and main.c.
 * Same interface as daisy/ZPSelfTest/selftest_runner.h. */
#ifndef SELFTEST_RUNNER_H
#define SELFTEST_RUNNER_H

#define ZPE_FS 48000.0
#define ZPE_HOPS 3000       // hops per measurement (as on every platform)
#define ZPE_RUNS 3
#define ZPE_WCET_HOPS 36000L  /* worst-case test: 36000 hops of 64 samples = 48 s per configuration */

typedef unsigned long (*zpe_clock_fn)(void);
typedef void (*zpe_print_fn)(const char *line);

/* Neural build only: copies the model to internal RAM (unless built with ZP_NN_IN_FLASH)
 * and returns where it ended up: "internal RAM", "flash (memory-mapped, cached)" or
 * "not included". */
const char *zpe_prepare_model(void);
/* Runs the self-test and prints its ZP| lines. Default build: every configuration except
 * nn, modes ref / mono / stereo. Neural build (-DZP_NN=1): nn only, ref / mono.
 * Returns the number of measurements. */
int zpe_run(zpe_clock_fn clock, double ticks_per_us, zpe_print_fn print, const char *platform);
/* Clock ticks needed to design and install the 5-band EQ (zp_set_sos), outside the audio path. */
unsigned long zpe_time_set_sos(zpe_clock_fn clock);
unsigned zpe_sizeof_engine(void);
int zpe_has_model(void);

#endif
