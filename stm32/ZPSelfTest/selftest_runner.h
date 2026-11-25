/* Bridge between the shared C self-test (c/examples/zp_selftest.h) and main.c.
 * Same interface as daisy/ZPSelfTest and esp32/ZPSelfTest (without the neural model and
 * without stereo, which do not fit in the 20 kB of RAM of an STM32F103C8). */
#ifndef SELFTEST_RUNNER_H
#define SELFTEST_RUNNER_H

#define ZPE_FS 48000.0
#define ZPE_HOPS 500        /* hops per measurement: fewer than on the other platforms, because
                               this CPU needs 10-40 ms per hop (the result is a mean either way) */
#define ZPE_RUNS 3

typedef unsigned long (*zpe_clock_fn)(void);
typedef void (*zpe_print_fn)(const char *line);

/* Runs the self-test and prints its ZP| lines; returns the number of measurements. */
int zpe_run(zpe_clock_fn clock, double ticks_per_us, zpe_print_fn print, const char *platform);
/* Clock ticks needed to design and install the 5-band EQ (zp_set_sos), outside the audio path. */
unsigned long zpe_time_set_sos(zpe_clock_fn clock);
unsigned zpe_sizeof_engine(void);

#endif
