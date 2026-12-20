/* Bridge between the shared C self-test (c/examples/zp_selftest.h) and the C++ Daisy program. */
#ifndef SELFTEST_RUNNER_H
#define SELFTEST_RUNNER_H
#ifdef __cplusplus
extern "C" {
#endif

#define ZPD_HOPS 3000       // hops per measurement (as on the PC and the other boards)
#define ZPD_RUNS 3
#define ZPD_WCET_HOPS 36000L  /* worst-case test: 36000 hops of 64 samples = 48 s per configuration */

typedef unsigned long (*zpd_clock_fn)(void);
typedef void (*zpd_print_fn)(const char *line);

/* Runs the self-test and prints its ZP| lines through print(). Returns the number of
 * measurements. Default build: zir, zir-L128, lpctiny, lpctiny-D128, lpclite in the modes
 * ref, mono and stereo. WITH_NN=1 build: lpc and nn, ref and mono (see the .c file). */
int zpd_run(zpd_clock_fn clock, double ticks_per_us, zpd_print_fn print, const char *platform);
unsigned zpd_sizeof_engine(void);
int zpd_has_model(void);

#ifdef __cplusplus
}
#endif
#endif
