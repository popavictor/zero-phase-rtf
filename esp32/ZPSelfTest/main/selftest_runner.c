/* Calls zp_selftest_run() - the same test zp_bench runs on the PC and the Raspberry Pi and
 * daisy/ZPSelfTest runs on the Daisy Seed - and prints through main.c. */
#include <stddef.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "zprt.h"
#include "zp_selftest.h"
#ifdef ZP_WITH_MODEL
#include "zp_nn.h"
#endif
#include "selftest_runner.h"

/* Static, so they live in internal SRAM (.bss); PSRAM is not enabled in this project.
 * Default build: two instances (stereo). Neural build: one instance, so that the model
 * (170 kB) can still be copied to internal RAM. */
static zprt_t zp;
#ifndef ZP_WITH_MODEL
static zprt_t zp2;
#endif

#ifdef ZP_WITH_MODEL
/* The model constants (~170 kB, of which U is 128 kB) are compiled into flash. Flash is read
 * through a 64 kB cache, and U alone is twice that size, so every hop would stream it from
 * flash again. Copying the arrays to internal RAM, as a real-time application would, removes
 * that effect. Build with -DZP_NN_IN_FLASH=1. */
static zp_nn_t nn_ram;
static const zp_nn_t *nn_used = &zp_nn_model;
static const char *nn_where = "flash (memory-mapped, cached)";

static const float *to_ram(const float *src, size_t n, int *ok)
{
    float *dst;
    if (!*ok) return src;
    dst = (float *)heap_caps_malloc(n * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!dst) { *ok = 0; return src; }
    memcpy(dst, src, n * sizeof(float));
    return dst;
}
#endif

const char *zpe_prepare_model(void)
{
#ifdef ZP_WITH_MODEL
#if !ZP_NN_IN_FLASH
    const zp_nn_t *m = &zp_nn_model;
    int l, ok = 1;
    nn_ram = *m;
    nn_ram.U = to_ram(m->U, (size_t)m->P * (size_t)m->rank, &ok);
    nn_ram.in_scale = to_ram(m->in_scale, (size_t)m->sizes[0], &ok);
    nn_ram.out_scale = to_ram(m->out_scale, (size_t)m->sizes[m->n_layers], &ok);
    for (l = 0; l < m->n_layers; l++) {
        nn_ram.W[l] = to_ram(m->W[l], (size_t)m->sizes[l + 1] * (size_t)m->sizes[l], &ok);
        nn_ram.b[l] = to_ram(m->b[l], (size_t)m->sizes[l + 1], &ok);
    }
    if (ok) {                 /* all arrays copied */
        nn_used = &nn_ram;
        nn_where = "internal RAM";
    } else {                  /* not enough internal RAM: keep the flash copy (a few blocks
                                 may stay allocated; irrelevant for this test) */
        nn_used = &zp_nn_model;
        nn_where = "flash (memory-mapped, cached) - copy to RAM failed";
    }
#endif
    return nn_where;
#else
    return "not included";
#endif
}

int zpe_run(zpe_clock_fn clock, double ticks_per_us, zpe_print_fn print, const char *platform)
{
#if defined(ZP_RUN_WCET) && !defined(ZP_WITH_MODEL)
    return zp_selftest_wcet(&zp, &zp2, (zp_now_us_fn)clock, ticks_per_us, (zp_print_fn)print,
                            ZPE_WCET_HOPS, platform);
#elif defined(ZP_WITH_MODEL)
    return zp_selftest_run(&zp, NULL, nn_used, (zp_now_us_fn)clock, ticks_per_us,
                           (zp_print_fn)print, ZPE_HOPS, ZPE_RUNS, platform, "nn");
#else   // every configuration; nn prints n/a (no model in this build)
    return zp_selftest_run(&zp, &zp2, NULL, (zp_now_us_fn)clock, ticks_per_us,
                           (zp_print_fn)print, ZPE_HOPS, ZPE_RUNS, platform, NULL);
#endif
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

int zpe_has_model(void)
{
#ifdef ZP_WITH_MODEL
    return 1;
#else
    return 0;
#endif
}
