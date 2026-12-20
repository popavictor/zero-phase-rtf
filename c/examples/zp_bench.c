/*
 * zp_bench - command-line test bench for the C core (PC, Raspberry Pi, any POSIX box).
 *
 *   zp_bench [hops] [runs] [config]  timing self-test (zp_selftest.h; the same test as on the
 *                                    microcontrollers)
 *   zp_bench wcet [hops]             worst-case test: every hop timed, continuous stereo
 *                                    processing (default 36000 hops = 48 s of audio)
 *   zp_bench in.f32 out.f32 EST [hop lookahead fs]
 *                                    process a raw mono float32 file with the demo EQ
 *                                    EST = zero | zir | lpc | nn
 *
 * Build:  make            (add MODEL=../models/zp_nn.h to include the neural estimator)
 */

#define _POSIX_C_SOURCE 200112L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "zprt.h"
#include "zp_selftest.h"
#ifdef ZP_WITH_MODEL
#include ZP_MODEL_HEADER
#endif

#define demo_eq zp_selftest_eq

/* Expressed in nanoseconds; per-hop differences do not wrap */
static unsigned long now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (unsigned long)t.tv_sec * 1000000000ul + (unsigned long)t.tv_nsec;
}

static void print_line(const char *s) { puts(s); fflush(stdout); }

static int parse_est(const char *s)
{
    if (!strcmp(s, "zero")) return ZP_EST_ZERO;
    if (!strcmp(s, "zir")) return ZP_EST_ZIR;
    if (!strcmp(s, "lpc")) return ZP_EST_LPC;
    if (!strcmp(s, "nn")) return ZP_EST_NN;
    return -1;
}

static zprt_t zp, zp2;

int main(int argc, char **argv)
{
    double fs = 48000.0;
    int hop = 64, look = 64;

    if (argc >= 2 && !strcmp(argv[1], "wcet")) {    // worst-case test
        char plat[96];
        snprintf(plat, sizeof plat, "zp_bench (POSIX), compiler %s", __VERSION__);
        zp_selftest_wcet(&zp, &zp2, now_ns, 1000.0, print_line, argc >= 3 ? atol(argv[2]) : 36000L, plat);
        return 0;
    }
    /* Will be in file mode when the first argument is not a number (timing mode: hops runs config) */
    if (argc >= 4 && strspn(argv[1], "0123456789") != strlen(argv[1])) {
        int est = parse_est(argv[3]);
        FILE *fi, *fo;
        float inb[ZP_MAX_HOP], outb[ZP_MAX_HOP];
        zp_float xi[ZP_MAX_HOP], yo[ZP_MAX_HOP];
        size_t n; int i;
        if (argc >= 6) { hop = atoi(argv[4]); look = atoi(argv[5]); }
        if (argc >= 7) fs = atof(argv[6]);
        if (est < 0 || zp_init(&zp, hop, look, 1) != 0) { fprintf(stderr, "bad arguments\n"); return 1; }
#ifdef ZP_WITH_MODEL
        zp_attach_nn(&zp, &zp_nn_model);
#endif
        demo_eq(&zp, fs);
        zp_set_estimator(&zp, (zp_est_t)est);
        fi = fopen(argv[1], "rb"); fo = fopen(argv[2], "wb");
        if (!fi || !fo) { fprintf(stderr, "cannot open files\n"); return 1; }
        while ((n = fread(inb, sizeof(float), (size_t)hop, fi)) > 0) {
            for (i = 0; i < hop; i++) xi[i] = (i < (int)n) ? (zp_float)inb[i] : 0;
            zp_process_hop(&zp, xi, yo);
            for (i = 0; i < hop; i++) outb[i] = (float)yo[i];
            fwrite(outb, sizeof(float), (size_t)hop, fo);
        }
        fclose(fi); fclose(fo);
        fprintf(stderr, "done; output is delayed by %d samples\n", zp_latency(&zp));
        return 0;
    }

    {                                                /* timing mode */
        const zp_nn_t *nn = 0;
        int hops = argc >= 2 ? atoi(argv[1]) : 3000, runs = argc >= 3 ? atoi(argv[2]) : 3;
        char plat[96];
#ifdef ZP_WITH_MODEL
        nn = &zp_nn_model;
#endif
        snprintf(plat, sizeof plat, "zp_bench (POSIX), compiler %s", __VERSION__);
        printf("# zero-phase EQ self-test\n");
        printf("# modes: ref = first implementation, mono = optimised, stereo = optimised, both channels\n");
        zp_selftest_run(&zp, &zp2, nn, now_ns, 1000.0, print_line, hops, runs, plat,
                        argc >= 4 ? argv[3] : NULL);
    }
    return 0;
}
