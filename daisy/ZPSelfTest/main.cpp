// Self-test: execution time of one hop on the Daisy Seed (STM32H750, Cortex-M7 at 480 MHz).
//
// Runs the shared self-test (c/examples/zp_selftest.h) and prints its result lines over
// USB serial (open a serial monitor to start it).
//
// Timing uses the Cortex-M7 cycle counter (DWT->CYCCNT, 1 count per CPU cycle).
// The audio codec is not started: nothing else runs while the test executes.
#include <string.h>
#include "daisy_seed.h"
#include "selftest_runner.h"

using namespace daisy;

static DaisySeed hw;

static unsigned long CpuCycles() { return DWT->CYCCNT; }

static void EnableCycleCounter()
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->LAR = 0xC5ACCE55;   // unlock the DWT registers (needed on the Cortex-M7)
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

// Prints x with `decimals` decimals (the libDaisy printf has no %f).
static void FormatFixed(char *buf, size_t len, float x, int decimals)
{
    int scale = 1;
    for (int i = 0; i < decimals; i++) scale *= 10;
    bool neg = x < 0.0f;
    if (neg) x = -x;
    long long v = (long long)(x * (float)scale + 0.5f);
    snprintf(buf, len, "%s%ld.%0*ld", neg ? "-" : "", (long)(v / scale), decimals,
             (long)(v % scale));
}

static void PrintLine(const char *s) { hw.PrintLine("%s", s); }

int main(void)
{
    hw.Init(true);            // true = boost the CPU clock to 480 MHz (default would be 400)
    EnableCycleCounter();
    hw.SetLed(true);
    hw.StartLog(true);        // waits until a serial monitor opens the USB port
    System::Delay(500);

    // Clock check: count CPU cycles over 200 ms of the libDaisy microsecond timer.
    uint32_t c0 = DWT->CYCCNT, u0 = System::GetUs();
    System::Delay(200);
    uint32_t c1 = DWT->CYCCNT, u1 = System::GetUs();
    float measured_mhz = (float)(c1 - c0) / (float)(u1 - u0);
    double cycles_per_us = (double)System::GetSysClkFreq() / 1.0e6;

    char a[24];
    hw.PrintLine("==== zero-phase EQ self-test on Daisy Seed ====");
    FormatFixed(a, sizeof a, measured_mhz, 1);
    hw.PrintLine("ZP|I|clock|%lu Hz nominal, %s MHz measured", (unsigned long)System::GetSysClkFreq(), a);
    hw.PrintLine("ZP|I|daisy build|%s, neural model %s, %d hops per measurement, %d runs (a few minutes)",
#ifdef BOOT_APP
                 "BOOT_SRAM (bootloader)",
#else
                 "BOOT_NONE (internal flash)",
#endif
                 zpd_has_model() ? "included: lpc and nn are measured" : "not included",
                 ZPD_HOPS, ZPD_RUNS);

    zpd_run(CpuCycles, cycles_per_us, PrintLine,
            "Daisy Seed (STM32H750, Cortex-M7 at 480 MHz), arm-none-eabi-gcc " __VERSION__ " -O3");
    hw.PrintLine("==== done ====");

    for (;;) {                // slow blink = finished
        hw.SetLed(true);
        System::Delay(100);
        hw.SetLed(false);
        System::Delay(900);
    }
}
