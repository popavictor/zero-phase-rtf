/* Self-test: execution time of one hop on the ESP32-S3 (Xtensa LX7, single-precision FPU).
 *
 * Runs the shared self-test (c/examples/zp_selftest.h) and prints its result lines on the
 * serial console (UART0 = the board's "COM" USB-C port).
 *
 * Timing uses the CPU cycle counter (CCOUNT, 1 count per CPU cycle) instead of
 * esp_timer_get_time() (1 us resolution), as the Daisy Seed test uses DWT->CYCCNT.
 * CCOUNT belongs to one core, so the test runs in a task pinned to core 1. Wi-Fi,
 * Bluetooth and the audio interface are not started; only the FreeRTOS tick interrupt
 * runs on that core while the test executes.
 */
#include <stdio.h>
#include <inttypes.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#include "esp_timer.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_system.h"
#include "sdkconfig.h"
#include "selftest_runner.h"

#define CPU_MHZ CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ   // 240, set in sdkconfig.defaults

static unsigned long cpu_cycles(void) { return (unsigned long)esp_cpu_get_cycle_count(); }

static void print_line(const char *line) { printf("%s\n", line); fflush(stdout); }

static void selftest_task(void *arg)
{
    const double cycles_per_us = (double)CPU_MHZ;
    esp_chip_info_t chip;
    uint32_t flash_bytes = 0;
    char platform[160];
    (void)arg;

    vTaskDelay(pdMS_TO_TICKS(1000));   // time to open the monitor after a reset

    /* Clock check: count CPU cycles over 200 ms of the esp_timer microsecond clock. */
    {
        uint32_t c0 = esp_cpu_get_cycle_count();
        int64_t u0 = esp_timer_get_time();
        vTaskDelay(pdMS_TO_TICKS(200));
        uint32_t c1 = esp_cpu_get_cycle_count();
        int64_t u1 = esp_timer_get_time();
        float measured_mhz = (float)(uint32_t)(c1 - c0) / (float)(u1 - u0);

        esp_chip_info(&chip);
        esp_flash_get_size(NULL, &flash_bytes);
        printf("\n==== zero-phase EQ self-test on ESP32-S3 ====\n");
        printf("ZP|I|chip|%s rev v%d.%d, %d cores, flash %" PRIu32 " MB\n",
               CONFIG_IDF_TARGET, chip.revision / 100, chip.revision % 100, chip.cores,
               flash_bytes / (1024 * 1024));
        printf("ZP|I|clock|%d MHz nominal, %.1f MHz measured; test task on core %d\n",
               CPU_MHZ, measured_mhz, xPortGetCoreID());
    }
    printf("ZP|I|neural model|%s\n", zpe_prepare_model());
    printf("ZP|I|free internal RAM after set-up|%u bytes\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    {   /* Diagnostic: the filter design runs in double, which this CPU emulates in software.
           It is outside the audio path (zp_set_sos is called when the user moves a control). */
        unsigned long c = zpe_time_set_sos(cpu_cycles);
        printf("ZP|I|design + zp_set_sos of the 5-band EQ (us, not part of the hop time)|%.1f\n",
               (double)c / cycles_per_us);
    }
    printf("(%d hops per measurement, %d runs: this takes a few minutes)\n", ZPE_HOPS, ZPE_RUNS);
    fflush(stdout);

    snprintf(platform, sizeof platform, "ESP32-S3 rev v%d.%d (Xtensa LX7) at %d MHz, ESP-IDF %s, GCC %s -O3",
             chip.revision / 100, chip.revision % 100, CPU_MHZ, esp_get_idf_version(), __VERSION__);
    zpe_run(cpu_cycles, cycles_per_us, print_line, platform);
    printf("==== done ====\n");
    printf("(Press RST, or Ctrl+T then Ctrl+R in the monitor, to run again.)\n");
    fflush(stdout);

    vTaskDelete(NULL);
}

void app_main(void)
{
    /* Core 1, highest priority: nothing else is scheduled there while the test runs. */
    xTaskCreatePinnedToCore(selftest_task, "zp_selftest", 16384, NULL,
                            configMAX_PRIORITIES - 1, NULL, 1);
}
