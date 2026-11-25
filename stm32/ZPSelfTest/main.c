/* Self-test: execution time of one hop on an STM32F103C8 ("Blue Pill", Cortex-M3, 72 MHz,
 * no floating-point unit: every float operation is a library call).
 *
 * Runs the shared self-test (c/examples/zp_selftest.h) and prints its result lines.
 *
 * Output goes to two places at once:
 *   - semihosting through the ST-Link (shown in the OpenOCD window), used only when the
 *     program was started by "make run" or "make monitor", and
 *   - USART1 TX = pin PA9, 115200 8N1, for an optional 3.3 V USB-serial adapter.
 *
 * Timing uses the DWT cycle counter (as on the Daisy Seed), read as a 32-bit count of
 * 16-cycle ticks (the self-test now sums in 64 bits, so plain cycles would also work). If
 * the chip has no working DWT (some clones), SysTick is used instead; the report says which.
 * The board's LED (PC13) is on while the test runs, blinks slowly when it is done and
 * quickly after a fault.
 */
#include <stdint.h>
#include "selftest_runner.h"

/* ---- registers (RM0008) --------------------------------------------------------------- */
#define REG(a) (*(volatile uint32_t *)(a))
#define RCC_CR        REG(0x40021000)
#define RCC_CFGR      REG(0x40021004)
#define RCC_APB2ENR   REG(0x40021018)
#define FLASH_ACR     REG(0x40022000)
#define GPIOA_CRH     REG(0x40010804)
#define GPIOC_CRH     REG(0x40011004)
#define GPIOC_BSRR    REG(0x40011010)
#define USART1_SR     REG(0x40013800)
#define USART1_DR     REG(0x40013804)
#define USART1_BRR    REG(0x40013808)
#define USART1_CR1    REG(0x4001380C)
#define SCB_CPUID     REG(0xE000ED00)
#define DHCSR         REG(0xE000EDF0)
#define DEMCR         REG(0xE000EDFC)
#define DWT_CTRL      REG(0xE0001000)
#define DWT_CYCCNT    REG(0xE0001004)
#define SYST_CSR      REG(0xE000E010)
#define SYST_RVR      REG(0xE000E014)
#define SYST_CVR      REG(0xE000E018)
#define DBGMCU_IDCODE REG(0xE0042000)
#define FLASH_SIZE_KB (*(volatile uint16_t *)0x1FFFF7E0)

#define TICK_SHIFT 4                       // 1 tick = 16 CPU cycles
#define BAUD 115200u

static uint32_t sysclk_hz = 8000000u;      // HSI after reset
static const char *clock_src = "HSI 8 MHz (no PLL)";
static int use_dwt = 0;

/* ---- clock: HSE 8 MHz x 9 = 72 MHz; HSI/2 x 16 = 64 MHz if the crystal does not start ---- */
static void clock_init(void)
{
#ifndef ZP_EMU
    uint32_t t;
    FLASH_ACR = (1u << 4) | 2u;            // prefetch buffer on, 2 wait states (48-72 MHz)
    RCC_CR |= 1u << 16;                    // HSEON
    for (t = 0; t < 200000u && !(RCC_CR & (1u << 17)); t++) { }
    if (RCC_CR & (1u << 17)) {             // HSERDY: PLL from HSE, x9
        RCC_CFGR = (1u << 16) | (7u << 18) | (4u << 8);   // PLLSRC=HSE, PLLMUL=9, APB1=/2
        sysclk_hz = 72000000u;
        clock_src = "HSE 8 MHz x 9 (PLL) = 72 MHz";
    } else {                               // no crystal: HSI/2 x 16
        RCC_CR &= ~(1u << 16);
        RCC_CFGR = (14u << 18) | (4u << 8);               // PLLSRC=HSI/2, PLLMUL=16, APB1=/2
        sysclk_hz = 64000000u;
        clock_src = "HSI/2 x 16 (PLL) = 64 MHz  -- HSE crystal did not start!";
    }
    RCC_CR |= 1u << 24;                    // PLLON
    for (t = 0; t < 200000u && !(RCC_CR & (1u << 25)); t++) { }
    if (!(RCC_CR & (1u << 25))) {          // PLL did not lock: stay on HSI
        sysclk_hz = 8000000u;
        clock_src = "HSI 8 MHz -- PLL did not lock!";
        return;
    }
    RCC_CFGR |= 2u;                        // SW = PLL
    for (t = 0; t < 200000u && ((RCC_CFGR >> 2) & 3u) != 2u; t++) { }
#endif
}

/* ---- output: USART1 (PA9) and semihosting ------------------------------------------------ */
static void io_init(void)
{
#ifndef ZP_EMU
    RCC_APB2ENR |= (1u << 0) | (1u << 2) | (1u << 4) | (1u << 14); // AFIO, GPIOA, GPIOC, USART1
    GPIOA_CRH = (GPIOA_CRH & ~(0xFu << 4)) | (0xBu << 4);   // PA9: alternate push-pull 50 MHz
    GPIOC_CRH = (GPIOC_CRH & ~(0xFu << 20)) | (0x2u << 20); // PC13: output push-pull 2 MHz */
    USART1_BRR = (sysclk_hz + BAUD / 2) / BAUD;             // USART1 runs on APB2 = SYSCLK
    USART1_CR1 = (1u << 13) | (1u << 3);                    // UE, TE
#endif
}

static void led(int on)
{
#ifndef ZP_EMU
    GPIOC_BSRR = on ? (1u << (13 + 16)) : (1u << 13);       // LED is on when PC13 is low
#else
    (void)on;
#endif
}

/* Semihosting is used only when "make run" / "make monitor" started the program: OpenOCD
 * then writes SEMIHOST_MAGIC to the first word of RAM (section .noinit, not cleared at
 * start-up) before letting the core run. The word is cleared at once, so a later press of
 * RESET without OpenOCD does not use semihosting: a BKPT with nobody listening would stop
 * the core (DHCSR.C_DEBUGEN stays set until the next power-on). */
#define SEMIHOST_MAGIC 0x5E31A0C5u
__attribute__((section(".noinit"))) volatile uint32_t semihost_request;
static int semihost;

static void semihosting_init(void)
{
#ifdef ZP_FORCE_SEMIHOST
    semihost = 1;
#else
    semihost = semihost_request == SEMIHOST_MAGIC && (DHCSR & 1u) != 0;  // C_DEBUGEN
#endif
    semihost_request = 0;
}

static void sh_write0(const char *s)       // SYS_WRITE0
{
    register uint32_t r0 __asm__("r0") = 4;
    register const char *r1 __asm__("r1") = s;
    __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
}

static char line[200];
static unsigned line_len;

static void put_c(char c)
{
#ifndef ZP_EMU
    if (c == '\n') { while (!(USART1_SR & (1u << 7))) { } USART1_DR = '\r'; }
    while (!(USART1_SR & (1u << 7))) { }   // TXE
    USART1_DR = (uint8_t)c;
#endif
    line[line_len++] = c;
    if (c == '\n' || line_len == sizeof line - 1) {
        line[line_len] = 0;
        if (semihost) sh_write0(line);
        line_len = 0;
    }
}

static void put_s(const char *s) { while (*s) put_c(*s++); }

static void put_u(uint32_t v)
{
    char b[11]; int i = 0;
    do { b[i++] = (char)('0' + v % 10u); v /= 10u; } while (v);
    while (i) put_c(b[--i]);
}

static void put_hex(uint32_t v, int digits)
{
    put_s("0x");
    while (digits--) put_c("0123456789ABCDEF"[(v >> (4 * digits)) & 0xFu]);
}

/* fixed-point print of v with `dec` decimals, right-aligned in `width` characters */
static void put_f(double v, int dec, int width)
{
    char b[24]; int i = 0, neg = v < 0, k;
    uint64_t scale = 1, n;
    for (k = 0; k < dec; k++) scale *= 10u;
    if (neg) v = -v;
    n = (uint64_t)(v * (double)scale + 0.5);
    for (k = 0; k < dec; k++) { b[i++] = (char)('0' + (int)(n % 10u)); n /= 10u; }
    if (dec) b[i++] = '.';
    do { b[i++] = (char)('0' + (int)(n % 10u)); n /= 10u; } while (n);
    if (neg) b[i++] = '-';
    for (k = i; k < width; k++) put_c(' ');
    while (i) put_c(b[--i]);
}

/* ---- cycle counter: DWT (32 bit, extended in software) or SysTick (24 bit + interrupt) ---- */
static volatile uint32_t systick_wraps;
static uint32_t dwt_last, dwt_high;

void SysTick_Handler(void) { systick_wraps++; }

static void counter_init(void)
{
    uint32_t a, i;
    DEMCR |= 1u << 24;                     // TRCENA
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;                        // CYCCNTENA
    a = DWT_CYCCNT;
    for (i = 0; i < 1000u; i++) __asm__ volatile("nop");
    use_dwt = DWT_CYCCNT != a;
    if (!use_dwt) {                        // fall back to SysTick on the CPU clock
        SYST_RVR = 0x00FFFFFFu;
        SYST_CVR = 0;
        SYST_CSR = 7u;                     // CLKSOURCE = CPU, TICKINT, ENABLE
    }
}

static uint64_t cycles64(void)
{
    if (use_dwt) {                         // called at least once per hop: never misses a wrap
        uint32_t c = DWT_CYCCNT;
        if (c < dwt_last) dwt_high++;
        dwt_last = c;
        return ((uint64_t)dwt_high << 32) | c;
    } else {
        uint32_t w1, v, w2;
        do { w1 = systick_wraps; v = SYST_CVR; w2 = systick_wraps; } while (w1 != w2);
        return ((uint64_t)w1 << 24) | (0x00FFFFFFu - v);
    }
}

/* the clock handed to zp_selftest(): 16-cycle ticks, wraps every 2^32 ticks (~16 min) */
static unsigned long ticks(void) { return (unsigned long)(uint32_t)(cycles64() >> TICK_SHIFT); }

static void delay_ms(uint32_t ms)
{
#ifdef ZP_EMU
    (void)ms; return;                      // the emulator's counters need not advance
#endif
    uint64_t end = cycles64() + (uint64_t)ms * (sysclk_hz / 1000u);
    while (cycles64() < end) { }
}

void HardFault_Handler(void)
{
    uint32_t i;
    put_s("\n!!! HardFault !!!\n");
    for (;;) {
        led(1); for (i = 0; i < 300000u; i++) __asm__ volatile("nop");
        led(0); for (i = 0; i < 300000u; i++) __asm__ volatile("nop");
    }
}

extern uint32_t _sdata, _ebss, _estack, _flash_used;

static void print_line(const char *s) { put_s(s); put_c('\n'); }

int main(void)
{
    double tick_us, ticks_per_us;
    uint32_t cpuid, idcode;

    semihosting_init();
    clock_init();
    io_init();
    counter_init();
    led(1);
    delay_ms(300);
    tick_us = (double)(1u << TICK_SHIFT) / ((double)sysclk_hz * 1e-6);
    ticks_per_us = 1.0 / tick_us;

    cpuid = SCB_CPUID;
    idcode = DBGMCU_IDCODE;
    put_s("\n==== zero-phase EQ self-test on STM32F103 ====\n");
    put_s("ZP|I|chip|CPUID "); put_hex(cpuid, 8);
    put_s(" (Cortex-M"); put_c(((cpuid >> 4) & 0xFFFu) == 0xC23u ? '3' : '?');
    put_s(" r"); put_u((cpuid >> 20) & 0xFu); put_s("p"); put_u(cpuid & 0xFu);
    put_s("), DBGMCU_IDCODE "); put_hex(idcode, 8);
    put_s(", flash size register "); put_u(FLASH_SIZE_KB); put_s(" kB\n");
    put_s("ZP|I|clock|"); put_s(clock_src); put_s("; flash 2 wait states, prefetch on\n");
    put_s("ZP|I|output|USART1 (PA9, 115200 8N1)"); put_s(semihost ? " and semihosting\n" : "\n");
    put_s("ZP|I|timer|"); put_s(use_dwt ? "DWT cycle counter" : "SysTick (DWT not counting on this chip)");
    put_s(", 1 tick = 16 cycles\n");
    put_s("ZP|I|RAM|"); put_u((uint32_t)((uintptr_t)&_ebss - (uintptr_t)&_sdata));
    put_s(" bytes static of 20480 (2048 kept for the stack); flash image ");
    put_u((uint32_t)(uintptr_t)&_flash_used); put_s(" bytes\n");
    put_s("ZP|I|limits|hop and look-ahead 64, LPC order 8 / window 512 / horizon 256, no Psi table,\n"
          "    one instance: zir, lpctiny (ref, mono); everything else n/a (20 kB of RAM)\n");
    {   /* diagnostic: the filter design runs in double, emulated in software */
        unsigned long t = zpe_time_set_sos(ticks);
        put_s("ZP|I|design + zp_set_sos of the 5-band EQ (us, not part of the hop time)|");
        put_f((double)t * tick_us, 1, 0);
        put_s("\n");
    }
    put_s("(500 hops per measurement, 3 runs: about 3 minutes; the LED stays on)\n");

    zpe_run(ticks, ticks_per_us, print_line,
            "STM32F103C8 (Cortex-M3, no FPU), GCC " __VERSION__ " -O3, soft-float");
    put_s("==== done ====\n");
    put_s("(Press RESET on the board to run again.)\n");

    for (;;) { led(1); delay_ms(500); led(0); delay_ms(500); }
}
