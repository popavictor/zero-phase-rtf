# Zero-phase EQ timing self-test on an STM32F103C8 ("Blue Pill") with an ST-Link V2.
#
#   make              build build/zp_selftest_f103.elf / .bin / .hex and print the sizes
#   make run          build, program through the ST-Link, start, show the output (OpenOCD +
#                     semihosting). Leave it running until "==== done", then Ctrl+C.
#   make flash        program only; the test then starts at once and prints on PA9 only
#                     (no semihosting, so it also runs with the ST-Link unplugged)
#   make monitor      reset and show the output again without reprogramming
#   make stflash      program with st-flash (stlink tools) instead of OpenOCD
#   make clean
#
# Options:  FLASH_KB=128      if the image does not fit in 64 kB and your chip has 128 kB
#           GCC_PATH=/path/   directory of arm-none-eabi-gcc if it is not on the PATH
#
# zprt is used in place from ../../c (same files as the PC, Raspberry Pi, Daisy Seed and
# ESP32 builds). -O3 -fno-tree-loop-distribute-patterns as on the other boards. Different
# from the other boards, because the chip has 20 kB of RAM: hop and look-ahead 64, at most
# 5 sections, LPC limits order 8 / window 512 / horizon 256, no Psi table, no neural model,
# one instance (no stereo), 500 hops per measurement. Runs zir and lpctiny in the modes ref
# and mono; the other measurements print n/a.

TARGET   = zp_selftest_f103
BUILD    = build
ZP       = ../../c
FLASH_KB ?= 64

CC      = $(GCC_PATH)arm-none-eabi-gcc
OBJCOPY = $(GCC_PATH)arm-none-eabi-objcopy
SIZE    = $(GCC_PATH)arm-none-eabi-size
OPENOCD ?= openocd

MCU     = -mcpu=cortex-m3 -mthumb -mfloat-abi=soft
ZPDEFS  = -DZP_MAX_SECTIONS=5 -DZP_MAX_HOP=64 -DZP_MAX_LOOKAHEAD=64 -DZP_ENABLE_NN=0 \
          -DZP_MAX_LPC_ORDER=8 -DZP_MAX_LPC_WINDOW=512 -DZP_MAX_HORIZON=256 \
          -DZP_ENABLE_PSI=0 -DZP_SHARED_WORK=1
CFLAGS  = $(MCU) -O3 -fno-tree-loop-distribute-patterns -std=c99 -Wall -Wextra \
          -ffunction-sections -fdata-sections -g3 $(ZPDEFS) $(EXTRA_CFLAGS) \
          -I. -I$(ZP) -I$(ZP)/examples
LDFLAGS = $(MCU) -T STM32F103C8.ld -Wl,--defsym=FLASH_KB=$(FLASH_KB) \
          --specs=nano.specs --specs=nosys.specs -nostartfiles -Wl,--gc-sections \
          -Wl,-Map=$(BUILD)/$(TARGET).map -Wl,--print-memory-usage

SRCS = main.c selftest_runner.c startup_stm32f103.c $(ZP)/zprt.c
OBJS = $(addprefix $(BUILD)/,$(notdir $(SRCS:.c=.o)))
vpath %.c . $(ZP)

all: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O binary $< $(BUILD)/$(TARGET).bin
	$(OBJCOPY) -O ihex $< $(BUILD)/$(TARGET).hex
	$(SIZE) $<

$(BUILD)/%.o: %.c selftest_runner.h $(ZP)/zprt.h $(ZP)/examples/zp_selftest.h Makefile | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJS) STM32F103C8.ld
	$(CC) $(OBJS) $(LDFLAGS) -lm -o $@

$(BUILD):
	mkdir -p $@

# OpenOCD: program, then reset with semihosting enabled; the test output appears here.
run: all
	$(OPENOCD) -f openocd.cfg -c "program $(BUILD)/$(TARGET).elf verify" -c "zp_start"

flash: all
	$(OPENOCD) -f openocd.cfg -c "program $(BUILD)/$(TARGET).elf verify reset exit"

monitor:
	$(OPENOCD) -f openocd.cfg -c "init" -c "zp_start"

stflash: all
	st-flash --reset write $(BUILD)/$(TARGET).bin 0x08000000

clean:
	rm -rf $(BUILD)

.PHONY: all run flash monitor stflash clean
