# Daisy Seed timing and consistency self-test.
#
#   make                       zir, zir-L128, lpctiny, lpctiny-D128, lpclite in the modes ref /
#                              mono / stereo (internal flash)
#   make program-dfu           flash it 
#   make WCET=1                worst-case test: every hop timed, two channels
#
#   make WITH_NN=1             lpc and nn in the modes ref / mono (one instance; runs from SRAM)
#   make WITH_NN=1 program-dfu flash it (the Daisy bootloader must be installed once first:
#                              make program-boot)


TARGET = zp_selftest_daisy

LIBDAISY_DIR ?= $(HOME)/DaisyExamples/libDaisy
ifeq ($(wildcard $(LIBDAISY_DIR)/core/Makefile),)
$(error libDaisy not found at "$(LIBDAISY_DIR)". Edit LIBDAISY_DIR in this Makefile or run: make LIBDAISY_DIR=/path/to/libDaisy)
endif

# The zprt sources are used in place (relative paths: make cannot handle spaces in the
# path of the repository folder, so never replace these by absolute paths).
ZP_C   = ../../c
ZP_MOD = ../../models

CPP_SOURCES = main.cpp
C_SOURCES   = selftest_runner.c $(ZP_C)/zprt.c
C_INCLUDES  = -I$(ZP_C) -I$(ZP_C)/examples

# Float audio path; hop and look-ahead up to 128 (lpctiny-D128, zir-L128); 5 sections; one
# LPC scratch for both channels, in DTCM.
C_DEFS += -DZP_MAX_HOP=128 -DZP_MAX_LOOKAHEAD=128 -DZP_MAX_SECTIONS=5 -DZP_SHARED_WORK=1 \
          -DZP_WORK_SECTION='".dtcmram_bss"'
# -fno-tree-loop-distribute-patterns: keep the copy loops in zprt.c as loops; otherwise gcc
# turns them into calls to the newlib-nano memcpy, which copies byte by byte.
OPT     = -O3 -fno-tree-loop-distribute-patterns
# LPC analysis in double (Cortex-M7 has a double-precision FPU).
# make LPC_DOUBLE=0 : LPC analysis in float, as in the PC / Raspberry Pi builds (comparison only)
ifneq ($(LPC_DOUBLE),0)
C_DEFS += -DZP_LPC_DOUBLE
endif

ifeq ($(WCET),1)
C_DEFS += -DZP_RUN_WCET -DZP_ENABLE_SPREAD=1
endif

ifeq ($(WITH_NN),1)
# The model (~170 kB of constants) does not fit the 128 kB internal flash: the program is
# stored in QSPI flash and copied to SRAM by the Daisy bootloader at power-up.
# Full LPC limits; the Psi table covers horizons up to 512 (DTCM), so lpc and nn (horizon
# 1024) use the cascades in the optimised path as well.
APP_TYPE    = BOOT_SRAM
C_DEFS     += -DZP_WITH_MODEL -DZP_PSI_HORIZON=512
C_INCLUDES += -I$(ZP_MOD)
else
C_DEFS     += -DZP_MAX_LPC_ORDER=16 -DZP_MAX_LPC_WINDOW=1024 -DZP_MAX_HORIZON=512 -DZP_ENABLE_NN=0
endif

SYSTEM_FILES_DIR = $(LIBDAISY_DIR)/core
include $(SYSTEM_FILES_DIR)/Makefile
