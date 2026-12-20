# Builds the command-line test bench on a PC or a Raspberry Pi.
#   make                          zero / zir / lpc estimators
#   make MODEL=../models/zp_nn.h  also the neural estimator (needed for the full self-test)
#   make LPC_DOUBLE=1             float audio path, double-precision LPC analysis
#   make SPREAD=1                 also the spread LPC refit (needed for ./zp_bench wcet)
# Run the self-test:  ./zp_bench        worst-case test:  ./zp_bench wcet
CC      ?= cc
CFLAGS  ?= -O3 -std=c99 -Wall -Wextra
ifdef MODEL
CFLAGS  += -DZP_WITH_MODEL -DZP_MODEL_HEADER='"$(abspath $(MODEL))"'
endif
ifdef LPC_DOUBLE
CFLAGS  += -DZP_LPC_DOUBLE
endif
ifdef SPREAD
CFLAGS  += -DZP_ENABLE_SPREAD=1
endif

zp_bench: zprt.c zprt.h examples/zp_bench.c examples/zp_selftest.h
	$(CC) $(CFLAGS) -I. -Iexamples zprt.c examples/zp_bench.c -o $@ -lm

clean:
	rm -f zp_bench
	rm -rf build
