# zprt — real-time zero-phase IIR equalizer

A block-based zero-phase equalizer (peak, shelving, low/high-pass biquads) with a latency of a
few dozen samples. The state of the time-reversed filter at each block edge is estimated from
the past signal by one of four estimators: `zero`, `zir`, `lpc` (linear prediction) or
`neural` (LPC + a small neural network).

- `zprt/` — Python implementation
- `c/` — portable C99 core (`zprt.c`, `zprt.h`) and a PC test program
- `daisy/`, `esp32/`, `stm32/` — test projects for the microcontroller boards
- `models/zp_nn.*` — trained neural model (`.npz` for Python, `.h` for C)
- `scripts/` — training and demo
- `tests/` — pytest suite
- `demo/audio/` — sample audio files

## 1. Install with conda

```bash
conda env create -f environment.yml     # creates the environment "zprt" and installs the requirements
conda activate zprt
```

The C parts also need a C compiler: on macOS `xcode-select --install`, on Linux
`sudo apt install build-essential`.

## 2. Test

```bash
python -m pytest tests -q
```

## 3. Train the neural network

```bash
python scripts/train_nn.py --out models/my_model                          # synthetic training signals
python scripts/train_nn.py --wav-dir /path/to/wavs --out models/my_model  # your own recordings (.wav, at least 6 files)
```

This writes `models/my_model.npz` (Python) and `models/my_model.h` (C). Use it in the demo with
`--model models/my_model.npz`.
The models trained on synthetic training signals are `models/zp_nn.npz` and `models/zp_nn.h`.
The models trained on recordings from MUSDB18-HQ are `models/zp_nn_music.npz` and `models/zp_nn_music.h`.

## 4. Compile

### PC

```bash
cd c
make MODEL=../models/zp_nn.h
./zp_bench                  # runs the self-test
make clean && make SPREAD=1 && ./zp_bench wcet   # worst-case test: every hop timed, stereo
```

### Raspberry Pi

Copy the repository to the Pi, then on the Pi:

```bash
sudo apt install build-essential
cd c
make MODEL=../models/zp_nn.h
./zp_bench
```

### Daisy Seed

Requires the Arm GCC toolchain (`arm-none-eabi-gcc`) and
[libDaisy](https://github.com/electro-smith/libDaisy), built in `~/DaisyExamples/libDaisy`
(otherwise add `LIBDAISY_DIR=/path/to/libDaisy` to the `make` commands).

```bash
cd daisy/ZPSelfTest
make                            # -> build/zp_selftest_daisy.bin
make clean && make WITH_NN=1    # variant with the neural estimator (needs the Daisy bootloader)
make clean && make WCET=1       # worst-case test: every hop timed, two channels
```

### ESP32-S3

Requires [ESP-IDF v5.5](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/get-started/).

```bash
. ~/esp/esp-idf/export.sh               # path of your ESP-IDF installation
cd esp32/ZPSelfTest
idf.py set-target esp32s3
idf.py build                            # -> build/zp_selftest_esp32.bin
idf.py -B build_nn -DZP_NN=1 build      # variant with the neural estimator
idf.py -B build_wcet -DZP_WCET=1 build  # worst-case test: every hop timed, two channels
```

### STM32 (STM32F103C8)

Requires the Arm GCC toolchain (`arm-none-eabi-gcc`).

```bash
cd stm32/ZPSelfTest
make                        # -> build/zp_selftest_f103.elf / .bin / .hex
```

## 5. Demo (PC)

```bash
python scripts/demo.py                       # processes demo/audio/*.wav with the LPC estimator
python scripts/demo.py --estimator neural    # zero | zir | lpc | neural
python scripts/demo.py --inputs my_song.wav  # own WAV file
```

The processed files are written to `demo/output/`: `<name>_<estimator>.wav` (real-time
zero-phase EQ) and `<name>_offline.wav` (exact offline zero-phase EQ, for comparison).