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
- `experiments/` — scripts, results and listening-test site of the additional experiments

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
The models trained on recordings plus synthetic material are `models/zp_nn_music_div.npz` and `models/zp_nn_music_div.h`.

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

## 6. Experiments

`experiments/` holds the scripts of the additional experiments: horizon and truncation of the
future, operating limits, LPC ablation, error per band, crossfade shapes, linear-phase FIR
baselines, extreme settings, earlier real-time zero-phase schemes, a GRU baseline, network size,
code dimension, normalized Gramian, reliability gate, statistics on recordings, PEAQ and the
MUSHRA listening test. `experiments/results/` holds their results; every script rewrites its
own file.

Extra packages: `pip install matplotlib` (figures) and, only for `rev_gru.py`, `pip install torch`.

The recordings are MUSDB18-HQ (https://sigsep.github.io/datasets/musdb.html), licensed for
non-commercial research and therefore not included. Download it, then (optional, faster):

```bash
python experiments/rev_extract.py /path/to/musdb18hq/test  experiments/_data/musdb_test_30s_48k.npz
python experiments/rev_extract.py /path/to/musdb18hq/train experiments/_data/musdb_train_30s_48k.npz
```

Every script that takes `--wav-dir` accepts the dataset folder or the `.npz` file.

```bash
python experiments/rev_synth.py horizon      # also: limits ablation bands crossfade fir extreme proxy codeerr spread
python experiments/rev_music.py eval --wav-dir experiments/_data/musdb_test_30s_48k.npz --part A   # also BC, D128
python experiments/rev_music.py stats        # paired tests, confidence intervals, frame-wise analysis
python experiments/rev_prior.py              # earlier schemes at equal total latency
python experiments/rev_gru.py train --setting A --lookahead 0 && python experiments/rev_gru.py eval --setting A --lookahead 0
python experiments/rev_train.py arch --wav-dir experiments/_data/musdb_train_30s_48k.npz   # also rank, norm, music-div
python experiments/rev_gate.py synthetic     # and: rev_gate.py music --wav-dir ...
python experiments/rev_figures.py            # figures -> figures/
```

The first lines of each script list all its options. PEAQ (`rev_peaq.py`) needs GstPEAQ:
`bash scripts/build_gstpeaq.sh`. The listening test is described in
`experiments/mushra_site/README.md`; its stimuli are rendered with
`python experiments/rev_listening.py export --wav-dir /path/to/musdb18hq/test`, and the answers
are analysed with `python experiments/rev_mushra_analysis.py <folder of result files>`.
`experiments/results/mushra.json` holds the summary of the test (scores, confidence intervals, tests and
the listener background as counts); the individual answer files are not included.
