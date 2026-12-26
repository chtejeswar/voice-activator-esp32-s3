# Low Latency and Efficient Voice Activator for Edge Devices (SIH26172)

Offline, open-source voice control on an ESP32-S3 N16R8 with an INMP441 microphone:

```
"Hello ESP"  ──►  stage 1: your openWakeWord model  ──►  "Turn on red"  ──►  stage 2: command model  ──►  LED
```

## 1. Hardware and wiring

Board: ESP32-S3-N16R8 dual USB-C board (silkscreen "678AB V0.0.1").

| From | To | Notes |
|---|---|---|
| INMP441 VDD | 3V3 | 3.3 V only |
| INMP441 GND | GND | |
| INMP441 L/R | GND | microphone sends on the LEFT I2S slot |
| INMP441 SD | GPIO4 | I2S data in |
| INMP441 SCK | GPIO5 | I2S bit clock (1.024 MHz) |
| INMP441 WS | GPIO6 | I2S word select (16 kHz) |
| LED 1 | GPIO15 → 330 Ω → LED anode (+, long leg); LED cathode (−, short leg) → GND | active-high |
| LED 2 | GPIO16 → 330 Ω → LED (+); LED (−) → GND | active-high |
| LED 3 | GPIO17 → 330 Ω → LED (+); LED (−) → GND | active-high |
| RGB LED | onboard WS2812, GPIO48 (default) | confirm with LED_TEST mode |

```
           ESP32-S3 (bottom header)                       INMP441
   3V3 ─────────────────────────────────────────────────── VDD
   GND ──────────────────────────────────────┬──────────── GND
                                             └──────────── L/R
   GPIO4 ───────────────────────────────────────────────── SD
   GPIO5 ───────────────────────────────────────────────── SCK
   GPIO6 ───────────────────────────────────────────────── WS
   GPIO15 ──[330R]──►|── GND   (LED 1)
   GPIO16 ──[330R]──►|── GND   (LED 2)
   GPIO17 ──[330R]──►|── GND   (LED 3)
```

The three small LEDs on the board (power / TX / RX) are not software-controllable,
so LED 1-3 are external. Any pin can be changed in `idf.py menuconfig` →
*Voice Activator (SIH26172)* → *Board pins*; set a pin to `-1` if that LED is not fitted.
Avoid GPIO 0/3/45/46 (strapping), 19/20 (USB), 43/44 (console), 26-37 (flash/PSRAM).

**RGB LED:** Espressif boards use GPIO48 (v1.0) or GPIO38 (v1.1). If the LED never lights in
LED_TEST mode, look for a solder jumper labelled **RGB** next to it and bridge it.

## 2. Project layout

```
ESP32_S3_PROJECT/
├── CMakeLists.txt            project file
├── sdkconfig.defaults        16 MB flash, octal PSRAM, 240 MHz, run-time stats, custom partitions
├── partitions.csv            4 MB app partition (models are inside the app image)
├── models/
│   ├── hello_esp.tflite              YOUR wake-word model (used unchanged)
│   ├── embedding_model_int8.tflite   openWakeWord embedding, int8 (tools/convert_embedding.py)
│   ├── command_model.tflite          stage-2 commands (tools/train_commands.py)
│   └── *.tflite / *.onnx             originals, used by the PC tools only
├── main/
│   ├── main.c                 tasks, wake → command → LED state machine, MIC/LED test modes
│   ├── microphone.c/.h        INMP441 I2S driver, DC removal, gain, level statistics
│   ├── audio_preprocessing.c/.h  FFT log-mel front-end (== melspectrogram.tflite) + energy VAD
│   ├── mel_filterbank.h       generated from melspectrogram.tflite (tools/gen_mel_table.py)
│   ├── speech_embedding.c/.h  mel ring buffer + int8 embedding network (shared by both stages)
│   ├── wake_word.c/.h         stage 1: hello_esp.tflite
│   ├── command_recognition.c/.h  stage 2: command model + LED actions
│   ├── led_control.c/.h       WS2812 (RMT) + GPIO LEDs
│   ├── system_monitor.c/.h    CPU %, RAM/PSRAM, inference timing
│   ├── tflm_runner.cc/.h      C wrapper around TensorFlow Lite Micro
│   ├── board_config.h         pin map (values from menuconfig)
│   ├── Kconfig.projbuild      all tunables (menuconfig)
│   └── idf_component.yml      led_strip, esp-tflite-micro, esp-dsp
└── tools/                     PC-side Python (conversion, verification, training, scoring)
```

## 3. Build, flash, monitor

Open *ESP-IDF 6.1 PowerShell* (or VS Code ESP-IDF terminal) in the project folder:

```powershell
idf.py set-target esp32s3        # only the first time
idf.py menuconfig                # optional: Voice Activator (SIH26172) → mode / pins / thresholds
idf.py build
idf.py -p COM16 flash monitor    # your port; Ctrl+] exits the monitor
```

If you change `sdkconfig.defaults`, delete `sdkconfig` and rebuild so the new defaults apply.

## 4. Test procedure (do the phases in order)

Mode is selected in menuconfig → *Voice Activator* → *Firmware mode*. Rebuild + flash after changing it.

### Phase 1/6 – LED_TEST
Expected log: `>>> GPIO48 -> RED ...` then `>>> GPIO38 -> RED ...`, then LED 1, 2, 3 and ALL.
Note which GPIO lights the RGB LED; if it is 38, set *Board pins → RGB LED GPIO* = 38.

### Phase 3 – MIC_TEST
Every 500 ms: `rms -62.3 dBFS peak -50.1 dBFS floor ... DC ... zero 0 clip 0 |#####`.

| Check | Good | If not |
|---|---|---|
| silence (quiet room) | rms below about -60 dBFS | |
| speech at 30-50 cm | rms -35 … -20 dBFS, `SPEECH` shown | raise/lower *Audio → gain* |
| `zero` column | 0 | 8000 = no data: check SD/GPIO4, 3V3, GND |
| `clip` column | 0 while talking normally | lower the gain |
| responds to voice | yes | if only noise: try *Read the RIGHT I2S slot* |

### Phase 4/5/7 – NORMAL
```
I BOOT: ESP32-S3 initialized (...)
I MIC: INMP441 initialized: I2S0 Philips, 16000 Hz, ...
I MODEL: Loading custom Hello ESP model...
I MODEL: Model loaded successfully: input [1,96,16] (feature-major), output [1,1]
I STATE: Waiting for wake word...
I WAKE: Hello ESP detected! (score 0.87)
I LATENCY: wake: 41.0 ms from end of audio chunk to detection ...
I STATE: Listening for voice command...
I COMMAND: Turn on red (confidence 0.93)
I LED: RGB LED changed to RED
I LATENCY: command: ... | LED ... | total speech-end->LED ...
I STATE: Waiting for wake word...
```
(Format of real output; the numbers above are placeholders, not measurements.)

After every utterance that does not trigger, the log prints
`speech segment ended, max Hello ESP score 0.xx` - use this to choose the wake threshold.

## 5. Performance measurement (Phase 8)

All numbers must come from the device log; nothing in this README is a measured result.

| Metric | How it is measured |
|---|---|
| Embedding / classifier inference time | `esp_timer` around each `Invoke()`, printed by STATS every 10 s (avg/max) |
| Wake-word latency | `LATENCY: wake` = detection time − time the last audio sample of that chunk arrived. Add up to 80 ms of chunk buffering for the true "end of word → detection" figure. |
| Command latency | `LATENCY: command` = decision time − end of the last voiced 80 ms chunk; includes the deliberate 240 ms end-of-speech wait |
| LED response | `esp_timer` around the RMT/GPIO write (`LED x ms`) |
| End-to-end | `total speech-end->LED`. External cross-check: film the LED and the speaker with a phone at 240 fps, count frames from end of word to LED change. |
| CPU | FreeRTOS run-time stats: CPU % = 100 − idle-task share per core, every 10 s. Lines labelled `IDLE LISTENING (no speech)` are the idle figure; `SPEECH PRESENT` lines show the cost while talking. |
| RAM | Heap baseline taken at the start of `app_main`; `RAM:` lines show internal SRAM and PSRAM used by the pipeline now and at peak. Static buffers: `idf.py size-components` (main component .bss/.data). |
| Flash | `idf.py size` and the model file sizes in `models/` |

**SIH targets:** RAM < 256 KB (pipeline's internal SRAM: TFLM arenas + rings + buffers, as printed);
idle CPU < 10 % (`IDLE LISTENING` lines, VAD gating ON). Also record the same lines with
*Efficiency → VAD gating* OFF to show the cost without gating.

## 6. Accuracy measurement

**False rejection rate (FRR):** say "Hello ESP" 50 times per condition (1 m quiet, 3 m quiet,
1 m with fan/TV noise, 2-3 different speakers). FRR = missed / 50.

**False acceptance rate (FAR):** leave the device running for ≥ 1 hour with TV/podcast/conversation
(no wake word). FAR = number of `Hello ESP detected!` per hour.

**Command accuracy:** after a correct wake, say each of the 13 commands 10 times. Accuracy =
correct actions / 130; also count "Not recognized" and wrong actions separately.

Tune with menuconfig: *wake threshold* (higher → fewer false accepts, more misses),
*command threshold*, *VAD margin*.

**If wake-word accuracy is poor:** retrain `hello_esp` in the openWakeWord notebook with more
positive clips (≥ 20 000), more negative data / hours of background audio, and include your own
recordings; use `tools/score_wav.py` on PC recordings to compare models before flashing.

## 7. PC tools

Use any Python 3.10-3.12 environment:
`pip install numpy scipy soundfile tflite onnx onnxruntime "tensorflow-cpu>=2.16" sounddevice`

| Script | Purpose |
|---|---|
| `tools/gen_mel_table.py models/melspectrogram.tflite main/mel_filterbank.h` | extract mel matrix, prove the model is a Hann-windowed DFT |
| `tools/verify_frontend.py <wav dir>` | FFT front-end vs melspectrogram.tflite; hello_esp .tflite vs .onnx layout |
| `tools/convert_embedding.py <wav dir>` | build `embedding_model_int8.tflite` and report int8 vs float error |
| `tools/score_wav.py file.wav` | run the exact device pipeline on a recording (wake + command scores) |
| `tools/record_clips.py data` | record your own voice for each phrase |
| `tools/generate_command_clips.py` | Colab: Piper TTS clips for every command (900+ voices) |
| `tools/train_commands.py data` | train `models/command_model.tflite` |

### Training the command model (recommended before the demo)
1. In Colab: run `generate_command_clips.py` (instructions at the top of the file) → `data/`.
2. On the PC: `python tools/record_clips.py data --takes 15` (you + 1-2 friends).
3. Optional: add background noise WAVs to `data/noise/`.
4. `python tools/train_commands.py data --per-class 600` → `models/command_model.tflite`.
5. `idf.py build flash monitor`.

## 8. Open-source components and licences

| Component | Licence | Use |
|---|---|---|
| ESP-IDF 6.1.1 | Apache-2.0 | RTOS, I2S, RMT, GPIO drivers |
| esp-tflite-micro (TensorFlow Lite Micro) | Apache-2.0 | neural-network inference |
| esp-nn | Apache-2.0 | ESP32-S3 SIMD int8 kernels used by TFLM |
| esp-dsp | Apache-2.0 | FFT |
| led_strip | Apache-2.0 | WS2812 driver |
| openWakeWord code, melspectrogram + embedding models | Apache-2.0 (code). The feature models are reported as Apache-2.0 (derived from Google's speech_embedding); confirm on the openWakeWord repository before submission. | front-end + embedding |
| hello_esp model | yours | stage 1 |
| command model | yours (trained here) | stage 2 |
| Piper / piper-sample-generator | MIT | synthetic training clips |

Not used: ESP-SR WakeNet/MultiNet (binary-only, Espressif licence) and openWakeWord's pre-trained
wake words (CC BY-NC-SA).

## Recording your own voice (command accuracy)

The command model trained only on synthetic TTS voices recognised just 2 of
about 15 real spoken commands on the device (measured 2026-12-06), so it must be
trained with the real user's voice recorded through the INMP441:

1. Flash the RECORD firmware (separate build dir; the NORMAL build is untouched):
   `idf.py -B build_rec -D SDKCONFIG=sdkconfig.record -p COM16 flash`
2. Record (close any serial monitor first):
   `python tools/record_commands.py --port COM16` (all 13 commands, 12 each), or
   `python tools/record_commands.py --port COM16 --rgb-only --reps 20` (RGB first).
   Clips go to `data_real/<label>/`; the script checks level, clipping and cut-off
   speech and resumes where it stopped.
3. Train with real + synthetic data:
   `python tools/train_commands.py <synthetic dir> --real data_real`
   The `REAL-VOICE held-out accuracy` line is measured only on unseen real clips.
4. Rebuild and flash NORMAL: `idf.py -p COM16 flash monitor`.
