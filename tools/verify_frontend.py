"""
Check 1: the FFT front-end (what the ESP32 runs) == melspectrogram.tflite.
Check 2: hello_esp.tflite == hello_esp.onnx with the [96,16] transposed layout
         the firmware uses (proves the feature ordering).

usage: python tools/verify_frontend.py <folder with .wav files>
"""
import glob
import os
import sys
import numpy as np
from oww_pipeline import (FFTFrontend, TFLiteMelFrontend, load_mel_matrix, read_wav,
                          Classifier, models_dir, CHUNK, CONTEXT)

M = models_dir()
fft = FFTFrontend(load_mel_matrix(os.path.join(M, 'melspectrogram.tflite')))
ref = TFLiteMelFrontend(os.path.join(M, 'melspectrogram.tflite'))

rng = np.random.default_rng(0)
files = sorted(glob.glob(os.path.join(sys.argv[1], '*.wav')))[:40]
worst = 0.0
n = 0
for f in files:
    for level in (-45, -30, -15):
        x = read_wav(f, level) + rng.normal(0, 3, size=1)  # small offset
        x = np.concatenate([rng.normal(0, 5, 8000), x, rng.normal(0, 5, 8000)])
        buf = np.zeros(CHUNK + CONTEXT)
        for c in range(len(x) // CHUNK):
            buf = np.concatenate([buf[CHUNK:], x[c * CHUNK:(c + 1) * CHUNK]])
            a, b = fft.chunk(buf), ref.chunk(buf)
            worst = max(worst, float(np.abs(a - b).max()))
            n += 1
print(f'[1] FFT front-end vs melspectrogram.tflite: {n} chunks, max |diff| = {worst:.2e} '
      f'(features are in units of 10 dB)')

import onnxruntime as ort
sess = ort.InferenceSession(os.path.join(M, 'hello_esp.onnx'))
cls = Classifier(os.path.join(M, 'hello_esp.tflite'))
d = 0.0
for _ in range(200):
    e = rng.normal(0, 2, (16, 96)).astype(np.float32)
    p_onnx = sess.run(None, {sess.get_inputs()[0].name: e[None]})[0].reshape(-1)[0]
    p_tfl = cls(e)[0]
    d = max(d, abs(float(p_onnx) - float(p_tfl)))
print(f'[2] hello_esp.tflite (input {cls.shape}, transposed={cls.transposed}) vs hello_esp.onnx: '
      f'max |score diff| = {d:.2e} over 200 random windows')
