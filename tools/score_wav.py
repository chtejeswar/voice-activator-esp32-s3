"""
Score WAV files with exactly the pipeline the ESP32 runs (FFT front-end,
int8 embedding model, hello_esp.tflite, command_model.tflite), and with the
original float embedding model for comparison.

usage: python tools/score_wav.py file1.wav [file2.wav ...] [--level -26]
  --level  normalise the clip to this RMS dBFS first (omit to keep as recorded)
"""
import argparse
import os
import numpy as np
from oww_pipeline import (FFTFrontend, Embedder, Classifier, load_mel_matrix, read_wav,
                          stream_features, models_dir)

LABELS = ['unknown', 'turn on red', 'turn on green', 'turn on blue', 'turn on RGB', 'turn off RGB',
          'turn on LED 1', 'turn off LED 1', 'turn on LED 2', 'turn off LED 2', 'turn on LED 3',
          'turn off LED 3', 'turn on all LEDs', 'turn off all LEDs']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wavs', nargs='+')
    ap.add_argument('--level', type=float, default=None)
    a = ap.parse_args()
    M = models_dir()
    fe = FFTFrontend(load_mel_matrix(os.path.join(M, 'melspectrogram.tflite')))
    emb_q = Embedder(os.path.join(M, 'embedding_model_int8.tflite'))
    emb_f = Embedder(os.path.join(M, 'embedding_model.tflite'))
    wake = Classifier(os.path.join(M, 'hello_esp.tflite'))
    cmd_path = os.path.join(M, 'command_model.tflite')
    cmd = Classifier(cmd_path) if os.path.exists(cmd_path) else None

    for f in a.wavs:
        x = read_wav(f, a.level)
        rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) / 32768 + 1e-9)
        x = np.concatenate([np.random.default_rng(0).normal(0, 3, 16000), x, np.zeros(12800)])
        print(f'\n{f}  (RMS {rms:.1f} dBFS)')
        for name, emb in (('int8 (device)', emb_q), ('float (original)', emb_f)):
            _, E = stream_features(x, fe, emb)
            ok = ~np.isnan(E).any(axis=1)
            first = int(np.argmax(ok))
            E = np.where(ok[:, None], E, E[first])     # pad start like the firmware's background
            scores = np.array([wake(E[i - 16 + 1:i + 1])[0] for i in range(15, len(E))])
            t = (np.argmax(scores) + 15 + 1) * 0.08
            print(f'  Hello ESP [{name:16s}] max score {scores.max():.3f} at {t:.2f} s')
            if cmd is not None and name.startswith('int8'):
                P = np.array([cmd(E[i - 16 + 1:i + 1]) for i in range(15, len(E))])
                best = P[:, 1:].max(0)
                k = int(np.argmax(best))
                print(f'  command best: "{LABELS[k + 1]}" {best[k]:.3f}  (unknown max {P[:, 0].max():.3f})')


if __name__ == '__main__':
    main()
