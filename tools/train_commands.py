"""
Train the stage-2 command classifier (open-source, runs on the ESP32-S3 with
TensorFlow Lite Micro) on top of openWakeWord's speech embeddings.

Input data (16 kHz mono WAV, any length; leading/trailing silence is trimmed):

    DATA/hello/*.wav               "Hello ESP" clips (placed before commands, like real use)
    DATA/turn_on_red/*.wav         one folder per command label (names below)
    ...
    DATA/unknown/*.wav             other speech, partial commands, confusable words
    DATA/noise/*.wav               optional background noise (fan, music, street...)

Training windows reproduce the firmware exactly (main.c, stage 2):
    background -> "Hello ESP" -> pause -> command -> 240 ms silence
    embeddings before the wake detection are replaced by the background
    embedding; decision windows are the last 3 chunks at end-of-speech.
Features are computed with models/embedding_model_int8.tflite, i.e. the
same int8 network the ESP32 runs.

usage:
    python tools/train_commands.py DATA --out models/command_model.tflite [--per-class 400]
           [--real data_real --real-weight 0.7]

--real: clips of the real user recorded through the ESP32 microphone
(tools/record_commands.py, same folder layout). They are drawn with
probability --real-weight whenever a label has real clips, their noise clips
are used as backgrounds, and 20% of them are held out: the 'REAL-VOICE'
accuracy printed at the end is measured only on those unseen real clips.
"""
import argparse
import glob
import os
import random
import numpy as np

os.environ.setdefault('OWW_FAST', '1')   # XNNPACK for feature extraction (training only)
from oww_pipeline import (FFTFrontend, Embedder, load_mel_matrix, read_wav, models_dir,
                          CHUNK, CONTEXT, EMB_FRAMES, EMB_WINDOW)

# ORDER MUST MATCH command_id_t in main/command_recognition.h
LABELS = ['unknown',
          'turn_on_red', 'turn_on_green', 'turn_on_blue', 'turn_on_rgb', 'turn_off_rgb',
          'turn_on_led_1', 'turn_off_led_1', 'turn_on_led_2', 'turn_off_led_2',
          'turn_on_led_3', 'turn_off_led_3', 'turn_on_all_leds', 'turn_off_all_leds']
END_SIL_CHUNKS = 3      # CONFIG_VA_CMD_END_SILENCE_MS = 240


def trim(x, thr_db=-45):
    """Cut leading/trailing silence (relative to the clip's peak level)."""
    frame = 160
    n = len(x) // frame
    if n == 0:
        return x
    e = np.array([np.sqrt(np.mean(x[i * frame:(i + 1) * frame] ** 2)) + 1e-9 for i in range(n)])
    db = 20 * np.log10(e / e.max())
    # real recordings carry room noise: cut relative to the clip's own background too
    thr = max(thr_db, np.percentile(db, 20) + 8)
    idx = np.nonzero(db > thr)[0]
    if len(idx) == 0:
        return x
    return x[max(0, idx[0] * frame - 800): min(len(x), (idx[-1] + 1) * frame + 800)]


class Builder:
    def __init__(self, emb_path, mel_path, noise_files, rng):
        self.fe = FFTFrontend(load_mel_matrix(mel_path))
        self.emb = Embedder(emb_path)
        self.noise = [read_wav(f) for f in noise_files]
        self.rng = rng

    def background(self, n, level_db):
        r = self.rng
        x = r.normal(0, 1, n)
        if self.noise and r.random() < 0.7:
            src = self.noise[r.integers(len(self.noise))]
            if len(src) > n:
                s = r.integers(len(src) - n)
                x = src[s:s + n].copy()
            else:
                x = np.resize(src, n).copy()
        x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9)
        return x * 32768 * 10 ** (level_db / 20)

    def mel(self, audio):
        n_chunks = len(audio) // CHUNK
        buf = np.zeros(CHUNK + CONTEXT)
        out = []
        for c in range(n_chunks):
            buf = np.concatenate([buf[CHUNK:], audio[c * CHUNK:(c + 1) * CHUNK]])
            out.append(self.fe.chunk(buf))
        return np.concatenate(out)

    def emb_at(self, mel, c):
        end = (c + 1) * 8
        return self.emb(mel[end - EMB_FRAMES:end])

    def example(self, hello, cmd, truncate=False):
        """Return list of [16,96] windows (the 3 decision windows)."""
        r = self.rng
        speech_db = r.uniform(-40, -14)
        noise_db = speech_db - r.uniform(12, 45)

        def norm(x):
            return x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 32768 * 10 ** ((speech_db + r.uniform(-3, 3)) / 20)

        cmd = trim(cmd)
        if truncate:
            cmd = cmd[: int(len(cmd) * r.uniform(0.3, 0.6))]
        parts, marks = [], {}
        pre = int(16000 * r.uniform(0.9, 1.5))           # >= 76 frames of background
        parts.append(np.zeros(pre))
        pos = pre
        if hello is not None:
            h = norm(trim(hello))
            parts.append(h)
            pos += len(h)
            marks['hello_end'] = pos
            gap = int(16000 * r.uniform(0.15, 0.7))
            parts.append(np.zeros(gap))
            pos += gap
        else:
            marks['hello_end'] = pos - int(16000 * r.uniform(0.0, 0.3))
        c = norm(cmd)
        parts.append(c)
        pos += len(c)
        marks['cmd_end'] = pos
        parts.append(np.zeros(16000))
        audio = np.concatenate(parts)
        audio = audio + self.background(len(audio), noise_db)
        audio = audio * r.uniform(0.9, 1.1)

        mel = self.mel(audio)
        # background embedding from the leading noise-only region
        bg_chunk = (pre // CHUNK) - 1
        bg = self.emb_at(mel, bg_chunk)

        detect_delay = int(r.integers(1, 5))           # wake fires 1-4 chunks after "ESP"
        first_valid = marks['hello_end'] // CHUNK + detect_delay
        speech_end_chunk = marks['cmd_end'] // CHUNK
        n_dec = speech_end_chunk + END_SIL_CHUNKS
        n_chunks = len(mel) // 8
        cache = {}
        wins = []
        for n in range(n_dec - 2, n_dec + 1):
            if n >= n_chunks:
                continue
            w = []
            for cc in range(n - EMB_WINDOW + 1, n + 1):
                if cc < first_valid or cc < 9:
                    w.append(bg)
                else:
                    if cc not in cache:
                        cache[cc] = self.emb_at(mel, cc)
                    w.append(cache[cc])
            wins.append(np.stack(w))
        return wins


def build_model():
    import tensorflow as tf
    inp = tf.keras.Input((EMB_WINDOW, 96), name='embeddings')
    x = tf.keras.layers.Flatten()(inp)
    for units in (128, 64):
        x = tf.keras.layers.Dense(units)(x)
        x = tf.keras.layers.LayerNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(len(LABELS), activation='softmax')(x)
    return tf.keras.Model(inp, out)


def export_tflite(model, path):
    import tensorflow as tf
    # fixed [1,16,96] input for TensorFlow Lite Micro
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    fn = tf.function(lambda x: model(x, training=False),
                     input_signature=[tf.TensorSpec([1, EMB_WINDOW, 96], tf.float32)])
    # freeze weights into constants: TFLM cannot run resource variables
    frozen = convert_variables_to_constants_v2(fn.get_concrete_function())
    conv = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    data = conv.convert()
    open(path, 'wb').write(data)
    # refuse to produce a model the firmware cannot run
    import tflite
    m = tflite.Model.GetRootAsModel(data, 0)
    bad = {'VAR_HANDLE', 'READ_VARIABLE', 'ASSIGN_VARIABLE', 'CALL_ONCE'}
    names = {v: k for k, v in tflite.BuiltinOperator.__dict__.items() if not k.startswith('_')}
    ops = {names[max(m.OperatorCodes(i).BuiltinCode(), m.OperatorCodes(i).DeprecatedBuiltinCode())]
           for i in range(m.OperatorCodesLength())}
    print('command model ops:', sorted(ops))
    assert not (ops & bad), 'model still contains variables'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--out', default=os.path.join(models_dir(), 'command_model.tflite'))
    ap.add_argument('--per-class', type=int, default=400, help='training examples per command')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--real', default=None, help='real recordings (tools/record_commands.py)')
    ap.add_argument('--real-weight', type=float, default=0.7)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)
    M = models_dir()
    files = {lab: sorted(glob.glob(os.path.join(a.data, lab, '*.wav'))) for lab in LABELS}
    hello = sorted(glob.glob(os.path.join(a.data, 'hello', '*.wav')))
    noise = sorted(glob.glob(os.path.join(a.data, 'noise', '*.wav')))
    real = {lab: [] for lab in LABELS + ['hello']}
    if a.real:
        for lab in real:
            real[lab] = sorted(glob.glob(os.path.join(a.real, lab, '*.wav')))
        real_noise = sorted(glob.glob(os.path.join(a.real, 'noise', '*.wav')))
        noise = noise + real_noise * 3          # real room noise is the most relevant background
        print('real clips: ' + ', '.join(f'{k}={len(v)}' for k, v in real.items() if v) +
              f', noise={len(real_noise)}')
    for lab in LABELS:
        print(f'{lab:18s} {len(files[lab]):5d} clips')
        if not files[lab]:
            raise SystemExit(f'no clips for {lab}')
    print(f'hello {len(hello)} clips, noise {len(noise)} files')

    # split clips (not windows) into train/validation
    split = {}
    for lab in LABELS + ['hello']:
        fl = files[lab] if lab != 'hello' else hello
        fl = list(fl)
        random.shuffle(fl)
        k = max(1, int(0.15 * len(fl)))
        split[lab] = (fl[k:], fl[:k]) if len(fl) > 1 else (fl, fl)
    rsplit = {}
    for lab, fl in real.items():
        fl = list(fl)
        random.shuffle(fl)
        k = int(round(0.2 * len(fl))) if len(fl) >= 3 else 0
        rsplit[lab] = (fl[k:], fl[:k])

    def pick(lab, part):
        rp = rsplit[lab][part]
        if rp and rng.random() < a.real_weight:
            return random.choice(rp)
        return random.choice(split[lab][part]) if split[lab][part] else None

    b = Builder(os.path.join(M, 'embedding_model_int8.tflite'), os.path.join(M, 'melspectrogram.tflite'),
                noise, rng)
    cache = {}

    def load(f):
        if f not in cache:
            cache[f] = read_wav(f)
        return cache[f]

    def make(part, per_class):
        X, Y = [], []
        for li, lab in enumerate(LABELS):
            n = per_class if li else per_class * 3
            for i in range(n):
                hf = pick('hello', part) if rng.random() < 0.85 else None
                h = load(hf) if hf else None
                if li == 0 and rng.random() < 0.35:
                    # partial command (e.g. "turn on", "turn off L E D") -> unknown
                    src = pick(random.choice(LABELS[1:]), part)
                    wins = b.example(h, load(src), truncate=True)
                elif li == 0 and rng.random() < 0.15:
                    # silence / noise only after the wake word -> unknown
                    wins = b.example(h, np.zeros(16000) + 1e-3, truncate=False)
                else:
                    wins = b.example(h, load(pick(lab, part)))
                X.extend(wins)
                Y.extend([li] * len(wins))
            print(f'  [{part and "val" or "train"}] {lab}: {n} examples', flush=True)
        return np.stack(X).astype(np.float32), np.array(Y)

    print('building training windows (this computes int8 embeddings, takes a while)...')
    Xtr, Ytr = make(0, a.per_class)
    Xva, Yva = make(1, max(20, a.per_class // 5))

    import tensorflow as tf
    tf.random.set_seed(a.seed)
    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=a.epochs, batch_size=64, verbose=2,
                  callbacks=[tf.keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5)])

    P = model.predict(Xva, verbose=0)
    pred = P.argmax(1)
    print(f'\nvalidation accuracy {np.mean(pred == Yva):.3f} on {len(Yva)} windows')
    cm = np.zeros((len(LABELS), len(LABELS)), int)
    for t, p in zip(Yva, pred):
        cm[t, p] += 1
    print('confusion (rows = true, cols = predicted):')
    for i, lab in enumerate(LABELS):
        print(f'{lab:18s} ' + ' '.join(f'{v:4d}' for v in cm[i]))
    # firmware rule: accept if best non-unknown prob >= 0.6
    acc_rule = []
    for p, t in zip(P, Yva):
        c = 1 + int(np.argmax(p[1:]))
        dec = c if p[c] >= 0.6 else 0
        acc_rule.append(dec == t)
    print(f'accuracy with firmware rule (best command >= 0.60 else unknown): {np.mean(acc_rule):.3f}')

    # accuracy on UNSEEN REAL recordings only (the number that matters on the device)
    if any(rsplit[l][1] for l in LABELS):
        Xr, Yr = [], []
        for li, lab in enumerate(LABELS):
            for f in rsplit[lab][1]:
                for _ in range(4):                                  # 4 random placements per clip
                    hf = random.choice(rsplit['hello'][0] or rsplit['hello'][1] or split['hello'][0])
                    wins = b.example(load(hf), load(f))
                    Xr.extend(wins)
                    Yr.extend([li] * len(wins))
        Pr = model.predict(np.stack(Xr).astype(np.float32), verbose=0)
        Yr = np.array(Yr)
        dec = np.array([(1 + int(np.argmax(p[1:]))) if p[1 + int(np.argmax(p[1:]))] >= 0.6 else 0 for p in Pr])
        print(f'\nREAL-VOICE held-out accuracy (firmware rule): {np.mean(dec == Yr):.3f} on {len(Yr)} windows')
        for li, lab in enumerate(LABELS):
            m = Yr == li
            if m.any():
                wrong = dec[m][dec[m] != li]
                top = LABELS[np.bincount(wrong).argmax()] if len(wrong) else '-'
                print(f'  {lab:18s} {np.mean(dec[m] == li):.2f}  ({m.sum()} windows, most common error: {top})')

    model.save_weights(os.path.splitext(a.out)[0] + '.weights.h5')
    export_tflite(model, a.out)
    print(f'wrote {a.out} ({os.path.getsize(a.out)} bytes)')


if __name__ == '__main__':
    main()
