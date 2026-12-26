"""
Convert openWakeWord's float embedding_model.tflite into a full-int8 model for
TensorFlow Lite Micro + ESP-NN on the ESP32-S3.

1. Rebuild the network as a TensorFlow graph from the .tflite weights
   (PAD / CONV_2D / LEAKY_RELU / MAXIMUM / MAX_POOL_2D, read op by op).
2. Check the rebuild against the original float model.
3. Post-training int8 quantisation (per-channel weights), calibrated with
   log-mel windows of real speech + noise computed by the *device* front-end.
4. Report float-vs-int8 embedding error and Hello ESP score change.

usage: python tools/convert_embedding.py <folder of calibration .wav files>
writes models/embedding_model_int8.tflite
"""
import glob
import os
import sys
import numpy as np
import tflite
import tensorflow as tf
from oww_pipeline import (FFTFrontend, load_mel_matrix, read_wav, stream_features, Embedder,
                          Classifier, models_dir, EMB_FRAMES)

M = models_dir()
SRC = os.path.join(M, 'embedding_model.tflite')
DST = os.path.join(M, 'embedding_model_int8.tflite')
OPS = {v: k for k, v in tflite.BuiltinOperator.__dict__.items() if not k.startswith('_')}


def read_graph(path):
    buf = open(path, 'rb').read()
    m = tflite.Model.GetRootAsModel(buf, 0)
    sg = m.Subgraphs(0)

    def const(i):
        t = sg.Tensors(i)
        b = m.Buffers(t.Buffer())
        if b is None or b.DataLength() == 0:
            return None
        dt = np.float32 if t.Type() == tflite.TensorType.FLOAT32 else np.int32
        shape = list(t.ShapeAsNumpy()) if t.ShapeLength() else []
        return np.frombuffer(b.DataAsNumpy().tobytes(), dt).reshape(shape)

    layers = []
    for oi in range(sg.OperatorsLength()):
        op = sg.Operators(oi)
        oc = m.OperatorCodes(op.OpcodeIndex())
        name = OPS[max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())]
        bo = op.BuiltinOptions()
        if name == 'PAD':
            layers.append(('pad', const(op.Inputs(1))))
        elif name == 'CONV_2D':
            o = tflite.Conv2DOptions(); o.Init(bo.Bytes, bo.Pos)
            assert o.FusedActivationFunction() == 0 and o.StrideH() == 1 and o.StrideW() == 1
            w = const(op.Inputs(1)).transpose(1, 2, 3, 0)            # OHWI -> HWIO
            b = const(op.Inputs(2))
            layers.append(('conv', w, b, 'SAME' if o.Padding() == 0 else 'VALID'))
        elif name == 'LEAKY_RELU':
            o = tflite.LeakyReluOptions(); o.Init(bo.Bytes, bo.Pos)
            layers.append(('leaky', o.Alpha()))
        elif name == 'MAXIMUM':
            c = [const(op.Inputs(k)) for k in range(2)]
            layers.append(('max', float(next(x for x in c if x is not None))))
        elif name == 'MAX_POOL_2D':
            o = tflite.Pool2DOptions(); o.Init(bo.Bytes, bo.Pos)
            layers.append(('pool', (o.FilterHeight(), o.FilterWidth()), (o.StrideH(), o.StrideW()),
                           'SAME' if o.Padding() == 0 else 'VALID'))
        else:
            raise RuntimeError('unexpected op ' + name)
    return layers


LAYERS = read_graph(SRC)


@tf.function(input_signature=[tf.TensorSpec([1, EMB_FRAMES, 32, 1], tf.float32)])
def embed(x):
    for L in LAYERS:
        if L[0] == 'pad':
            x = tf.pad(x, tf.constant(L[1]))
        elif L[0] == 'conv':
            x = tf.nn.conv2d(x, tf.constant(L[1]), strides=1, padding=L[3]) + tf.constant(L[2])
        elif L[0] == 'leaky':
            x = tf.nn.leaky_relu(x, alpha=L[1])
        elif L[0] == 'max':
            x = tf.maximum(x, L[1])
        elif L[0] == 'pool':
            x = tf.nn.max_pool2d(x, L[1], L[2], L[3])
    return x


def calibration_windows(wavs, rng, n_max=3000):
    fe = FFTFrontend(load_mel_matrix(os.path.join(M, 'melspectrogram.tflite')))
    out = []

    class _Grab:      # collect mel windows only; no embedding needed here
        def __call__(self, mel76):
            out.append(mel76.copy())
            return np.zeros(96, np.float32)

    for f in wavs:
        level = rng.uniform(-50, -12)
        x = read_wav(f, level)
        noise_db = rng.uniform(-90, -45)
        pad = rng.normal(0, 32768 * 10 ** (noise_db / 20), 12000)
        x = np.concatenate([pad, x, pad[::-1]])
        x = x + rng.normal(0, 32768 * 10 ** (noise_db / 20), len(x))
        stream_features(x, fe, _Grab())
    # silence / pure noise windows too
    for db in (-100, -80, -60, -40):
        x = rng.normal(0, 32768 * 10 ** (db / 20), 16000 * 2)
        stream_features(x, fe, _Grab())
    rng.shuffle(out)
    return np.stack(out[:n_max]).astype(np.float32)


def main():
    rng = np.random.default_rng(1)
    wavs = sorted(glob.glob(os.path.join(sys.argv[1], '*.wav')))
    rng.shuffle(wavs)
    calib, test = wavs[: int(0.7 * len(wavs))], wavs[int(0.7 * len(wavs)):]

    # --- 2. rebuild check
    ref = Embedder(SRC)
    X = calibration_windows(calib, rng)
    errs = []
    for w in X[:200]:
        a = embed(w[None, :, :, None]).numpy().reshape(-1)
        b = ref(w)
        errs.append(np.abs(a - b).max() / (np.abs(b).max() + 1e-9))
    print(f'[rebuild] TF graph vs embedding_model.tflite: max relative error {max(errs):.2e}')
    assert max(errs) < 1e-3

    # --- 3. int8 conversion
    def rep():
        for w in X[:1500]:
            yield [w[None, :, :, None]]

    conv = tf.lite.TFLiteConverter.from_concrete_functions([embed.get_concrete_function()], embed)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    open(DST, 'wb').write(conv.convert())
    print(f'[int8] wrote {DST} ({os.path.getsize(DST)} bytes, float model {os.path.getsize(SRC)} bytes)')

    # --- 4. quality on held-out speech
    q = Embedder(DST)
    fe = FFTFrontend(load_mel_matrix(os.path.join(M, 'melspectrogram.tflite')))
    T = calibration_windows(test, np.random.default_rng(7), n_max=800)
    cos, rel = [], []
    for w in T:
        a, b = ref(w), q(w)
        cos.append(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        rel.append(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-9))
    print(f'[int8] held-out embeddings: cosine similarity mean {np.mean(cos):.4f} min {np.min(cos):.4f}; '
          f'relative L2 error mean {np.mean(rel):.3f}')

    cls = Classifier(os.path.join(M, 'hello_esp.tflite'))
    rows = []
    for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.wav'))):
        kind = os.path.basename(f).split('_')[0]
        x = read_wav(f, -26)
        x = np.concatenate([np.random.default_rng(3).normal(0, 5, 24000), x,
                            np.random.default_rng(4).normal(0, 5, 16000)])
        s = []
        for emb_model in (ref, q):
            _, E = stream_features(x, fe, emb_model)
            E = E[~np.isnan(E).any(axis=1)]
            scores = [cls(E[i - 16:i])[0] for i in range(16, len(E) + 1)]
            s.append(max(scores) if scores else 0.0)
        rows.append((kind, s[0], s[1]))
    rows = np.array([(r[1], r[2]) for r in rows]), [r[0] for r in rows]
    S, kinds = rows
    for k in ('wake', 'cmd', 'other'):
        idx = [i for i, kk in enumerate(kinds) if kk == k]
        print(f'[score] {k:5s}: n={len(idx):3d}  max Hello-ESP score float mean {S[idx, 0].mean():.3f} | '
              f'int8 mean {S[idx, 1].mean():.3f} | max |diff| {np.abs(S[idx, 0] - S[idx, 1]).max():.3f} | '
              f'>=0.5 float {np.sum(S[idx, 0] >= 0.5)}/{len(idx)} int8 {np.sum(S[idx, 1] >= 0.5)}/{len(idx)}')


if __name__ == '__main__':
    main()
