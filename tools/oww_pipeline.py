"""
Reference implementation of the on-device pipeline, used by the conversion,
verification and training tools. It mirrors the firmware exactly:

  audio (float, int16 scale, 16 kHz)
    -> per 1280-sample chunk: 8 log-mel frames from the last 1760 samples
       (FFT front-end == audio_preprocessing.c  OR  melspectrogram.tflite)
    -> per chunk: embedding of the last 76 mel frames (embedding model)
    -> per chunk: classifier over the last 16 embeddings
"""
import os
import numpy as np

CHUNK = 1280
CONTEXT = 480
HOP = 160
N_FFT = 512
WIN = 400
EMB_FRAMES = 76
EMB_WINDOW = 16


FAST = os.environ.get('OWW_FAST', '0') == '1'   # XNNPACK: much faster, tiny numeric differences


def _interp(path, input_shape=None, num_threads=4):
    import tensorflow as tf
    rt = (tf.lite.experimental.OpResolverType.AUTO if FAST
          else tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it = tf.lite.Interpreter(model_path=path, num_threads=num_threads, experimental_op_resolver_type=rt)
    if input_shape is not None:
        it.resize_tensor_input(it.get_input_details()[0]['index'], input_shape)
    it.allocate_tensors()
    return it


class FFTFrontend:
    """Bit-for-bit the algorithm in main/audio_preprocessing.c (float64 here)."""

    def __init__(self, mel_matrix):
        self.mel = mel_matrix.astype(np.float64)          # [257, 32]
        w = np.zeros(N_FFT)
        w[56:456] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)
        self.win = w

    def chunk(self, buf1760):
        frames = np.stack([buf1760[f * HOP: f * HOP + N_FFT] for f in range(8)])
        spec = np.abs(np.fft.rfft(frames * self.win, n=N_FFT, axis=1)) ** 2
        mel = spec @ self.mel
        db = 10 * np.log10(np.maximum(mel, 1e-10))
        db = np.maximum(db, db.max() - 80.0)
        return (db / 10.0 + 2.0).astype(np.float32)


class TFLiteMelFrontend:
    """openWakeWord's own melspectrogram.tflite, called the way openWakeWord streams it."""

    def __init__(self, path):
        self.it = _interp(path, [1, CHUNK + CONTEXT])
        self.i = self.it.get_input_details()[0]['index']
        self.o = self.it.get_output_details()[0]['index']

    def chunk(self, buf1760):
        self.it.set_tensor(self.i, buf1760[None, :].astype(np.float32))
        self.it.invoke()
        return (np.squeeze(self.it.get_tensor(self.o)) / 10.0 + 2.0).astype(np.float32)


def load_mel_matrix(mel_tflite):
    import tflite
    buf = open(mel_tflite, 'rb').read()
    m = tflite.Model.GetRootAsModel(buf, 0)
    sg = m.Subgraphs(0)
    for i in range(sg.TensorsLength()):
        t = sg.Tensors(i)
        if t.ShapeLength() and list(t.ShapeAsNumpy()) == [257, 32]:
            b = m.Buffers(t.Buffer())
            return np.frombuffer(b.DataAsNumpy().tobytes(), np.float32).reshape(257, 32)
    raise RuntimeError('mel matrix not found')


class Embedder:
    """Runs embedding_model(.tflite float or _int8) on [N,76,32] mel windows."""

    def __init__(self, path):
        self.it = _interp(path)
        d_in = self.it.get_input_details()[0]
        d_out = self.it.get_output_details()[0]
        self.i, self.o = d_in['index'], d_out['index']
        self.in_q = d_in['quantization'] if d_in['dtype'] == np.int8 else None
        self.out_q = d_out['quantization'] if d_out['dtype'] == np.int8 else None

    def __call__(self, mel76):
        x = mel76.reshape(1, EMB_FRAMES, 32, 1).astype(np.float32)
        if self.in_q is not None:
            s, z = self.in_q
            x = np.clip(np.rint(x / s) + z, -128, 127).astype(np.int8)
        self.it.set_tensor(self.i, x)
        self.it.invoke()
        y = self.it.get_tensor(self.o).reshape(-1)
        if self.out_q is not None:
            s, z = self.out_q
            y = (y.astype(np.float32) - z) * s
        return y.astype(np.float32)


class Classifier:
    """hello_esp.tflite or command_model.tflite: [16,96] -> probabilities."""

    def __init__(self, path):
        self.it = _interp(path)
        d = self.it.get_input_details()[0]
        self.i = d['index']
        self.shape = list(d['shape'])
        self.transposed = self.shape[1] == 96 and self.shape[2] == EMB_WINDOW
        self.o = self.it.get_output_details()[0]['index']

    def __call__(self, win16x96):
        x = win16x96.T if self.transposed else win16x96
        self.it.set_tensor(self.i, x[None].astype(np.float32))
        self.it.invoke()
        return self.it.get_tensor(self.o).reshape(-1)


def stream_features(audio, frontend, embedder):
    """Returns (mel [n_chunks*8, 32], emb [n_chunks, 96] with NaN where not computable)."""
    audio = np.asarray(audio, dtype=np.float64)
    n_chunks = len(audio) // CHUNK
    buf = np.zeros(CHUNK + CONTEXT)
    mels, embs = [], []
    for c in range(n_chunks):
        buf = np.concatenate([buf[CHUNK:], audio[c * CHUNK:(c + 1) * CHUNK]])
        mels.append(frontend.chunk(buf))
        allm = np.concatenate(mels)
        if len(allm) >= EMB_FRAMES:
            embs.append(embedder(allm[-EMB_FRAMES:]))
        else:
            embs.append(np.full(96, np.nan, np.float32))
    return np.concatenate(mels), np.stack(embs)


def read_wav(path, target_rms_dbfs=None):
    import soundfile as sf
    x, sr = sf.read(path, dtype='float64')
    if x.ndim > 1:
        x = x[:, 0]
    if sr != 16000:
        from scipy.signal import resample_poly
        x = resample_poly(x, 16000, sr)
    x = x * 32768.0
    if target_rms_dbfs is not None:
        rms = np.sqrt(np.mean(x ** 2)) + 1e-9
        x = x * (32768.0 * 10 ** (target_rms_dbfs / 20) / rms)
    return x


def models_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
