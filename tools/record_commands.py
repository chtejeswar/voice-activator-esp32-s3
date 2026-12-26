"""
Record training clips of YOUR voice through the ESP32-S3 + INMP441 (the same
microphone and processing the voice activator uses).

1. Flash the RECORD firmware (separate build, NORMAL build is untouched):
       idf.py -B build_rec -D SDKCONFIG=sdkconfig.record -p COM16 flash
   (no "monitor": this script needs the port)
2. Run:
       python tools/record_commands.py --port COM16
   (either USB connector works: native USB port, or the "COM" USB-UART
   port, e.g. --port COM17)
   Press Enter, then speak when it says "SPEAK NOW" (the RGB LED is green
   while recording). Speak at 30-50 cm, normal voice, like real use.
   'r' + Enter = redo the last clip, 'q' + Enter = stop (progress is kept;
   running the script again continues where you stopped).
3. Train:  python tools/train_commands.py <synthetic data dir> --real data_real

Clips are written as 16 kHz mono 16-bit WAV into data_real/<label>/.
"""
import argparse
import os
import random
import struct
import sys
import time
import wave

import numpy as np
import serial

SPOKEN = {
    'hello': 'Hello E S P',
    'turn_on_red': 'Turn on red',
    'turn_on_green': 'Turn on green',
    'turn_on_blue': 'Turn on blue',
    'turn_on_rgb': 'Turn on R G B',
    'turn_off_rgb': 'Turn off R G B',
    'turn_on_led_1': 'Turn on LED 1',
    'turn_off_led_1': 'Turn off LED 1',
    'turn_on_led_2': 'Turn on LED 2',
    'turn_off_led_2': 'Turn off LED 2',
    'turn_on_led_3': 'Turn on LED 3',
    'turn_off_led_3': 'Turn off LED 3',
    'turn_on_all_leds': 'Turn on all LEDs',
    'turn_off_all_leds': 'Turn off all LEDs',
}
# 'unknown': things that are NOT commands (incl. near misses)
UNKNOWN_PHRASES = [
    'Good morning', 'What time is it', 'Turn on', 'Turn off', 'Open the door',
    'Turn on the fan', 'Red', 'Blue', 'Green', 'Turn it on', 'Switch off',
    'Hello', 'Thank you', 'L E D', 'Play some music', 'Turn on yellow',
    'Turn off the light', 'How are you', 'Stop', 'Okay',
]
COMMANDS = [k for k in SPOKEN if k != 'hello']
RGB_LABELS = ['turn_on_red', 'turn_on_green', 'turn_on_blue', 'turn_on_rgb', 'turn_off_rgb']


class Device:
    def __init__(self, port, baud=921600):
        s = serial.Serial()
        s.port = port
        s.baudrate = baud      # COM (USB-UART) port needs 921600; native USB ignores it
        s.timeout = 0.2
        s.dtr = False          # do not reset the ESP32 when opening the port
        s.rts = False
        s.open()
        self.s = s
        self.buf = b''

    def _fill(self, until, timeout):
        t0 = time.time()
        while until not in self.buf:
            if time.time() - t0 > timeout:
                return False
            self.buf += self.s.read(4096)
        return True

    def wait_ready(self, timeout=10):
        self.buf = b''
        ok = self._fill(b'VAREADY', timeout)
        self.buf = b''
        return ok

    def record(self, seconds):
        self.s.reset_input_buffer()
        self.buf = b''
        self.s.write(b'R' + bytes([int(round(seconds * 10))]))
        if not self._fill(b'VACLIP', seconds + 5):
            raise RuntimeError('no clip header from the ESP32 (is the RECORD firmware flashed?)')
        self.buf = self.buf[self.buf.index(b'VACLIP') + 6:]
        while len(self.buf) < 4:
            self.buf += self.s.read(4096)
        n = struct.unpack('<I', self.buf[:4])[0]
        need = 4 + 2 * n + 4
        t0 = time.time()
        while len(self.buf) < need:
            if time.time() - t0 > 10:
                raise RuntimeError('clip transfer timed out')
            self.buf += self.s.read(65536)
        data = self.buf[4:4 + 2 * n]
        chk = struct.unpack('<I', self.buf[4 + 2 * n:need])[0]
        self.buf = self.buf[need:]
        x = np.frombuffer(data, dtype='<i2')
        if int(x.astype(np.uint16).astype(np.uint64).sum() & 0xffffffff) != chk:
            raise RuntimeError('checksum mismatch')
        return x


def levels(x):
    """dBFS of 50 ms frames."""
    f = 800
    n = len(x) // f
    e = np.array([np.sqrt(np.mean((x[i * f:(i + 1) * f].astype(np.float64)) ** 2)) for i in range(n)])
    return 20 * np.log10(e / 32768 + 1e-9)


def check(x, label):
    db = levels(x)
    peak = db.max()
    clip = np.mean(np.abs(x.astype(np.int32)) >= 32767) * 100
    if label == 'noise':
        return True, f'room level {np.median(db):.1f} dBFS'
    # background level of THIS clip (quietest 20% of 50 ms frames): the room
    # can be loud (-38..-47 dBFS measured), so speech is judged relative to it
    floor = np.percentile(db, 20)
    msg = f'speech peak {peak:.1f} dBFS, background {floor:.1f} dBFS'
    if peak < floor + 10 or peak < -45:
        return False, msg + ' -> TOO QUIET (or nothing said): speak louder / closer'
    if clip > 0.5:
        return False, msg + f' -> CLIPPED ({clip:.1f}%), speak softer / further'
    speech = db > max(peak - 12, floor + 10)       # clearly-speech frames only
    if speech[0]:
        return False, msg + ' -> you started before recording began: wait for SPEAK NOW'
    if speech[-1]:
        return False, msg + ' -> still speaking when recording ended: start a bit sooner'
    return True, msg


def save(path, x):
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.astype('<i2').tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default='COM16', help='native USB port or the COM (USB-UART) port')
    ap.add_argument('--baud', type=int, default=921600)
    ap.add_argument('--out', default='data_real')
    ap.add_argument('--reps', type=int, default=12, help='clips per command')
    ap.add_argument('--hello', type=int, default=25, help='"Hello ESP" clips')
    ap.add_argument('--unknown', type=int, default=20, help='non-command clips')
    ap.add_argument('--noise', type=int, default=8, help='3 s room-noise clips (stay silent)')
    ap.add_argument('--rgb-only', action='store_true', help='only the 5 RGB commands (+hello/unknown/noise)')
    ap.add_argument('--seconds', type=float, default=2.5)
    a = ap.parse_args()

    labels = RGB_LABELS if a.rgb_only else COMMANDS
    plan = [('noise', None)] * a.noise + [('hello', None)] * a.hello
    plan += [(l, None) for l in labels for _ in range(a.reps)]
    plan += [('unknown', p) for p in (UNKNOWN_PHRASES * 10)[:a.unknown]]

    # resume: skip what is already recorded
    have = {}
    for lab in set(l for l, _ in plan):
        os.makedirs(os.path.join(a.out, lab), exist_ok=True)
        have[lab] = len([f for f in os.listdir(os.path.join(a.out, lab)) if f.endswith('.wav')])
    todo = []
    for lab, p in plan:
        if have[lab] > 0:
            have[lab] -= 1
        else:
            todo.append((lab, p))
    noise_first = [t for t in todo if t[0] == 'noise']
    rest = [t for t in todo if t[0] != 'noise']
    random.shuffle(rest)
    todo = noise_first + rest
    if not todo:
        print('everything is already recorded in', a.out)
        return
    print(f'{len(todo)} clips to record ({len(noise_first)} silent room clips first).')

    dev = Device(a.port, a.baud)
    print('waiting for the ESP32 (RECORD firmware)...')
    if not dev.wait_ready(4):
        # On this board a USB reset (e.g. from idf.py monitor) can leave the
        # chip in download mode: restart it into the firmware with a watchdog reset.
        print('no answer - restarting the ESP32 into the firmware...')
        dev.s.close()
        import subprocess
        subprocess.run([sys.executable, '-m', 'esptool', '--chip', 'esp32s3', '-p', a.port,
                        '--before', 'no-reset', '--after', 'watchdog-reset', 'chip-id'],
                       capture_output=True)
        for _ in range(50):                      # port re-appears after the reset
            time.sleep(0.2)
            try:
                dev = Device(a.port, a.baud)
                break
            except serial.SerialException:
                pass
    if not dev.wait_ready(10):
        sys.exit('no VAREADY from the device: flash the RECORD build and close any serial monitor')

    i = 0
    last = None
    while i < len(todo):
        lab, phrase = todo[i]
        if lab == 'noise':
            text, secs = '(stay SILENT - recording room noise)', 3.0
        elif lab == 'unknown':
            text, secs = phrase, a.seconds
        else:
            text, secs = SPOKEN[lab], a.seconds
        ans = input(f'\n[{i + 1}/{len(todo)}] Next: "{text}"  - Enter to record, r = redo last, q = quit: ')
        if ans.strip().lower() == 'q':
            break
        if ans.strip().lower() == 'r' and last:
            os.remove(last[0])
            print('  removed', last[0])
            i = last[1]
            last = None
            continue
        print('  get ready...', flush=True)
        time.sleep(0.6)
        print('  >>> SPEAK NOW <<<' if lab != 'noise' else '  >>> silence <<<', flush=True)
        try:
            x = dev.record(secs)
        except RuntimeError as e:
            print('  ERROR:', e)
            dev.wait_ready()
            continue
        ok, msg = check(x, lab)
        if not ok:
            print('  ' + msg)
            ans = input('  not saved - Enter = try again, k = keep it anyway: ')
            if ans.strip().lower() != 'k':
                continue
            msg += ' (kept by user)'
        path = os.path.join(a.out, lab, f'{lab}_{time.strftime("%Y%m%d_%H%M%S")}_{i:03d}.wav')
        save(path, x)
        print(f'  saved ({msg})')
        last = (path, i)
        i += 1
    print('\ndone. clips per label:')
    for lab in sorted(os.listdir(a.out)):
        d = os.path.join(a.out, lab)
        if os.path.isdir(d):
            print(f'  {lab:18s} {len(os.listdir(d))}')


if __name__ == '__main__':
    main()
