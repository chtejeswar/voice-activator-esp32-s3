"""
Record your own voice for the command model (and Hello ESP prefix) with the
PC microphone. 10-20 takes per phrase from 2-3 people improves accuracy on
real voices a lot compared with TTS alone.

usage:  pip install sounddevice soundfile numpy
        python tools/record_clips.py data --takes 10
Press Enter, speak the phrase shown within 2.5 s. Type s+Enter to skip, q+Enter to quit.
"""
import argparse
import os
import time
import numpy as np

PROMPTS = [
    ('hello', 'Hello ESP'),
    ('turn_on_red', 'Turn on red'), ('turn_on_green', 'Turn on green'), ('turn_on_blue', 'Turn on blue'),
    ('turn_on_rgb', 'Turn on RGB'), ('turn_off_rgb', 'Turn off RGB'),
    ('turn_on_led_1', 'Turn on LED 1'), ('turn_off_led_1', 'Turn off LED 1'),
    ('turn_on_led_2', 'Turn on LED 2'), ('turn_off_led_2', 'Turn off LED 2'),
    ('turn_on_led_3', 'Turn on LED 3'), ('turn_off_led_3', 'Turn off LED 3'),
    ('turn_on_all_leds', 'Turn on all LEDs'), ('turn_off_all_leds', 'Turn off all LEDs'),
    ('unknown', 'Turn on'), ('unknown', 'Turn on yellow'), ('unknown', 'Turn off the fan'),
    ('unknown', 'anything else you like (a short sentence)'),
]


def main():
    import sounddevice as sd
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--takes', type=int, default=10)
    ap.add_argument('--speaker', default='me')
    a = ap.parse_args()
    for label, text in PROMPTS:
        d = os.path.join(a.out, label)
        os.makedirs(d, exist_ok=True)
        for t in range(a.takes):
            k = input(f'[{label}] take {t + 1}/{a.takes}: say "{text}"  (Enter / s / q) ').strip().lower()
            if k == 'q':
                return
            if k == 's':
                break
            x = sd.rec(int(2.5 * 16000), samplerate=16000, channels=1, dtype='float32')
            sd.wait()
            peak = float(np.abs(x).max())
            if peak < 0.01:
                print('   too quiet - check the microphone, take skipped')
                continue
            name = os.path.join(d, f'{a.speaker}_{label}_{int(time.time() * 1000)}.wav')
            sf.write(name, x[:, 0], 16000, subtype='PCM_16')
            print(f'   saved {name} (peak {20 * np.log10(peak):.1f} dBFS)')


if __name__ == '__main__':
    main()
