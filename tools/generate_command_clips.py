"""
Generate synthetic training clips for the command model with Piper TTS
(rhasspy/piper-sample-generator, MIT; voice en_US-libritts_r-medium, 900+ speakers)
- the same generator openWakeWord's training notebook uses for "Hello ESP".

Run in Google Colab (GPU runtime recommended):

    !git clone https://github.com/rhasspy/piper-sample-generator
    !wget -O piper-sample-generator/models/en_US-libritts_r-medium.pt \
        https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt
    !pip install piper-phonemize webrtcvad soundfile scipy
    !python generate_command_clips.py --out data --per-phrase 120

Then add your own recordings (strongly recommended - see README), zip `data`,
and run train_commands.py.
"""
import argparse
import os
import sys

PHRASES = {
    'hello': ['hello E S P', 'hello, E S P', 'hello ESP'],
    'turn_on_red': ['turn on red', 'turn on red.', 'turn on red light'],
    'turn_on_green': ['turn on green', 'turn on green.', 'turn on green light'],
    'turn_on_blue': ['turn on blue', 'turn on blue.', 'turn on blue light'],
    'turn_on_rgb': ['turn on R G B', 'turn on RGB', 'turn on R G B light'],
    'turn_off_rgb': ['turn off R G B', 'turn off RGB', 'turn off R G B light'],
    'turn_on_led_1': ['turn on L E D one', 'turn on LED one', 'turn on L E D 1'],
    'turn_off_led_1': ['turn off L E D one', 'turn off LED one', 'turn off L E D 1'],
    'turn_on_led_2': ['turn on L E D two', 'turn on LED two', 'turn on L E D 2'],
    'turn_off_led_2': ['turn off L E D two', 'turn off LED two', 'turn off L E D 2'],
    'turn_on_led_3': ['turn on L E D three', 'turn on LED three', 'turn on L E D 3'],
    'turn_off_led_3': ['turn off L E D three', 'turn off LED three', 'turn off L E D 3'],
    'turn_on_all_leds': ['turn on all L E Ds', 'turn on all LEDs', 'turn on all the L E Ds'],
    'turn_off_all_leds': ['turn off all L E Ds', 'turn off all LEDs', 'turn off all the L E Ds'],
    # negatives: confusable and unrelated speech
    'unknown': ['turn on', 'turn off', 'turn on the light', 'turn off the fan', 'turn on yellow',
                'turn on purple', 'turn off white', 'turn on L E D four', 'turn off L E D five',
                'turn on the TV', 'turn it on', 'red', 'green', 'blue', 'L E D', 'all of them',
                'what time is it', 'good morning', 'how are you', 'open the door', 'play some music',
                'I am going home', 'the weather is nice', 'thank you very much', 'set a timer',
                'one two three', 'can you hear me', 'stop', 'okay', 'turn around', 'learn more',
                'return the book', 'all the best', 'hello everyone', 'read the news', 'green tea'],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data')
    ap.add_argument('--per-phrase', type=int, default=120)
    ap.add_argument('--generator', default='piper-sample-generator')
    ap.add_argument('--batch', type=int, default=50)
    a = ap.parse_args()

    sys.path.append(a.generator)
    from generate_samples import generate_samples   # noqa: E402

    model = os.path.join(a.generator, 'models', 'en_US-libritts_r-medium.pt')
    for label, phrases in PHRASES.items():
        out = os.path.join(a.out, label)
        os.makedirs(out, exist_ok=True)
        per = a.per_phrase if label != 'unknown' else max(20, a.per_phrase // 3)
        for k, text in enumerate(phrases):
            names = [f'{label}_{k}_{i:04d}.wav' for i in range(per)]
            generate_samples(text=[text], max_samples=per, output_dir=out, file_names=names,
                             model=model, batch_size=a.batch, length_scales=[0.85, 1.0, 1.15],
                             noise_scales=[0.667, 0.98], noise_scale_ws=[0.8, 0.98],
                             auto_reduce_batch_size=True)
            print(f'{label}: "{text}" x{per}', flush=True)


if __name__ == '__main__':
    main()
