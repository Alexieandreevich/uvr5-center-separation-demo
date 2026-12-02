import argparse
import numpy as np
from scipy.io import wavfile

def load_wav(path):
    sr, data = wavfile.read(path)
    if data.dtype.kind == 'i':
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float32)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    return sr, data

def separate_center(sr, audio, strength=1.0):
    left, right = audio[:, 0], audio[:, 1]
    mid = (left + right) * 0.5
    vocal = mid * strength
    vocal_stereo = np.stack([vocal, vocal], axis=1)
    instrumental = audio - vocal_stereo
    return np.clip(vocal_stereo, -1.0, 1.0), np.clip(instrumental, -1.0, 1.0)

def save_wav(path, sr, audio):
    audio = np.clip(audio, -1.0, 1.0)
    wavfile.write(path, sr, (audio * 32767).astype(np.int16))

def main():
    parser = argparse.ArgumentParser(description='Simple UVR5-style vocal/instrumental separator.')
    parser.add_argument('input', help='Input stereo WAV file')
    parser.add_argument('--vocals', default='vocals.wav', help='Output vocal WAV')
    parser.add_argument('--instrumental', default='instrumental.wav', help='Output instrumental WAV')
    parser.add_argument('--strength', type=float, default=1.0, help='Vocal extraction strength 0..1')
    args = parser.parse_args()
    sr, audio = load_wav(args.input)
    vocals, instrumental = separate_center(sr, audio, args.strength)
    save_wav(args.vocals, sr, vocals)
    save_wav(args.instrumental, sr, instrumental)
    print(f'Saved: {args.vocals}, {args.instrumental}')

if __name__ == '__main__':
    main()