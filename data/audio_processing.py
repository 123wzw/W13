import os
import numpy as np
import librosa
import soundfile as sf
import torch
from scipy import signal
from scipy.io import wavfile
from scipy.signal import fftconvolve


def load_audio(file_path, target_sr=16000, duration=1.0):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    try:
        waveform, sr = librosa.load(file_path, sr=target_sr, mono=True)
    except Exception as e:
        try:
            sr, waveform = wavfile.read(file_path)
            if len(waveform.shape) > 1:
                waveform = waveform.mean(axis=1)
            waveform = waveform.astype(np.float32)
            if np.max(np.abs(waveform)) > 0:
                waveform = waveform / np.max(np.abs(waveform))
            if sr != target_sr:
                waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)
        except Exception as e2:
            raise RuntimeError(f"Failed to load audio: {e}, {e2}")

    target_length = int(target_sr * duration)
    if len(waveform) < target_length:
        pad_length = target_length - len(waveform)
        waveform = np.pad(waveform, (0, pad_length), mode='constant')
    else:
        waveform = waveform[:target_length]

    return waveform, target_sr


def preprocess_audio(waveform, target_sr=16000, duration=1.0):
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.cpu().numpy()

    waveform = waveform.astype(np.float32)
    if np.max(np.abs(waveform)) > 0:
        waveform = waveform / np.max(np.abs(waveform))

    target_length = int(target_sr * duration)
    if len(waveform) < target_length:
        pad_length = target_length - len(waveform)
        waveform = np.pad(waveform, (0, pad_length), mode='constant')
    else:
        waveform = waveform[:target_length]

    waveform = torch.from_numpy(waveform).float().unsqueeze(0).unsqueeze(0)
    return waveform


def compute_spectrogram(waveform, sr=16000, n_fft=1024, hop_length=256, n_mels=128):
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.cpu().numpy().squeeze()

    S = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=20,
        fmax=8000
    )
    S_dB = librosa.power_to_db(S, ref=np.max)
    return S_dB


def generate_synthetic_data(num_samples=100, sr=16000, duration=1.0):
    np.random.seed(42)
    samples = []
    labels = []
    class_names = ['submarine', 'whale', 'background']

    target_length = int(sr * duration)
    t = np.linspace(0, duration, target_length, endpoint=False)

    for i in range(num_samples):
        class_idx = np.random.randint(0, 3)

        if class_idx == 0:
            freqs = np.random.uniform(50, 500, 5)
            waveform = np.zeros(target_length)
            for f in freqs:
                waveform += np.sin(2 * np.pi * f * t)
            waveform += np.random.normal(0, 0.1, target_length)
            envelope = np.exp(-t * 2)
            waveform *= envelope

        elif class_idx == 1:
            freqs = np.random.uniform(20, 200, 3)
            waveform = np.zeros(target_length)
            for f in freqs:
                mod = 0.5 + 0.5 * np.sin(2 * np.pi * np.random.uniform(0.5, 2) * t)
                waveform += mod * np.sin(2 * np.pi * f * t)
            waveform += np.random.normal(0, 0.15, target_length)

        else:
            waveform = np.random.normal(0, 0.3, target_length)
            for f in [60, 120, 240, 480]:
                waveform += 0.1 * np.sin(2 * np.pi * f * t)

        if np.max(np.abs(waveform)) > 0:
            waveform = waveform / np.max(np.abs(waveform))

        samples.append(waveform)
        labels.append(class_idx)

    return np.array(samples), np.array(labels), class_names


def calculate_snr(signal, noise):
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power == 0:
        return float('inf')
    return 10 * np.log10(signal_power / noise_power)


def add_noise(waveform, snr_db, noise_type='gaussian'):
    signal_power = np.mean(waveform ** 2)
    if signal_power == 0:
        return waveform.copy()

    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise_std = np.sqrt(noise_power)

    if noise_type == 'gaussian':
        noise = np.random.normal(0, noise_std, len(waveform))
    elif noise_type == 'uniform':
        noise = np.random.uniform(-noise_std * np.sqrt(3), noise_std * np.sqrt(3), len(waveform))
    elif noise_type == 'pink':
        noise = generate_pink_noise(len(waveform))
        noise = noise / np.std(noise) * noise_std
    else:
        noise = np.random.normal(0, noise_std, len(waveform))

    return waveform + noise


def generate_pink_noise(length):
    white = np.random.normal(0, 1, length)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    pink = signal.lfilter(b, a, white)
    return pink


def time_shift(waveform, max_shift=0.1, sr=16000):
    shift_samples = int(np.random.uniform(-max_shift * sr, max_shift * sr))
    if shift_samples > 0:
        return np.pad(waveform[:-shift_samples], (shift_samples, 0), mode='constant')
    elif shift_samples < 0:
        return np.pad(waveform[-shift_samples:], (0, -shift_samples), mode='constant')
    return waveform.copy()


def amplitude_scale(waveform, min_scale=0.5, max_scale=1.5):
    scale = np.random.uniform(min_scale, max_scale)
    return waveform * scale


def time_stretch(waveform, rate=1.0, sr=16000):
    if rate == 1.0:
        return waveform.copy()
    stretched = librosa.effects.time_stretch(waveform, rate=rate)
    if len(stretched) > len(waveform):
        return stretched[:len(waveform)]
    else:
        return np.pad(stretched, (0, len(waveform) - len(stretched)), mode='constant')


def pitch_shift(waveform, n_steps=0, sr=16000):
    if n_steps == 0:
        return waveform.copy()
    return librosa.effects.pitch_shift(waveform, sr=sr, n_steps=n_steps)


def add_reverb(waveform, sr=16000, room_size=0.3):
    impulse_length = int(sr * room_size)
    impulse = np.zeros(impulse_length)
    impulse[0] = 1.0
    decay = np.exp(-np.arange(impulse_length) / (sr * room_size / 3))
    impulse = impulse * decay
    reverberated = fftconvolve(waveform, impulse, mode='full')[:len(waveform)]
    return reverberated / np.max(np.abs(reverberated)) if np.max(np.abs(reverberated)) > 0 else reverberated


def frequency_mask(waveform, sr=16000, num_masks=1, max_width=0.1):
    spec = librosa.stft(waveform)
    freq_bins = spec.shape[0]
    for _ in range(num_masks):
        width = int(np.random.uniform(1, max_width * freq_bins))
        start = np.random.randint(0, freq_bins - width)
        spec[start:start + width, :] = 0
    return librosa.istft(spec)


def random_augment(waveform, sr=16000, snr_range=(-5, 20), augment_prob=0.7):
    if np.random.random() > augment_prob:
        return waveform.copy()

    augmented = waveform.copy()
    augmentations = [
        lambda x: add_noise(x, np.random.uniform(*snr_range), noise_type=np.random.choice(['gaussian', 'pink', 'uniform'])),
        lambda x: time_shift(x, max_shift=0.05, sr=sr),
        lambda x: amplitude_scale(x, min_scale=0.6, max_scale=1.4),
    ]

    num_augments = np.random.randint(1, len(augmentations) + 1)
    selected = np.random.choice(len(augmentations), size=num_augments, replace=False)

    for idx in selected:
        try:
            augmented = augmentations[idx](augmented)
        except Exception:
            pass

    if np.max(np.abs(augmented)) > 0:
        augmented = augmented / np.max(np.abs(augmented))
    return augmented


class AudioDataset(torch.utils.data.Dataset):
    def __init__(self, waveforms, labels, transform=None, augment=False, sr=16000, snr_range=(-5, 20)):
        self.waveforms = waveforms
        self.labels = labels
        self.transform = transform
        self.augment = augment
        self.sr = sr
        self.snr_range = snr_range

    def __len__(self):
        return len(self.waveforms)

    def __getitem__(self, idx):
        waveform = self.waveforms[idx]
        label = self.labels[idx]

        if self.augment:
            waveform = random_augment(waveform, sr=self.sr, snr_range=self.snr_range)

        waveform = torch.from_numpy(waveform).float().unsqueeze(0)
        label = torch.tensor(label).long()

        if self.transform:
            waveform = self.transform(waveform)

        return waveform, label


class AddNoiseAugment:
    def __init__(self, snr_db):
        self.snr_db = snr_db

    def __call__(self, waveform):
        if isinstance(waveform, torch.Tensor):
            waveform_np = waveform.cpu().numpy().squeeze()
        else:
            waveform_np = waveform
        augmented = add_noise(waveform_np, self.snr_db)
        if isinstance(waveform, torch.Tensor):
            return torch.from_numpy(augmented).float().unsqueeze(0)
        return augmented


class RandomAugment:
    def __init__(self, sr=16000, snr_range=(-5, 20), augment_prob=0.7):
        self.sr = sr
        self.snr_range = snr_range
        self.augment_prob = augment_prob

    def __call__(self, waveform):
        if isinstance(waveform, torch.Tensor):
            waveform_np = waveform.cpu().numpy().squeeze()
        else:
            waveform_np = waveform

        augmented = random_augment(
            waveform_np,
            sr=self.sr,
            snr_range=self.snr_range,
            augment_prob=self.augment_prob
        )

        if isinstance(waveform, torch.Tensor):
            return torch.from_numpy(augmented).float().unsqueeze(0)
        return augmented


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    waveforms, labels, class_names = generate_synthetic_data(num_samples=5)
    print(f"Generated {len(waveforms)} samples")
    print(f"Classes: {class_names}")
    print(f"Labels: {labels}")

    spec = compute_spectrogram(waveforms[0])
    print(f"Spectrogram shape: {spec.shape}")

    audio_tensor = preprocess_audio(waveforms[0])
    print(f"Preprocessed tensor shape: {audio_tensor.shape}")
