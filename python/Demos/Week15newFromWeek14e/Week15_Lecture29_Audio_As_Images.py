# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python [conda env:ecen45632]
#     language: python
#     name: conda-env-ecen45632-py
# ---

# %% [markdown]
# # Week 15, Lecture 29: From DSP to Deep Learning — Audio as Images
#
# This notebook builds a complete PyTorch audio input pipeline. It starts with a synthetic signal so the core cells run without a downloaded dataset, then defines a file-backed `Dataset` for real projects.
#
# **Learning goals**
#
# 1. Connect the STFT to a Mel-spectrogram tensor.
# 2. standardize sample rate, channel count, duration, and feature scale.
# 3. explain every dimension in `[batch, 1, n_mels, frames]`.
# 4. avoid split leakage and nondeterministic evaluation crops.

# %% [markdown]
# ## 1. Imports and reproducibility
#
# The main path uses `torch` and `torchaudio`. Matplotlib is used only for classroom visualization.

# %%
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    import torchaudio
    import torchaudio.transforms as T
except Exception as exc:
    torchaudio = None
    T = None
    print(f'TorchAudio is unavailable: {exc}')

SEED = 14
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('torch:', torch.__version__, '| device:', device)
if torchaudio is not None:
    print('torchaudio:', torchaudio.__version__)

# %% [markdown]
# ## 2. A signal with changing frequency content
#
# The signal contains a low tone, a higher tone, and a chirp. A global spectrum can report which frequencies occur, but the STFT also reports when they occur.

# %%
sample_rate = 16_000
duration_s = 3.0
t = torch.arange(int(sample_rate * duration_s)) / sample_rate

tone_a = torch.sin(2 * torch.pi * 440 * t) * (t < 1.0)
tone_b = 0.7 * torch.sin(2 * torch.pi * 1200 * t) * ((t >= 1.0) & (t < 2.0))
phase = 2 * torch.pi * (250 * t + 0.5 * 900 * t**2)
chirp = 0.7 * torch.sin(phase) * (t >= 2.0)
waveform = (tone_a + tone_b + chirp).unsqueeze(0)  # [channel, sample]
waveform += 0.015 * torch.randn_like(waveform)
waveform.shape

# %%
fig, ax = plt.subplots(figsize=(12, 2.5))
ax.plot(t, waveform[0], linewidth=0.7)
ax.set(xlabel='Time (s)', ylabel='Amplitude', title='Synthetic nonstationary audio')
ax.grid(alpha=0.2)
plt.show()

# %% [markdown]
# ## 3. STFT: a matrix indexed by frequency and frame
#
# For analysis window $w[n]$ and hop $R$,
#
# $$X[m,k] = \sum_n x[n]w[n-mR]e^{-j2\pi kn/N}.$$
#
# With `center=False`, the number of complete frames is
#
# $$T = 1 + \left\lfloor\frac{L-N}{R}\right\rfloor.$$

# %%
n_fft = 512
win_length = 400
hop_length = 160
window = torch.hann_window(win_length)

X = torch.stft(
    waveform[0], n_fft=n_fft, hop_length=hop_length,
    win_length=win_length, window=window,
    center=False, return_complex=True
)
power = X.abs().square()
expected_frames = 1 + (waveform.shape[-1] - n_fft) // hop_length
print('STFT shape:', tuple(X.shape))
print('Expected frames:', expected_frames)

# %%
power_db = 10 * torch.log10(power.clamp_min(1e-10))
fig, ax = plt.subplots(figsize=(11, 4))
extent = [0, duration_s, 0, sample_rate / 2]
im = ax.imshow(power_db.numpy(), origin='lower', aspect='auto', extent=extent, cmap='magma')
ax.set(xlabel='Time (s)', ylabel='Frequency (Hz)', title='STFT power in dB')
fig.colorbar(im, ax=ax, label='dB')
plt.show()

# %% [markdown]
# ### Checkpoint 1
#
# If `hop_length` decreases from 160 to 80 while every other parameter stays fixed, what changes?
#
# **Answer:** The frame rate roughly doubles, so the time dimension roughly doubles. The FFT-bin spacing $f_s/N$ does not change because `n_fft` does not change. Adjacent frames overlap more, so computation and storage increase.

# %% [markdown]
# ## 4. Mel-spectrogram and dB conversion
#
# A Mel filter bank combines neighboring linear-frequency power bins. For power $P$,
#
# $$P_{\mathrm{dB}} = 10\log_{10}\left(\frac{P}{P_{\mathrm{ref}}}\right).$$
#
# The logarithm compresses a large dynamic range. The small lower bound prevents $\log(0)$.

# %%
if T is None:
    raise RuntimeError('Install a PyTorch-compatible torchaudio build to run this section.')

mel_transform = T.MelSpectrogram(
    sample_rate=sample_rate, n_fft=n_fft,
    win_length=win_length, hop_length=hop_length,
    n_mels=64, f_min=40.0, f_max=7600.0,
    power=2.0, center=False, norm='slaney', mel_scale='slaney'
)
to_db = T.AmplitudeToDB(stype='power', top_db=80)
mel_power = mel_transform(waveform)       # [channel, mel, frame]
mel_db = to_db(mel_power)
print('Mel power:', tuple(mel_power.shape), '| Mel dB:', tuple(mel_db.shape))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
axes[0].imshow(mel_power[0].numpy(), origin='lower', aspect='auto', cmap='magma')
axes[0].set(title='Linear power', xlabel='Frame', ylabel='Mel bin')
im = axes[1].imshow(mel_db[0].numpy(), origin='lower', aspect='auto', cmap='magma')
axes[1].set(title='Power converted to dB', xlabel='Frame', ylabel='Mel bin')
fig.colorbar(im, ax=axes[1], label='dB')
plt.show()


# %% [markdown]
# ## 5. Fixed-length patching
#
# A dense batch requires equal tensor shapes. Training can use a random crop as augmentation. Validation and testing should use a deterministic crop. Short clips require padding.

# %%
def crop_or_pad(waveform, target_samples, *, training, generator=None):
    length = waveform.shape[-1]
    if length < target_samples:
        return F.pad(waveform, (0, target_samples - length)), length
    if length == target_samples:
        return waveform, length

    max_start = length - target_samples
    if training:
        start = int(torch.randint(max_start + 1, (1,), generator=generator))
    else:
        start = max_start // 2
    return waveform[..., start:start + target_samples], target_samples

for seconds in [1.2, 3.0, 4.6]:
    x = torch.ones(1, int(seconds * sample_rate))
    patch, valid = crop_or_pad(x, 3 * sample_rate, training=False)
    print(f'{seconds:>3.1f} s input -> {patch.shape[-1]} samples, {valid} valid samples')


# %% [markdown]
# ### Padding caveat
#
# Zero padding creates low-energy frames. A CNN can learn that pattern as a shortcut if padding correlates with a class. Keep the valid length or a frame mask when the model or loss needs to ignore padded regions.

# %% [markdown]
# ## 6. A file-backed PyTorch `Dataset`
#
# Each record should contain `path`, `label`, and ideally a `group` such as speaker, patient, machine, or recording session. Split by group before generating patches.

# %%
@dataclass(frozen=True)
class AudioRecord:
    path: str
    label: int
    group: str

class MelPatchDataset(Dataset):
    def __init__(
        self, records: Sequence[AudioRecord], *, target_sr=16_000,
        seconds=3.0, n_fft=512, win_length=400, hop_length=160,
        n_mels=64, training=True, normalize=True
    ):
        if torchaudio is None:
            raise RuntimeError('torchaudio is required for file-backed loading')
        self.records = list(records)
        self.target_sr = target_sr
        self.target_samples = round(seconds * target_sr)
        self.training = training
        self.normalize = normalize
        self.mel = T.MelSpectrogram(
            sample_rate=target_sr, n_fft=n_fft, win_length=win_length,
            hop_length=hop_length, n_mels=n_mels, f_min=40.0,
            f_max=target_sr / 2, power=2.0, center=False,
            norm='slaney', mel_scale='slaney'
        )
        self.to_db = T.AmplitudeToDB(stype='power', top_db=80)

    def __len__(self):
        return len(self.records)

    def _load_mono(self, path):
        waveform, sr = torchaudio.load(path)  # [channel, sample]
        waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.target_sr:
            waveform = T.Resample(sr, self.target_sr)(waveform)
        return waveform

    def __getitem__(self, index):
        record = self.records[index]
        waveform = self._load_mono(record.path)
        waveform, valid_samples = crop_or_pad(
            waveform, self.target_samples, training=self.training
        )
        features = self.to_db(self.mel(waveform))  # [1, mel, frame]
        if self.normalize:
            mean = features.mean()
            std = features.std().clamp_min(1e-6)
            features = (features - mean) / std
        return {
            'features': features,
            'label': torch.tensor(record.label, dtype=torch.long),
            'valid_samples': torch.tensor(valid_samples),
            'group': record.group,
            'path': record.path,
        }


# %% [markdown]
# ### Why the channel dimension remains
#
# `MelSpectrogram` returns `[channel, n_mels, frames]`. Keeping the mono channel dimension means the `DataLoader` stacks examples into `[batch, 1, n_mels, frames]`, which is the shape expected by `torch.nn.Conv2d`.

# %% [markdown]
# ## 7. A synthetic dataset that runs immediately
#
# This dataset uses the same patching and feature transforms but synthesizes two classes: rising and falling chirps.

# %%
class SyntheticChirpDataset(Dataset):
    def __init__(self, count=32, target_sr=16_000, seconds=3.0, n_mels=64):
        self.count = count
        self.sr = target_sr
        self.samples = round(seconds * target_sr)
        self.mel = T.MelSpectrogram(
            sample_rate=target_sr, n_fft=512, win_length=400,
            hop_length=160, n_mels=n_mels, power=2.0,
            center=False, norm='slaney', mel_scale='slaney'
        )
        self.to_db = T.AmplitudeToDB('power', top_db=80)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        label = index % 2
        g = torch.Generator().manual_seed(10_000 + index)
        t = torch.arange(self.samples) / self.sr
        f0, slope = ((250.0, 850.0) if label == 0 else (2800.0, -700.0))
        phase = 2 * torch.pi * (f0 * t + 0.5 * slope * t**2)
        x = torch.sin(phase) + 0.03 * torch.randn(self.samples, generator=g)
        feat = self.to_db(self.mel(x.unsqueeze(0)))
        feat = (feat - feat.mean()) / feat.std().clamp_min(1e-6)
        return feat, torch.tensor(label)

loader = DataLoader(SyntheticChirpDataset(), batch_size=8, shuffle=True)
xb, yb = next(iter(loader))
print('features:', tuple(xb.shape), 'labels:', tuple(yb.shape))

# %%
fig, axes = plt.subplots(2, 4, figsize=(12, 5), constrained_layout=True)
for ax, feature, label in zip(axes.flat, xb, yb):
    ax.imshow(feature[0], origin='lower', aspect='auto', cmap='magma')
    ax.set_title(f'class {int(label)}')
    ax.set_xticks([]); ax.set_yticks([])
plt.show()

# %% [markdown]
# ## 8. Shape check with a small CNN
#
# This cell verifies the interface. It does not attempt to train a useful classifier.

# %%
model = torch.nn.Sequential(
    torch.nn.Conv2d(1, 8, kernel_size=3, padding=1),
    torch.nn.ReLU(),
    torch.nn.MaxPool2d(2),
    torch.nn.Conv2d(8, 16, kernel_size=3, padding=1),
    torch.nn.ReLU(),
    torch.nn.AdaptiveAvgPool2d((1, 1)),
    torch.nn.Flatten(),
    torch.nn.Linear(16, 2),
).to(device)

logits = model(xb.to(device))
loss = F.cross_entropy(logits, yb.to(device))
loss.backward()
print('logits:', tuple(logits.shape), '| loss:', float(loss))

# %% [markdown]
# ## 9. In-class exercises
#
# ### Exercise A: frame count
# For a 3-second, 16 kHz waveform with `n_fft=512`, `hop_length=160`, and `center=False`, predict the number of frames before running the code.
#
# ### Exercise B: shape bug
# A student calls `features.squeeze()` in `__getitem__`. Explain why this can break `Conv2d`. Repair the code.
#
# ### Exercise C: evaluation policy
# Replace the validation random crop with a center crop. Explain why the metric becomes easier to reproduce.

# %% [markdown]
# ## In-class exercise solutions
#
# **A.** $L=48{,}000$, so $T=1+\lfloor(48{,}000-512)/160\rfloor=297$ frames.
#
# **B.** An unconstrained `squeeze()` can remove the one-channel dimension. Use no squeeze, or use `squeeze(dim=0)` only when a downstream interface explicitly expects `[mel, frame]`. For `Conv2d`, return `[1, mel, frame]`.
#
# **C.** A center crop uses the same input region on every evaluation pass. Random validation crops add sampling noise to the metric and can make model comparisons unstable.

# %% [markdown]
# ## 10. Engineering checklist
#
# - Split recordings by speaker, patient, machine, or session before patch extraction.
# - Fit dataset-level normalization statistics on the training split only.
# - Use random crops for training and deterministic crops for validation and testing.
# - Log sample rate, crop duration, FFT size, hop length, Mel settings, and dB settings with the model.
# - Inspect batches visually and verify label balance before training.
# - Cache features only when preprocessing no longer changes.

# %% [markdown]
# ## Optional librosa equivalent
#
# ```python
# import librosa
# y, sr = librosa.load(path, sr=16_000, mono=True)
# S = librosa.feature.melspectrogram(
#     y=y, sr=sr, n_fft=512, win_length=400, hop_length=160,
#     n_mels=64, fmin=40, fmax=8000, power=2.0
# )
# S_db = librosa.power_to_db(S, ref=np.max, top_db=80)
# features = torch.from_numpy(S_db).float().unsqueeze(0)
# ```
#
# Do not mix torchaudio and librosa defaults without recording the exact parameters. Their Mel conventions, normalization, centering, and reference choices can differ.

# %% [markdown]
# ## References
#
# - A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, Chapter 10.
# - S. Raschka, Y. Liu, and V. Mirjalili, *Machine Learning with PyTorch and Scikit-Learn*, Chapter 14.
# - PyTorch documentation: `Dataset`, `DataLoader`, and TorchAudio feature extraction APIs.
# - librosa documentation: `melspectrogram` and `power_to_db`.
