import os
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset

class UrbanSoundDataset(Dataset):
    def __init__(
        self,
        annotations_file,
        audio_dir,
        folds,
        target_sr=16000,
        target_duration=4.0,
        target_channels=1,
        transform=None,
    ):
        self.df = pd.read_csv(annotations_file)
        # Filter by fold (UrbanSound8K uses 10 predefined folds for cross-validation)
        self.df = self.df[self.df["fold"].isin(folds)].reset_index(drop=True)
        
        self.audio_dir = audio_dir
        self.target_sr = target_sr
        self.target_samples = int(target_sr * target_duration)
        self.target_channels = target_channels
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = os.path.join(
            self.audio_dir, f"fold{row['fold']}", row["slice_file_name"]
        )
        label = row["classID"]

        # 1. Load audio: returns shape (channels, samples)
        waveform, sr = torchaudio.load(audio_path)

        # 2. Standardize channel count (Mono <-> Stereo)
        waveform = self._fix_channels(waveform)

        # 3. Standardize sample rate
        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.target_sr)
            waveform = resampler(waveform)

        # 4. Standardize duration (pad or truncate to fixed length)
        waveform = self._fix_length(waveform)

        # 5. Apply optional feature transforms (e.g., MelSpectrogram -> AmplitudeToDB)
        if self.transform is not None:
            waveform = self.transform(waveform)

        return waveform, label

    def _fix_channels(self, waveform):
        current_channels = waveform.shape[0]
        if current_channels == self.target_channels:
            return waveform
        if self.target_channels == 1:
            # Downmix stereo to mono by averaging channels
            return waveform.mean(dim=0, keepdim=True)
        if self.target_channels == 2 and current_channels == 1:
            # Duplicate mono channel to create 2-channel input
            return waveform.repeat(2, 1)
        raise ValueError(f"Unsupported channel conversion: {current_channels} -> {self.target_channels}")

    def _fix_length(self, waveform):
        num_samples = waveform.shape[1]
        if num_samples > self.target_samples:
            # Truncate extra samples
            waveform = waveform[:, :self.target_samples]
        elif num_samples < self.target_samples:
            # Right-pad with zeros
            pad_amount = self.target_samples - num_samples
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        return waveform
