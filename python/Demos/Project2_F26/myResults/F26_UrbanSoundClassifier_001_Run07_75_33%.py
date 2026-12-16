F26 Urban Sound Classifier 001

Urban sound classifier using pytorch and filterbanks

Incremental build to include loading UrbanSound dataset

Based on Urban Sound Classifier 002 from ECEN 4/5632 Fall 2025


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchsummary import summary
import torchaudio
import torchaudio.transforms as T
import numpy as np
import pandas as pd
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import random
import IPython.display as ipd

# Urban sound classes
URBAN_CLASSES = [
    'air_conditioner', 'car_horn', 'children_playing', 'dog_bark',
    'drilling', 'engine_idling', 'gun_shot', 'jackhammer',
    'siren', 'street_music'
]

class UrbanSoundDataset(Dataset):
    """
    PyTorch Dataset for UrbanSound8K
    
    Args:
        annotations_file: Path to metadata CSV file
        audio_dir: Root directory containing fold subdirectories
        transformation: Audio transformation to apply (e.g., MelSpectrogram)
        target_sample_rate: Sample rate to resample audio to
        num_samples: Number of samples to pad/truncate to
        fold: Specific fold to load (None for all folds)
    """
    def __init__(self, 
                 annotations_file,
                 audio_dir,
                 transformation=None,
                 target_sample_rate=22050,
                 num_samples=44100,
                 fold=None):
        self.annotations = pd.read_csv(annotations_file)
        
        # Filter by fold or list of folds if specified
        if fold is not None:
            if isinstance(fold, list) or isinstance(fold, np.ndarray):
                self.annotations = self.annotations[self.annotations['fold'].isin(fold)]
            else:
                self.annotations = self.annotations[self.annotations['fold'] == fold]
        
        self.audio_dir = audio_dir
        self.transformation = transformation
        self.target_sample_rate = target_sample_rate
        self.num_samples = num_samples
        
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        # Get audio file path
        audio_sample_path = self._get_audio_sample_path(idx)
        label = self._get_audio_sample_label(idx)
        
        # Load audio
        signal, sr = torchaudio.load(audio_sample_path)
        
        # Resample if necessary
        signal = self._resample_if_necessary(signal, sr)
        
        # Mix down to mono if necessary
        signal = self._mix_down_if_necessary(signal)
        
        # Pad or truncate to fixed length
        signal = self._pad_or_truncate(signal)
        
        # Apply transformation
        if self.transformation:
            signal = self.transformation(signal)
        
        return signal.squeeze(0), label
    
    def _get_audio_sample_path(self, idx):
        fold = f"fold{self.annotations.iloc[idx]['fold']}"
        filename = self.annotations.iloc[idx]['slice_file_name']
        path = os.path.join(self.audio_dir, fold, filename)
        return path
    
    def _get_audio_sample_label(self, idx):
        return self.annotations.iloc[idx]['classID']
    
    def _resample_if_necessary(self, signal, sr):
        if sr != self.target_sample_rate:
            resampler = T.Resample(sr, self.target_sample_rate)
            signal = resampler(signal)
        return signal
    
    def _mix_down_if_necessary(self, signal):
        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)
        return signal
    
    def _pad_or_truncate(self, signal):
        length = signal.shape[1]
        if length > self.num_samples:
            signal = signal[:, :self.num_samples]
        elif length < self.num_samples:
            pad_length = self.num_samples - length
            signal = torch.nn.functional.pad(signal, (0, pad_length))
        return signal

# Parameters

BATCH_SIZE = 32
N_MELS = 128

ANNOTATIONS_FILE = "UrbanSound8K/metadata/UrbanSound8K.csv"
AUDIO_DIR = "UrbanSound8K/audio"
SAMPLE_RATE = 22050
NUM_SAMPLES = 88200   # 4 sec at 22050 Hz
#NUM_SAMPLES = 8*22050

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

Using device: cpu

# Instantiate dataset
    
# Define transformation (Mel Spectrogram)
mel_spectrogram_db = torch.nn.Sequential(
    T.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=2048,
        hop_length=512,
        n_mels=N_MELS
        ),
    T.AmplitudeToDB(top_db=80.0)
)

# Create dataset for folds 1,2,3,4,5,6,7,8 (training)
# Create dataset for folds 2,3,4,5,6,7,8,9 (training)
# Create dataset for folds 1,3,4,5,6,7,8,9 (training)
# Create dataset for folds 1,2,4,5,6,7,8,9 (training)
# Create dataset for folds 1,2,3,5,6,7,8,9 (training)
# Create dataset for folds 1,2,3,4,6,7,8,9 (training)
# Create dataset for folds 1,2,3,4,5,7,8,9 (training)
train_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    # fold=[1,2,3,4,5,6,7,8]
    # fold=[2,3,4,5,6,7,8,9]
    # fold=[1,3,4,5,6,7,8,9]
    # fold=[1,2,4,5,6,7,8,9]
    # fold=[1,2,3,5,6,7,8,9]
    # fold=[1,2,3,4,6,7,8,9]
    fold=[1,2,3,4,5,7,8,9]
)

# Create dataset for fold 9 (validating)
# Create dataset for fold 1 (validating)
# Create dataset for fold 2 (validating)
# Create dataset for fold 3 (validating)
# Create dataset for fold 4 (validating)
# Create dataset for fold 5 (validating)
# Create dataset for fold 6 (validating)
val_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    # fold=9
    # fold=1
    # fold=2
    # fold=3
    # fold=4
    # fold=5
    fold=6
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    #shuffle=False,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(train_dataset[0][0].shape)
#print(train_dataset[0][0].squeeze(0).shape)

torch.Size([128, 173])

class UrbanSoundCNN(nn.Module):
    """CNN for urban sound classification using filterbank features"""
    def __init__(self, n_mels=128, n_classes=10, dropout=0.5):
        super().__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3 , padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)

        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully connected layers
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, n_classes)

        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Args:
            x: (batch, n_mels, time_frames)
        Returns:
            logits: (batch, n_classes)
        """
        # Add channel dimension
        x = x.unsqueeze(1)   # (batch, 1, n_mels, time_frames

        # Convolutional  blocks
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        x = self.pool4(self.relu(self.bn4(self.conv4(x))))

        # Global pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        # Fully connected
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x

def train_model(model, train_loader, val_loader, device, epochs=50, lr=0.001):
    """Training loop with comprehensive tracking"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                       factor=0.5, patience=5)
    
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            #print(f"Features shape {features.shape}, Labels shape {labels.shape}")
            
            optimizer.zero_grad()
            outputs = model(features)
            #print(f"Outputs len {len(outputs)}")
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        # Update learning rate
        scheduler.step(val_loss)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
        
        print(f'Epoch [{epoch+1}/{epochs}]')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print(f'  Best Val Acc: {best_val_acc:.2f}%')
    
    return train_losses, val_losses, train_accs, val_accs

# Train model

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')
    
# Initialize model
model = UrbanSoundCNN(n_mels=N_MELS, n_classes=len(URBAN_CLASSES))
model = model.to(device)
    
print(f'\nModel Architecture:')
print(model)
print(f'\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}')
    
Using device: cpu

Model Architecture:
UrbanSoundCNN(
  (conv1): Conv2d(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (bn1): BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
  (pool1): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (conv2): Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (bn2): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
  (pool2): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (conv3): Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (bn3): BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
  (pool3): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (conv4): Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (bn4): BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
  (pool4): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (global_pool): AdaptiveAvgPool2d(output_size=(1, 1))
  (dropout): Dropout(p=0.5, inplace=False)
  (fc1): Linear(in_features=256, out_features=128, bias=True)
  (fc2): Linear(in_features=128, out_features=10, bias=True)
  (relu): ReLU()
)

Total parameters: 422,986

ix = 3
print(train_dataset[ix][0].shape)
print(np.shape(train_dataset[ix][0].cpu().numpy()))
summary(model, np.shape(train_dataset[ix][0].cpu().numpy()))

torch.Size([128, 173])
(128, 173)
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1         [-1, 32, 128, 173]             320
       BatchNorm2d-2         [-1, 32, 128, 173]              64
              ReLU-3         [-1, 32, 128, 173]               0
         MaxPool2d-4           [-1, 32, 64, 86]               0
            Conv2d-5           [-1, 64, 64, 86]          18,496
       BatchNorm2d-6           [-1, 64, 64, 86]             128
              ReLU-7           [-1, 64, 64, 86]               0
         MaxPool2d-8           [-1, 64, 32, 43]               0
            Conv2d-9          [-1, 128, 32, 43]          73,856
      BatchNorm2d-10          [-1, 128, 32, 43]             256
             ReLU-11          [-1, 128, 32, 43]               0
        MaxPool2d-12          [-1, 128, 16, 21]               0
           Conv2d-13          [-1, 256, 16, 21]         295,168
      BatchNorm2d-14          [-1, 256, 16, 21]             512
             ReLU-15          [-1, 256, 16, 21]               0
        MaxPool2d-16           [-1, 256, 8, 10]               0
AdaptiveAvgPool2d-17            [-1, 256, 1, 1]               0
          Dropout-18                  [-1, 256]               0
           Linear-19                  [-1, 128]          32,896
             ReLU-20                  [-1, 128]               0
          Dropout-21                  [-1, 128]               0
           Linear-22                   [-1, 10]           1,290
================================================================
Total params: 422,986
Trainable params: 422,986
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.08
Forward/backward pass size (MB): 32.79
Params size (MB): 1.61
Estimated Total Size (MB): 34.49
----------------------------------------------------------------


#train_losses, val_losses, train_accs, val_accs = train_model(model, train_loader, test_loader, device)
train_losses, val_losses, train_accs, val_accs = train_model(model, train_loader, val_loader, device, 50)

Epoch [1/50]
  Train Loss: 1.6807, Train Acc: 36.17%
  Val Loss: 1.7594, Val Acc: 34.63%
  Best Val Acc: 34.63%
Epoch [2/50]
  Train Loss: 1.2667, Train Acc: 53.83%
  Val Loss: 1.3952, Val Acc: 51.40%
  Best Val Acc: 51.40%
Epoch [3/50]
  Train Loss: 1.0271, Train Acc: 63.45%
  Val Loss: 1.6044, Val Acc: 48.72%
  Best Val Acc: 51.40%
Epoch [4/50]
  Train Loss: 0.8848, Train Acc: 68.81%
  Val Loss: 1.2514, Val Acc: 63.18%
  Best Val Acc: 63.18%
Epoch [5/50]
  Train Loss: 0.7954, Train Acc: 72.24%
  Val Loss: 1.1798, Val Acc: 61.00%
  Best Val Acc: 63.18%
Epoch [6/50]
  Train Loss: 0.7056, Train Acc: 76.77%
  Val Loss: 1.1135, Val Acc: 62.21%
  Best Val Acc: 63.18%
Epoch [7/50]
  Train Loss: 0.6343, Train Acc: 79.07%
  Val Loss: 1.1730, Val Acc: 70.23%
  Best Val Acc: 70.23%
Epoch [8/50]
  Train Loss: 0.5902, Train Acc: 81.00%
  Val Loss: 1.2848, Val Acc: 65.49%
  Best Val Acc: 70.23%
Epoch [9/50]
  Train Loss: 0.5460, Train Acc: 81.94%
  Val Loss: 1.8079, Val Acc: 54.07%
  Best Val Acc: 70.23%
Epoch [10/50]
  Train Loss: 0.5167, Train Acc: 83.61%
  Val Loss: 1.4960, Val Acc: 62.21%
  Best Val Acc: 70.23%
Epoch [11/50]
  Train Loss: 0.4208, Train Acc: 86.58%
  Val Loss: 2.2376, Val Acc: 53.58%
  Best Val Acc: 70.23%
Epoch [12/50]
  Train Loss: 0.4383, Train Acc: 85.89%
  Val Loss: 2.1203, Val Acc: 61.60%
  Best Val Acc: 70.23%
Epoch [13/50]
  Train Loss: 0.3502, Train Acc: 88.72%
  Val Loss: 1.3130, Val Acc: 74.12%
  Best Val Acc: 74.12%
Epoch [14/50]
  Train Loss: 0.3162, Train Acc: 89.95%
  Val Loss: 1.4151, Val Acc: 69.62%
  Best Val Acc: 74.12%
Epoch [15/50]
  Train Loss: 0.2819, Train Acc: 90.94%
  Val Loss: 1.6560, Val Acc: 68.17%
  Best Val Acc: 74.12%
Epoch [16/50]
  Train Loss: 0.2765, Train Acc: 91.04%
  Val Loss: 1.3028, Val Acc: 67.44%
  Best Val Acc: 74.12%
Epoch [17/50]
  Train Loss: 0.2789, Train Acc: 90.48%
  Val Loss: 1.6349, Val Acc: 65.74%
  Best Val Acc: 74.12%
Epoch [18/50]
  Train Loss: 0.2684, Train Acc: 91.57%
  Val Loss: 1.5389, Val Acc: 67.56%
  Best Val Acc: 74.12%
Epoch [19/50]
  Train Loss: 0.2131, Train Acc: 92.96%
  Val Loss: 1.5847, Val Acc: 72.05%
  Best Val Acc: 74.12%
Epoch [20/50]
  Train Loss: 0.1956, Train Acc: 93.18%
  Val Loss: 1.3117, Val Acc: 71.81%
  Best Val Acc: 74.12%
Epoch [21/50]
  Train Loss: 0.2000, Train Acc: 93.34%
  Val Loss: 1.7114, Val Acc: 69.74%
  Best Val Acc: 74.12%
Epoch [22/50]
  Train Loss: 0.1924, Train Acc: 93.42%
  Val Loss: 1.6755, Val Acc: 69.50%
  Best Val Acc: 74.12%
Epoch [23/50]
  Train Loss: 0.1797, Train Acc: 94.36%
  Val Loss: 1.5785, Val Acc: 71.08%
  Best Val Acc: 74.12%
Epoch [24/50]
  Train Loss: 0.1874, Train Acc: 94.09%
  Val Loss: 1.4758, Val Acc: 73.88%
  Best Val Acc: 74.12%
Epoch [25/50]
  Train Loss: 0.1642, Train Acc: 94.61%
  Val Loss: 1.4877, Val Acc: 74.36%
  Best Val Acc: 74.36%
Epoch [26/50]
  Train Loss: 0.1440, Train Acc: 95.46%
  Val Loss: 1.6378, Val Acc: 72.30%
  Best Val Acc: 74.36%
Epoch [27/50]
  Train Loss: 0.1490, Train Acc: 95.05%
  Val Loss: 1.4876, Val Acc: 74.24%
  Best Val Acc: 74.36%
Epoch [28/50]
  Train Loss: 0.1395, Train Acc: 95.39%
  Val Loss: 1.6446, Val Acc: 71.20%
  Best Val Acc: 74.36%
Epoch [29/50]
  Train Loss: 0.1410, Train Acc: 95.62%
  Val Loss: 1.7958, Val Acc: 71.57%
  Best Val Acc: 74.36%
Epoch [30/50]
  Train Loss: 0.1372, Train Acc: 95.59%
  Val Loss: 1.6300, Val Acc: 69.99%
  Best Val Acc: 74.36%
Epoch [31/50]
  Train Loss: 0.1352, Train Acc: 95.73%
  Val Loss: 1.6103, Val Acc: 72.05%
  Best Val Acc: 74.36%
Epoch [32/50]
  Train Loss: 0.1226, Train Acc: 96.13%
  Val Loss: 1.6397, Val Acc: 73.75%
  Best Val Acc: 74.36%
Epoch [33/50]
  Train Loss: 0.1212, Train Acc: 95.81%
  Val Loss: 1.5092, Val Acc: 73.03%
  Best Val Acc: 74.36%
Epoch [34/50]
  Train Loss: 0.1248, Train Acc: 96.25%
  Val Loss: 1.5505, Val Acc: 73.88%
  Best Val Acc: 74.36%
Epoch [35/50]
  Train Loss: 0.1207, Train Acc: 96.22%
  Val Loss: 1.6098, Val Acc: 74.12%
  Best Val Acc: 74.36%
Epoch [36/50]
  Train Loss: 0.1133, Train Acc: 96.48%
  Val Loss: 1.5110, Val Acc: 73.63%
  Best Val Acc: 74.36%
Epoch [37/50]
  Train Loss: 0.1031, Train Acc: 96.99%
  Val Loss: 1.5086, Val Acc: 75.33%
  Best Val Acc: 75.33%
Epoch [38/50]
  Train Loss: 0.1019, Train Acc: 96.71%
  Val Loss: 1.5870, Val Acc: 74.48%
  Best Val Acc: 75.33%
Epoch [39/50]
  Train Loss: 0.1127, Train Acc: 96.35%
  Val Loss: 1.5858, Val Acc: 73.75%
  Best Val Acc: 75.33%
Epoch [40/50]
  Train Loss: 0.1083, Train Acc: 96.41%
  Val Loss: 1.5581, Val Acc: 73.88%
  Best Val Acc: 75.33%
Epoch [41/50]
  Train Loss: 0.1000, Train Acc: 96.75%
  Val Loss: 1.6581, Val Acc: 73.15%
  Best Val Acc: 75.33%
Epoch [42/50]
  Train Loss: 0.1121, Train Acc: 96.28%
  Val Loss: 1.5504, Val Acc: 74.85%
  Best Val Acc: 75.33%
Epoch [43/50]
  Train Loss: 0.1043, Train Acc: 96.35%
  Val Loss: 1.5175, Val Acc: 74.97%
  Best Val Acc: 75.33%
Epoch [44/50]
  Train Loss: 0.0990, Train Acc: 97.09%
  Val Loss: 1.5483, Val Acc: 74.97%
  Best Val Acc: 75.33%
Epoch [45/50]
  Train Loss: 0.1004, Train Acc: 96.82%
  Val Loss: 1.6616, Val Acc: 74.24%
  Best Val Acc: 75.33%
Epoch [46/50]
  Train Loss: 0.1027, Train Acc: 96.71%
  Val Loss: 1.6326, Val Acc: 74.61%
  Best Val Acc: 75.33%
Epoch [47/50]
  Train Loss: 0.1018, Train Acc: 96.61%
  Val Loss: 1.6002, Val Acc: 74.12%
  Best Val Acc: 75.33%
Epoch [48/50]
  Train Loss: 0.1002, Train Acc: 96.88%
  Val Loss: 1.6081, Val Acc: 74.36%
  Best Val Acc: 75.33%
Epoch [49/50]
  Train Loss: 0.0995, Train Acc: 96.76%
  Val Loss: 1.6079, Val Acc: 74.48%
  Best Val Acc: 75.33%
Epoch [50/50]
  Train Loss: 0.0974, Train Acc: 97.00%
  Val Loss: 1.6060, Val Acc: 74.61%
  Best Val Acc: 75.33%

print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.6807441198987658, 1.2666821096817293, 1.0270991684085105, 0.88476413420962, 0.7953948447337518, 0.7056194208056679, 0.6342737249254641, 0.5902360003458429, 0.5459942022734637, 0.5166900965018509, 0.42079449920363016, 0.43830769950717824, 0.3501717220334446, 0.3162037657902521, 0.2818559651258844, 0.2764883977592801, 0.2788788713261957, 0.2683742039445029, 0.21309851945221964, 0.19559374881478456, 0.2000303878301409, 0.19243175310516789, 0.17973357878996235, 0.1874326418714421, 0.1641982367000968, 0.14400688148360716, 0.14898773962083986, 0.13945646127643763, 0.1410321859280448, 0.13716292106946804, 0.13523281033559623, 0.12263505048291311, 0.12117363307709338, 0.12484565624604803, 0.12072810844193756, 0.11334528481773189, 0.10308470606500476, 0.10191414274309016, 0.11270963929896981, 0.1083450912249304, 0.10002926620127996, 0.11206455919807314, 0.1042727645638302, 0.09903471956948215, 0.10035569119642224, 0.10272211906377951, 0.1018297227660017, 0.10018267076277086, 0.09946028321003753, 0.09739804588789247]
val_losses [1.7593643688238585, 1.395180378968899, 1.6043714135885239, 1.2514255619966066, 1.1798075116597688, 1.113465116574214, 1.172978027508809, 1.2848118033546667, 1.8078849841482365, 1.4960492233244271, 2.2375809719356208, 2.1202846064877052, 1.3129612423766117, 1.4151383323165088, 1.6560369184097419, 1.3028451771690295, 1.634854911110149, 1.5388850344774814, 1.5847296873823955, 1.311723032249854, 1.7114318184411297, 1.675461337973292, 1.5784953161357687, 1.4758364220078175, 1.487658233883289, 1.637845258658322, 1.4875839366935766, 1.6445627385893693, 1.7957753625053625, 1.6300013529566617, 1.6102867603588562, 1.6396579277486756, 1.5091805123867323, 1.5504500945456898, 1.6098156745473926, 1.5110022795314972, 1.5086223124884641, 1.5870306698175578, 1.585772850479071, 1.5580587672929351, 1.658138025050553, 1.5504441590836415, 1.517452035099268, 1.5482724690809846, 1.6615792093798518, 1.6325909417265883, 1.6002067194248621, 1.608070470750905, 1.607855524079731, 1.6060206467429032]
train_accs [36.17081447963801, 53.832013574660635, 63.44739819004525, 68.80656108597285, 72.24264705882354, 76.76753393665159, 79.07239819004525, 80.99547511312217, 81.94287330316742, 83.61142533936652, 86.58088235294117, 85.88800904977376, 88.71606334841628, 89.94626696832579, 90.93608597285068, 91.03506787330316, 90.48359728506787, 91.57239819004525, 92.9581447963801, 93.18438914027149, 93.33993212669684, 93.4247737556561, 94.35803167420815, 94.0893665158371, 94.61255656108597, 95.46097285067873, 95.05090497737557, 95.39027149321267, 95.61651583710407, 95.58823529411765, 95.72963800904978, 96.12556561085972, 95.81447963800905, 96.25282805429865, 96.22454751131222, 96.47907239819004, 96.9881221719457, 96.70531674208145, 96.35180995475113, 96.40837104072398, 96.74773755656109, 96.28110859728507, 96.35180995475113, 97.08710407239819, 96.81843891402715, 96.70531674208145, 96.60633484162896, 96.875, 96.7618778280543, 97.00226244343891]
val_accs [34.62940461725395, 51.39732685297692, 48.724179829890645, 63.18347509113001, 60.99635479951397, 62.21142162818955, 70.23086269744836, 65.49210206561361, 54.07047387606318, 62.21142162818955, 53.58444714459295, 61.60388821385176, 74.1190765492102, 69.62332928311056, 68.16524908869988, 67.43620899149454, 65.73511543134872, 67.55771567436209, 72.05346294046173, 71.8104495747266, 69.74483596597813, 69.50182260024302, 71.08140947752126, 73.8760631834751, 74.36208991494532, 72.29647630619684, 74.24058323207777, 71.20291616038882, 71.5674362089915, 69.98784933171325, 72.05346294046173, 73.75455650060753, 73.0255164034022, 73.8760631834751, 74.1190765492102, 73.63304981773997, 75.33414337788578, 74.48359659781288, 73.75455650060753, 73.8760631834751, 73.14702308626974, 74.84811664641555, 74.96962332928311, 74.96962332928311, 74.24058323207777, 74.60510328068044, 74.1190765492102, 74.36208991494532, 74.48359659781288, 74.60510328068044]


