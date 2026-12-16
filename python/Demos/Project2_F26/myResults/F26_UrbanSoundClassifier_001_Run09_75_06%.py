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
# Create dataset for folds 1,2,3,4,5,6,8,9 (training)
# Create dataset for folds 1,2,3,4,5,6,7,9 (training)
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
    # fold=[1,2,3,4,5,7,8,9]
    # fold=[1,2,3,4,5,6,8,9]
    fold=[1,2,3,4,5,6,7,9]
)

# Create dataset for fold 9 (validating)
# Create dataset for fold 1 (validating)
# Create dataset for fold 2 (validating)
# Create dataset for fold 3 (validating)
# Create dataset for fold 4 (validating)
# Create dataset for fold 5 (validating)
# Create dataset for fold 6 (validating)
# Create dataset for fold 7 (validating)
# Create dataset for fold 8 (validating)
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
    # fold=6
    # fold=7
    fold=8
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
  Train Loss: 1.6857, Train Acc: 36.82%
  Val Loss: 1.8430, Val Acc: 41.07%
  Best Val Acc: 41.07%
Epoch [2/50]
  Train Loss: 1.2344, Train Acc: 54.87%
  Val Loss: 2.1810, Val Acc: 44.04%
  Best Val Acc: 44.04%
Epoch [3/50]
  Train Loss: 1.0412, Train Acc: 63.28%
  Val Loss: 1.8242, Val Acc: 58.19%
  Best Val Acc: 58.19%
Epoch [4/50]
  Train Loss: 0.9424, Train Acc: 66.99%
  Val Loss: 1.9607, Val Acc: 49.38%
  Best Val Acc: 58.19%
Epoch [5/50]
  Train Loss: 0.8264, Train Acc: 71.89%
  Val Loss: 1.6617, Val Acc: 54.59%
  Best Val Acc: 58.19%
Epoch [6/50]
  Train Loss: 0.7544, Train Acc: 74.37%
  Val Loss: 1.4457, Val Acc: 67.74%
  Best Val Acc: 67.74%
Epoch [7/50]
  Train Loss: 0.6993, Train Acc: 76.63%
  Val Loss: 1.4922, Val Acc: 59.43%
  Best Val Acc: 67.74%
Epoch [8/50]
  Train Loss: 0.6321, Train Acc: 78.94%
  Val Loss: 1.3555, Val Acc: 62.28%
  Best Val Acc: 67.74%
Epoch [9/50]
  Train Loss: 0.5469, Train Acc: 81.52%
  Val Loss: 1.7327, Val Acc: 54.71%
  Best Val Acc: 67.74%
Epoch [10/50]
  Train Loss: 0.5129, Train Acc: 82.96%
  Val Loss: 1.4376, Val Acc: 67.25%
  Best Val Acc: 67.74%
Epoch [11/50]
  Train Loss: 0.4783, Train Acc: 84.67%
  Val Loss: 1.9121, Val Acc: 62.16%
  Best Val Acc: 67.74%
Epoch [12/50]
  Train Loss: 0.4492, Train Acc: 85.36%
  Val Loss: 1.4123, Val Acc: 68.61%
  Best Val Acc: 68.61%
Epoch [13/50]
  Train Loss: 0.4139, Train Acc: 86.32%
  Val Loss: 2.4680, Val Acc: 50.87%
  Best Val Acc: 68.61%
Epoch [14/50]
  Train Loss: 0.4115, Train Acc: 86.46%
  Val Loss: 1.3750, Val Acc: 70.60%
  Best Val Acc: 70.60%
Epoch [15/50]
  Train Loss: 0.3092, Train Acc: 89.90%
  Val Loss: 1.4146, Val Acc: 68.36%
  Best Val Acc: 70.60%
Epoch [16/50]
  Train Loss: 0.2942, Train Acc: 90.84%
  Val Loss: 1.2664, Val Acc: 71.96%
  Best Val Acc: 71.96%
Epoch [17/50]
  Train Loss: 0.2682, Train Acc: 91.51%
  Val Loss: 1.8190, Val Acc: 67.25%
  Best Val Acc: 71.96%
Epoch [18/50]
  Train Loss: 0.2641, Train Acc: 91.40%
  Val Loss: 1.9041, Val Acc: 63.40%
  Best Val Acc: 71.96%
Epoch [19/50]
  Train Loss: 0.2430, Train Acc: 91.99%
  Val Loss: 1.6692, Val Acc: 66.63%
  Best Val Acc: 71.96%
Epoch [20/50]
  Train Loss: 0.2406, Train Acc: 92.20%
  Val Loss: 1.6517, Val Acc: 69.11%
  Best Val Acc: 71.96%
Epoch [21/50]
  Train Loss: 0.2414, Train Acc: 92.00%
  Val Loss: 1.6651, Val Acc: 69.98%
  Best Val Acc: 71.96%
Epoch [22/50]
  Train Loss: 0.2396, Train Acc: 92.55%
  Val Loss: 1.8265, Val Acc: 68.11%
  Best Val Acc: 71.96%
Epoch [23/50]
  Train Loss: 0.1790, Train Acc: 94.27%
  Val Loss: 1.7145, Val Acc: 70.10%
  Best Val Acc: 71.96%
Epoch [24/50]
  Train Loss: 0.1733, Train Acc: 94.53%
  Val Loss: 2.1841, Val Acc: 65.63%
  Best Val Acc: 71.96%
Epoch [25/50]
  Train Loss: 0.1809, Train Acc: 94.36%
  Val Loss: 2.0046, Val Acc: 69.48%
  Best Val Acc: 71.96%
Epoch [26/50]
  Train Loss: 0.1647, Train Acc: 95.01%
  Val Loss: 2.0771, Val Acc: 71.84%
  Best Val Acc: 71.96%
Epoch [27/50]
  Train Loss: 0.1470, Train Acc: 95.18%
  Val Loss: 1.7935, Val Acc: 75.06%
  Best Val Acc: 75.06%
Epoch [28/50]
  Train Loss: 0.1505, Train Acc: 94.94%
  Val Loss: 1.9623, Val Acc: 74.19%
  Best Val Acc: 75.06%
Epoch [29/50]
  Train Loss: 0.1379, Train Acc: 95.85%
  Val Loss: 1.9922, Val Acc: 71.59%
  Best Val Acc: 75.06%
Epoch [30/50]
  Train Loss: 0.1311, Train Acc: 95.94%
  Val Loss: 1.7781, Val Acc: 73.45%
  Best Val Acc: 75.06%
Epoch [31/50]
  Train Loss: 0.1110, Train Acc: 96.43%
  Val Loss: 1.9136, Val Acc: 72.58%
  Best Val Acc: 75.06%
Epoch [32/50]
  Train Loss: 0.1164, Train Acc: 95.97%
  Val Loss: 1.7557, Val Acc: 70.35%
  Best Val Acc: 75.06%
Epoch [33/50]
  Train Loss: 0.1172, Train Acc: 96.32%
  Val Loss: 1.9183, Val Acc: 69.85%
  Best Val Acc: 75.06%
Epoch [34/50]
  Train Loss: 0.1162, Train Acc: 96.50%
  Val Loss: 2.0140, Val Acc: 69.23%
  Best Val Acc: 75.06%
Epoch [35/50]
  Train Loss: 0.1106, Train Acc: 96.64%
  Val Loss: 1.8759, Val Acc: 71.09%
  Best Val Acc: 75.06%
Epoch [36/50]
  Train Loss: 0.0983, Train Acc: 96.92%
  Val Loss: 1.8085, Val Acc: 73.70%
  Best Val Acc: 75.06%
Epoch [37/50]
  Train Loss: 0.1032, Train Acc: 96.61%
  Val Loss: 1.9818, Val Acc: 70.35%
  Best Val Acc: 75.06%
Epoch [38/50]
  Train Loss: 0.0968, Train Acc: 96.97%
  Val Loss: 1.6802, Val Acc: 75.06%
  Best Val Acc: 75.06%
Epoch [39/50]
  Train Loss: 0.1025, Train Acc: 96.88%
  Val Loss: 1.8669, Val Acc: 70.47%
  Best Val Acc: 75.06%
Epoch [40/50]
  Train Loss: 0.0996, Train Acc: 96.70%
  Val Loss: 1.8449, Val Acc: 70.47%
  Best Val Acc: 75.06%
Epoch [41/50]
  Train Loss: 0.0883, Train Acc: 97.18%
  Val Loss: 1.9029, Val Acc: 71.22%
  Best Val Acc: 75.06%
Epoch [42/50]
  Train Loss: 0.0909, Train Acc: 97.40%
  Val Loss: 1.8621, Val Acc: 72.21%
  Best Val Acc: 75.06%
Epoch [43/50]
  Train Loss: 0.0954, Train Acc: 96.91%
  Val Loss: 1.9572, Val Acc: 71.46%
  Best Val Acc: 75.06%
Epoch [44/50]
  Train Loss: 0.0914, Train Acc: 97.00%
  Val Loss: 1.8928, Val Acc: 72.95%
  Best Val Acc: 75.06%
Epoch [45/50]
  Train Loss: 0.0914, Train Acc: 97.32%
  Val Loss: 1.8437, Val Acc: 71.96%
  Best Val Acc: 75.06%
Epoch [46/50]
  Train Loss: 0.0896, Train Acc: 97.47%
  Val Loss: 1.9352, Val Acc: 71.34%
  Best Val Acc: 75.06%
Epoch [47/50]
  Train Loss: 0.0868, Train Acc: 97.28%
  Val Loss: 1.8863, Val Acc: 72.08%
  Best Val Acc: 75.06%
Epoch [48/50]
  Train Loss: 0.0807, Train Acc: 97.42%
  Val Loss: 1.9298, Val Acc: 72.21%
  Best Val Acc: 75.06%
Epoch [49/50]
  Train Loss: 0.0895, Train Acc: 97.04%
  Val Loss: 1.7856, Val Acc: 71.46%
  Best Val Acc: 75.06%
Epoch [50/50]
  Train Loss: 0.0815, Train Acc: 97.36%
  Val Loss: 1.8758, Val Acc: 71.59%
  Best Val Acc: 75.06%

print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.685703104143744, 1.2344489068061382, 1.041180932575518, 0.9423843598043596, 0.8264427562286188, 0.7543927964058008, 0.6993292686907021, 0.6321250506349512, 0.5468869456299791, 0.5129026081916448, 0.47825811192527545, 0.4492102830528139, 0.41385382246058267, 0.4114801930683153, 0.30924521946255956, 0.2942498058483407, 0.26821611014505226, 0.26405569494844555, 0.24298504877600585, 0.2405817021724877, 0.2413760581901213, 0.23964330258670155, 0.1789641694442646, 0.17331916593887783, 0.18088347476546293, 0.1647049119058359, 0.14697424276639615, 0.15054753648436014, 0.13787181835688717, 0.13110941183661018, 0.11101343944618428, 0.11642339639365673, 0.11721959606920546, 0.11618702909447723, 0.11060252233181854, 0.09826494249523626, 0.10316288025277826, 0.09679751586471055, 0.10253838015728639, 0.09964013251954236, 0.08832587182379185, 0.09086638665338559, 0.09543964143439725, 0.09144875573136986, 0.09141970029402827, 0.08963779407041567, 0.08681252314541321, 0.08074435435847992, 0.08954268918574057, 0.08154075281476383]
val_losses [1.8429563549848704, 2.1810067685750814, 1.8242327639689813, 1.9607163484279926, 1.6616776138544083, 1.4457239222068052, 1.4922148860417879, 1.3554628689128618, 1.7327041433980832, 1.437645408969659, 1.912140929355071, 1.412318171503452, 2.4680112454180536, 1.374964191363408, 1.4146245241595001, 1.2663613135138383, 1.8190428307279944, 1.904137515104734, 1.6692306755397182, 1.6517326592539365, 1.6650628965491285, 1.8264870347025304, 1.7144693060993001, 2.184125180535305, 2.0046106468563756, 2.0770660845132976, 1.7934736523490686, 1.9623220229091554, 1.9921695856520762, 1.7781414021737874, 1.9135783949078848, 1.7556607132920852, 1.918344348615322, 2.01396910711908, 1.875949470541225, 1.8084715460785306, 1.9817778071782624, 1.6802412101712365, 1.8669313401736032, 1.8448553604002182, 1.902926499919536, 1.862129256559106, 1.9572063714373285, 1.8928322082636162, 1.84373881886355, 1.935186736840898, 1.8862562605287307, 1.9297682964959397, 1.785577908050842, 1.8757807853667496]
train_accs [36.817604739737625, 54.87374806037523, 63.281139794047114, 66.99111299195937, 71.88602059528847, 74.36874030187614, 76.62575821695584, 78.93920157991253, 81.52066582028495, 82.95951474114825, 84.66638453942728, 85.35759627592044, 86.31682888982931, 86.4578925095218, 89.89984483001834, 90.84497108195796, 91.50797009451263, 91.39511919875864, 91.98758640146706, 92.19918183100579, 92.00169276343631, 92.55184088023698, 94.27281704048526, 94.52673155593172, 94.35745521230075, 95.00634786288616, 95.17562420651714, 94.93581605303991, 95.85272958104105, 95.93736775285655, 96.43109042178023, 95.96558047679504, 96.31823952602623, 96.50162223162647, 96.64268585131894, 96.9248130907039, 96.61447312738045, 96.96713217661166, 96.88249400479616, 96.69911129919593, 97.17872760615037, 97.40442939765835, 96.91070672873465, 96.99534490055015, 97.31979122584285, 97.47496120750458, 97.27747213993511, 97.41853575962759, 97.03766398645789, 97.3621103117506]
val_accs [41.06699751861042, 44.044665012406945, 58.188585607940446, 49.37965260545906, 54.59057071960298, 67.74193548387096, 59.42928039702233, 62.28287841191067, 54.71464019851117, 67.24565756823822, 62.15880893300248, 68.61042183622828, 50.86848635235732, 70.59553349875931, 68.3622828784119, 71.96029776674938, 67.24565756823822, 63.39950372208437, 66.62531017369727, 69.10669975186104, 69.97518610421837, 68.11414392059554, 70.09925558312655, 65.63275434243177, 69.4789081885856, 71.8362282878412, 75.06203473945409, 74.19354838709677, 71.58808933002481, 73.44913151364764, 72.58064516129032, 70.34739454094293, 69.85111662531017, 69.23076923076923, 71.09181141439205, 73.69727047146402, 70.34739454094293, 75.06203473945409, 70.47146401985111, 70.47146401985111, 71.21588089330025, 72.20843672456576, 71.46401985111663, 72.95285359801488, 71.96029776674938, 71.33995037220843, 72.08436724565757, 72.20843672456576, 71.46401985111663, 71.58808933002481]
