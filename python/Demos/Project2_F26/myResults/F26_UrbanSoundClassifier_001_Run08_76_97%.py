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
    fold=[1,2,3,4,5,6,8,9]
)

# Create dataset for fold 9 (validating)
# Create dataset for fold 1 (validating)
# Create dataset for fold 2 (validating)
# Create dataset for fold 3 (validating)
# Create dataset for fold 4 (validating)
# Create dataset for fold 5 (validating)
# Create dataset for fold 6 (validating)
# Create dataset for fold 7 (validating)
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
    fold=7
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
  Train Loss: 1.6989, Train Acc: 36.36%
  Val Loss: 1.2977, Val Acc: 49.88%
  Best Val Acc: 49.88%
Epoch [2/50]
  Train Loss: 1.2715, Train Acc: 54.29%
  Val Loss: 1.2696, Val Acc: 51.55%
  Best Val Acc: 51.55%
Epoch [3/50]
  Train Loss: 1.0456, Train Acc: 63.19%
  Val Loss: 1.2099, Val Acc: 51.43%
  Best Val Acc: 51.55%
Epoch [4/50]
  Train Loss: 0.9134, Train Acc: 68.39%
  Val Loss: 0.9673, Val Acc: 63.72%
  Best Val Acc: 63.72%
Epoch [5/50]
  Train Loss: 0.7930, Train Acc: 72.82%
  Val Loss: 2.2863, Val Acc: 44.15%
  Best Val Acc: 63.72%
Epoch [6/50]
  Train Loss: 0.7432, Train Acc: 74.98%
  Val Loss: 1.6897, Val Acc: 57.64%
  Best Val Acc: 63.72%
Epoch [7/50]
  Train Loss: 0.6517, Train Acc: 78.04%
  Val Loss: 2.3768, Val Acc: 42.96%
  Best Val Acc: 63.72%
Epoch [8/50]
  Train Loss: 0.6151, Train Acc: 79.81%
  Val Loss: 1.6388, Val Acc: 54.65%
  Best Val Acc: 63.72%
Epoch [9/50]
  Train Loss: 0.5485, Train Acc: 82.44%
  Val Loss: 1.1154, Val Acc: 60.98%
  Best Val Acc: 63.72%
Epoch [10/50]
  Train Loss: 0.5331, Train Acc: 82.71%
  Val Loss: 0.9193, Val Acc: 70.05%
  Best Val Acc: 70.05%
Epoch [11/50]
  Train Loss: 0.4840, Train Acc: 84.47%
  Val Loss: 1.1773, Val Acc: 68.85%
  Best Val Acc: 70.05%
Epoch [12/50]
  Train Loss: 0.4509, Train Acc: 85.52%
  Val Loss: 1.6590, Val Acc: 58.83%
  Best Val Acc: 70.05%
Epoch [13/50]
  Train Loss: 0.4138, Train Acc: 86.79%
  Val Loss: 0.9399, Val Acc: 71.12%
  Best Val Acc: 71.12%
Epoch [14/50]
  Train Loss: 0.3949, Train Acc: 87.59%
  Val Loss: 1.6530, Val Acc: 58.59%
  Best Val Acc: 71.12%
Epoch [15/50]
  Train Loss: 0.3764, Train Acc: 87.57%
  Val Loss: 1.0009, Val Acc: 68.74%
  Best Val Acc: 71.12%
Epoch [16/50]
  Train Loss: 0.3480, Train Acc: 88.66%
  Val Loss: 1.3735, Val Acc: 67.30%
  Best Val Acc: 71.12%
Epoch [17/50]
  Train Loss: 0.2752, Train Acc: 91.19%
  Val Loss: 0.8966, Val Acc: 74.46%
  Best Val Acc: 74.46%
Epoch [18/50]
  Train Loss: 0.2598, Train Acc: 91.97%
  Val Loss: 1.1328, Val Acc: 67.42%
  Best Val Acc: 74.46%
Epoch [19/50]
  Train Loss: 0.2371, Train Acc: 92.53%
  Val Loss: 1.0441, Val Acc: 74.46%
  Best Val Acc: 74.46%
Epoch [20/50]
  Train Loss: 0.2273, Train Acc: 92.60%
  Val Loss: 1.4744, Val Acc: 71.60%
  Best Val Acc: 74.46%
Epoch [21/50]
  Train Loss: 0.2088, Train Acc: 93.23%
  Val Loss: 1.0059, Val Acc: 73.75%
  Best Val Acc: 74.46%
Epoch [22/50]
  Train Loss: 0.2250, Train Acc: 92.90%
  Val Loss: 1.0389, Val Acc: 76.01%
  Best Val Acc: 76.01%
Epoch [23/50]
  Train Loss: 0.1965, Train Acc: 93.65%
  Val Loss: 1.5815, Val Acc: 72.67%
  Best Val Acc: 76.01%
Epoch [24/50]
  Train Loss: 0.1698, Train Acc: 94.79%
  Val Loss: 0.9724, Val Acc: 76.01%
  Best Val Acc: 76.01%
Epoch [25/50]
  Train Loss: 0.1570, Train Acc: 95.00%
  Val Loss: 1.2240, Val Acc: 69.45%
  Best Val Acc: 76.01%
Epoch [26/50]
  Train Loss: 0.1536, Train Acc: 95.32%
  Val Loss: 1.2720, Val Acc: 72.55%
  Best Val Acc: 76.01%
Epoch [27/50]
  Train Loss: 0.1345, Train Acc: 95.66%
  Val Loss: 1.1340, Val Acc: 75.89%
  Best Val Acc: 76.01%
Epoch [28/50]
  Train Loss: 0.1207, Train Acc: 96.07%
  Val Loss: 1.2057, Val Acc: 71.96%
  Best Val Acc: 76.01%
Epoch [29/50]
  Train Loss: 0.1282, Train Acc: 95.68%
  Val Loss: 1.4724, Val Acc: 75.30%
  Best Val Acc: 76.01%
Epoch [30/50]
  Train Loss: 0.1082, Train Acc: 96.51%
  Val Loss: 1.2211, Val Acc: 74.11%
  Best Val Acc: 76.01%
Epoch [31/50]
  Train Loss: 0.1128, Train Acc: 96.41%
  Val Loss: 1.2460, Val Acc: 68.38%
  Best Val Acc: 76.01%
Epoch [32/50]
  Train Loss: 0.1056, Train Acc: 96.67%
  Val Loss: 1.1886, Val Acc: 74.82%
  Best Val Acc: 76.01%
Epoch [33/50]
  Train Loss: 0.1006, Train Acc: 96.91%
  Val Loss: 1.1772, Val Acc: 76.85%
  Best Val Acc: 76.85%
Epoch [34/50]
  Train Loss: 0.1000, Train Acc: 96.70%
  Val Loss: 1.2714, Val Acc: 71.84%
  Best Val Acc: 76.85%
Epoch [35/50]
  Train Loss: 0.0941, Train Acc: 96.97%
  Val Loss: 1.2586, Val Acc: 74.70%
  Best Val Acc: 76.85%
Epoch [36/50]
  Train Loss: 0.0952, Train Acc: 97.10%
  Val Loss: 1.2155, Val Acc: 75.06%
  Best Val Acc: 76.85%
Epoch [37/50]
  Train Loss: 0.0913, Train Acc: 97.22%
  Val Loss: 1.3116, Val Acc: 76.25%
  Best Val Acc: 76.85%
Epoch [38/50]
  Train Loss: 0.0889, Train Acc: 97.18%
  Val Loss: 1.1906, Val Acc: 76.25%
  Best Val Acc: 76.85%
Epoch [39/50]
  Train Loss: 0.0865, Train Acc: 97.32%
  Val Loss: 1.2701, Val Acc: 74.70%
  Best Val Acc: 76.85%
Epoch [40/50]
  Train Loss: 0.0822, Train Acc: 97.41%
  Val Loss: 1.2594, Val Acc: 76.85%
  Best Val Acc: 76.85%
Epoch [41/50]
  Train Loss: 0.0819, Train Acc: 97.45%
  Val Loss: 1.1599, Val Acc: 76.49%
  Best Val Acc: 76.85%
Epoch [42/50]
  Train Loss: 0.0753, Train Acc: 97.59%
  Val Loss: 1.1045, Val Acc: 76.97%
  Best Val Acc: 76.97%
Epoch [43/50]
  Train Loss: 0.0849, Train Acc: 97.29%
  Val Loss: 1.1518, Val Acc: 75.06%
  Best Val Acc: 76.97%
Epoch [44/50]
  Train Loss: 0.0700, Train Acc: 97.78%
  Val Loss: 1.2439, Val Acc: 75.06%
  Best Val Acc: 76.97%
Epoch [45/50]
  Train Loss: 0.0766, Train Acc: 97.52%
  Val Loss: 1.2263, Val Acc: 74.46%
  Best Val Acc: 76.97%
Epoch [46/50]
  Train Loss: 0.0801, Train Acc: 97.58%
  Val Loss: 1.2862, Val Acc: 74.82%
  Best Val Acc: 76.97%
Epoch [47/50]
  Train Loss: 0.0834, Train Acc: 97.44%
  Val Loss: 1.2532, Val Acc: 75.18%
  Best Val Acc: 76.97%
Epoch [48/50]
  Train Loss: 0.0723, Train Acc: 97.86%
  Val Loss: 1.2392, Val Acc: 74.82%
  Best Val Acc: 76.97%
Epoch [49/50]
  Train Loss: 0.0671, Train Acc: 97.73%
  Val Loss: 1.2659, Val Acc: 74.82%
  Best Val Acc: 76.97%
Epoch [50/50]
  Train Loss: 0.0739, Train Acc: 97.79%
  Val Loss: 1.1515, Val Acc: 76.01%
  Best Val Acc: 76.97%

print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.698948332626895, 1.2715327416070445, 1.0456242820256436, 0.9134008164319517, 0.7929691792343536, 0.7432111749821658, 0.6517252303086795, 0.6151425951746254, 0.5485188971817224, 0.5331475146755373, 0.4840174797433534, 0.45094913867938574, 0.41381151613471734, 0.39489471838215356, 0.3764324222282587, 0.34803966842423195, 0.2752169429311925, 0.25978446999623767, 0.2370724707707021, 0.2272651411458108, 0.2087736157489713, 0.2249733673417056, 0.19646640600661885, 0.16975932854029657, 0.15702698405039797, 0.15360644288841482, 0.13454017269833865, 0.12067143610210845, 0.12818263643063033, 0.1082414234777685, 0.11280954010548634, 0.10560432907059047, 0.1006178506860737, 0.09998204131775043, 0.0941378644022804, 0.09517419752264522, 0.091311683924658, 0.0889030737629607, 0.08652737946565604, 0.08224328671796964, 0.08194111690253895, 0.07529118340631011, 0.084916579646661, 0.0700150919020412, 0.07659412468298933, 0.08008869567820676, 0.0833632167917571, 0.07226907433014852, 0.06707609864899981, 0.0738988626280555]
val_losses [1.2976718302126284, 1.2696045107311673, 1.20986807346344, 0.9672773193430018, 2.2863192370644323, 1.6896540765409116, 2.3767774877724825, 1.6388085396201522, 1.1154434625749234, 0.9193232285755651, 1.1773293807550713, 1.6590474794308345, 0.939887210726738, 1.6530469137209434, 1.0009232166188735, 1.3734681099929191, 0.8965625953343179, 1.132813231812583, 1.0441186639169853, 1.4743953322370846, 1.0058654497067134, 1.038863223735933, 1.5815337209237947, 0.9723997078835964, 1.2240460332896974, 1.2719747752503112, 1.1339595662774864, 1.205656496187051, 1.4723908370705667, 1.2210997573479458, 1.246028349355415, 1.1886060846348603, 1.177189821170436, 1.2713708990701922, 1.2585603567185226, 1.2155449357297685, 1.311601475984962, 1.1905531419648065, 1.2700606691823513, 1.2594458413896736, 1.1598935401136126, 1.104546338595726, 1.1517805288787242, 1.2438922843171492, 1.2263039518492642, 1.286202685493562, 1.253150400740129, 1.2391593023720715, 1.2659205314185884, 1.1515140213348247]
train_accs [36.36105994048462, 54.28652401870483, 63.18548958480941, 68.38599971659346, 72.82131217231118, 74.97520192716452, 78.03599263142979, 79.80728354824997, 82.44296443247839, 82.71220065183506, 84.46932124132067, 85.51792546407822, 86.79325492418874, 87.58679325492419, 87.57262292758963, 88.66373813235086, 91.18605639790279, 91.96542440130366, 92.53223749468613, 92.60308913135893, 93.22658353407964, 92.90066600538472, 93.65169335411647, 94.78531954088139, 94.99787445089981, 95.32379197959473, 95.6638798356242, 96.07481932832648, 95.67805016295877, 96.51409947569789, 96.41490718435595, 96.66997307637807, 96.9108686410656, 96.6983137310472, 96.96754995040385, 97.09508289641491, 97.22261584242597, 97.18010486042228, 97.32180813376789, 97.40683009777526, 97.44934107977895, 97.59104435312456, 97.29346747909877, 97.77525860847386, 97.52019271645175, 97.57687402578999, 97.43517075244438, 97.86028057248123, 97.73274762647017, 97.78942893580842]
val_accs [49.88066825775656, 51.55131264916468, 51.43198090692124, 63.72315035799522, 44.1527446300716, 57.637231503579955, 42.95942720763723, 54.653937947494036, 60.97852028639618, 70.04773269689737, 68.85441527446301, 58.83054892601432, 71.1217183770883, 58.591885441527445, 68.73508353221958, 67.30310262529832, 74.46300715990454, 67.42243436754177, 74.46300715990454, 71.59904534606206, 73.74701670644392, 76.0143198090692, 72.67303102625299, 76.0143198090692, 69.4510739856802, 72.55369928400955, 75.89498806682577, 71.95704057279237, 75.29832935560859, 74.10501193317423, 68.37708830548927, 74.82100238663485, 76.84964200477327, 71.83770883054892, 74.70167064439141, 75.05966587112172, 76.25298329355608, 76.25298329355608, 74.70167064439141, 76.84964200477327, 76.49164677804296, 76.9689737470167, 75.05966587112172, 75.05966587112172, 74.46300715990454, 74.82100238663485, 75.17899761336515, 74.82100238663485, 74.82100238663485, 76.0143198090692]



