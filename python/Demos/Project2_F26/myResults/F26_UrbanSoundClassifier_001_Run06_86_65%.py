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
    fold=[1,2,3,4,6,7,8,9]
)

# Create dataset for fold 9 (validating)
# Create dataset for fold 1 (validating)
# Create dataset for fold 2 (validating)
# Create dataset for fold 3 (validating)
# Create dataset for fold 4 (validating)
# Create dataset for fold 5 (validating)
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
    fold=5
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
  Train Loss: 1.6348, Train Acc: 39.70%
  Val Loss: 2.0074, Val Acc: 33.65%
  Best Val Acc: 33.65%
Epoch [2/50]
  Train Loss: 1.2139, Train Acc: 56.47%
  Val Loss: 1.3874, Val Acc: 44.44%
  Best Val Acc: 44.44%
Epoch [3/50]
  Train Loss: 1.0395, Train Acc: 63.73%
  Val Loss: 0.9192, Val Acc: 59.83%
  Best Val Acc: 59.83%
Epoch [4/50]
  Train Loss: 0.9138, Train Acc: 68.79%
  Val Loss: 1.1488, Val Acc: 58.44%
  Best Val Acc: 59.83%
Epoch [5/50]
  Train Loss: 0.8096, Train Acc: 72.05%
  Val Loss: 1.3302, Val Acc: 51.82%
  Best Val Acc: 59.83%
Epoch [6/50]
  Train Loss: 0.7297, Train Acc: 76.19%
  Val Loss: 1.0093, Val Acc: 66.77%
  Best Val Acc: 66.77%
Epoch [7/50]
  Train Loss: 0.6542, Train Acc: 78.47%
  Val Loss: 1.1135, Val Acc: 58.23%
  Best Val Acc: 66.77%
Epoch [8/50]
  Train Loss: 0.6055, Train Acc: 80.21%
  Val Loss: 0.9050, Val Acc: 68.16%
  Best Val Acc: 68.16%
Epoch [9/50]
  Train Loss: 0.5665, Train Acc: 81.76%
  Val Loss: 1.1637, Val Acc: 61.75%
  Best Val Acc: 68.16%
Epoch [10/50]
  Train Loss: 0.5162, Train Acc: 83.36%
  Val Loss: 1.0364, Val Acc: 63.57%
  Best Val Acc: 68.16%
Epoch [11/50]
  Train Loss: 0.4590, Train Acc: 84.74%
  Val Loss: 0.7315, Val Acc: 76.39%
  Best Val Acc: 76.39%
Epoch [12/50]
  Train Loss: 0.4328, Train Acc: 86.15%
  Val Loss: 0.9371, Val Acc: 70.94%
  Best Val Acc: 76.39%
Epoch [13/50]
  Train Loss: 0.4192, Train Acc: 86.36%
  Val Loss: 1.6082, Val Acc: 61.97%
  Best Val Acc: 76.39%
Epoch [14/50]
  Train Loss: 0.3847, Train Acc: 87.66%
  Val Loss: 1.2035, Val Acc: 67.52%
  Best Val Acc: 76.39%
Epoch [15/50]
  Train Loss: 0.3796, Train Acc: 87.46%
  Val Loss: 1.0077, Val Acc: 72.54%
  Best Val Acc: 76.39%
Epoch [16/50]
  Train Loss: 0.3196, Train Acc: 89.64%
  Val Loss: 1.5776, Val Acc: 60.47%
  Best Val Acc: 76.39%
Epoch [17/50]
  Train Loss: 0.3376, Train Acc: 88.73%
  Val Loss: 0.9900, Val Acc: 73.08%
  Best Val Acc: 76.39%
Epoch [18/50]
  Train Loss: 0.2623, Train Acc: 91.64%
  Val Loss: 0.4980, Val Acc: 83.76%
  Best Val Acc: 83.76%
Epoch [19/50]
  Train Loss: 0.2353, Train Acc: 92.76%
  Val Loss: 0.7651, Val Acc: 78.85%
  Best Val Acc: 83.76%
Epoch [20/50]
  Train Loss: 0.2151, Train Acc: 92.99%
  Val Loss: 0.8170, Val Acc: 80.02%
  Best Val Acc: 83.76%
Epoch [21/50]
  Train Loss: 0.2017, Train Acc: 93.48%
  Val Loss: 0.9277, Val Acc: 76.82%
  Best Val Acc: 83.76%
Epoch [22/50]
  Train Loss: 0.1947, Train Acc: 93.36%
  Val Loss: 0.8244, Val Acc: 76.18%
  Best Val Acc: 83.76%
Epoch [23/50]
  Train Loss: 0.2101, Train Acc: 93.27%
  Val Loss: 0.6905, Val Acc: 81.62%
  Best Val Acc: 83.76%
Epoch [24/50]
  Train Loss: 0.1994, Train Acc: 93.42%
  Val Loss: 1.0049, Val Acc: 73.29%
  Best Val Acc: 83.76%
Epoch [25/50]
  Train Loss: 0.1583, Train Acc: 95.04%
  Val Loss: 0.6156, Val Acc: 84.72%
  Best Val Acc: 84.72%
Epoch [26/50]
  Train Loss: 0.1383, Train Acc: 95.57%
  Val Loss: 0.5717, Val Acc: 86.65%
  Best Val Acc: 86.65%
Epoch [27/50]
  Train Loss: 0.1506, Train Acc: 95.47%
  Val Loss: 0.5736, Val Acc: 83.44%
  Best Val Acc: 86.65%
Epoch [28/50]
  Train Loss: 0.1265, Train Acc: 95.88%
  Val Loss: 0.8026, Val Acc: 78.42%
  Best Val Acc: 86.65%
Epoch [29/50]
  Train Loss: 0.1391, Train Acc: 95.78%
  Val Loss: 0.6335, Val Acc: 84.51%
  Best Val Acc: 86.65%
Epoch [30/50]
  Train Loss: 0.1169, Train Acc: 96.09%
  Val Loss: 0.6368, Val Acc: 82.69%
  Best Val Acc: 86.65%
Epoch [31/50]
  Train Loss: 0.1037, Train Acc: 96.75%
  Val Loss: 0.6726, Val Acc: 81.09%
  Best Val Acc: 86.65%
Epoch [32/50]
  Train Loss: 0.1079, Train Acc: 96.65%
  Val Loss: 0.5277, Val Acc: 85.68%
  Best Val Acc: 86.65%
Epoch [33/50]
  Train Loss: 0.1033, Train Acc: 96.84%
  Val Loss: 0.6356, Val Acc: 83.12%
  Best Val Acc: 86.65%
Epoch [34/50]
  Train Loss: 0.0876, Train Acc: 97.36%
  Val Loss: 0.6217, Val Acc: 84.62%
  Best Val Acc: 86.65%
Epoch [35/50]
  Train Loss: 0.1014, Train Acc: 96.64%
  Val Loss: 0.6861, Val Acc: 86.00%
  Best Val Acc: 86.65%
Epoch [36/50]
  Train Loss: 0.0964, Train Acc: 97.15%
  Val Loss: 0.6646, Val Acc: 83.44%
  Best Val Acc: 86.65%
Epoch [37/50]
  Train Loss: 0.0828, Train Acc: 97.40%
  Val Loss: 0.6344, Val Acc: 83.97%
  Best Val Acc: 86.65%
Epoch [38/50]
  Train Loss: 0.0815, Train Acc: 97.51%
  Val Loss: 0.6169, Val Acc: 85.15%
  Best Val Acc: 86.65%
Epoch [39/50]
  Train Loss: 0.0876, Train Acc: 97.37%
  Val Loss: 0.5943, Val Acc: 86.11%
  Best Val Acc: 86.65%
Epoch [40/50]
  Train Loss: 0.0847, Train Acc: 97.40%
  Val Loss: 0.6382, Val Acc: 84.19%
  Best Val Acc: 86.65%
Epoch [41/50]
  Train Loss: 0.0822, Train Acc: 97.30%
  Val Loss: 0.6967, Val Acc: 83.23%
  Best Val Acc: 86.65%
Epoch [42/50]
  Train Loss: 0.0730, Train Acc: 97.90%
  Val Loss: 0.6795, Val Acc: 83.65%
  Best Val Acc: 86.65%
Epoch [43/50]
  Train Loss: 0.0735, Train Acc: 97.82%
  Val Loss: 0.6292, Val Acc: 84.72%
  Best Val Acc: 86.65%
Epoch [44/50]
  Train Loss: 0.0727, Train Acc: 97.86%
  Val Loss: 0.6446, Val Acc: 84.72%
  Best Val Acc: 86.65%
Epoch [45/50]
  Train Loss: 0.0725, Train Acc: 97.87%
  Val Loss: 0.6332, Val Acc: 85.26%
  Best Val Acc: 86.65%
Epoch [46/50]
  Train Loss: 0.0741, Train Acc: 97.83%
  Val Loss: 0.5969, Val Acc: 85.47%
  Best Val Acc: 86.65%
Epoch [47/50]
  Train Loss: 0.0699, Train Acc: 97.90%
  Val Loss: 0.6365, Val Acc: 85.15%
  Best Val Acc: 86.65%
Epoch [48/50]
  Train Loss: 0.0668, Train Acc: 98.03%
  Val Loss: 0.6638, Val Acc: 84.62%
  Best Val Acc: 86.65%
Epoch [49/50]
  Train Loss: 0.0697, Train Acc: 97.90%
  Val Loss: 0.6459, Val Acc: 85.15%
  Best Val Acc: 86.65%
Epoch [50/50]
  Train Loss: 0.0623, Train Acc: 97.90%
  Val Loss: 0.6642, Val Acc: 84.29%
  Best Val Acc: 86.65%
  
print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.6347576647723487, 1.2138792563469039, 1.0395073464157385, 0.9137878346880641, 0.8096274635113707, 0.7297092987856734, 0.6541820957299767, 0.6054657882233279, 0.5665003873339487, 0.5162156344553747, 0.4590119681227098, 0.4328451824434307, 0.4191927243741827, 0.38467230962230525, 0.37957619619342164, 0.31963242041886947, 0.33762930921458323, 0.26231865533584847, 0.2353230542631461, 0.2151233072161948, 0.2016538372605082, 0.1946820577717634, 0.21008546424841662, 0.19937184249657555, 0.1582745724024439, 0.13834137562662363, 0.1505897289159101, 0.12651858506553354, 0.13910962675843352, 0.11688054636667627, 0.10369901493225896, 0.10792690826528663, 0.10332213901410546, 0.08762029114546716, 0.10144738700890213, 0.09640794035064382, 0.08283667015381704, 0.0815277349870276, 0.08755198354542323, 0.08468584199179682, 0.08223747604295885, 0.07300220517262201, 0.07352183433890411, 0.0727381340223749, 0.07254970260391679, 0.07406458106968518, 0.06991481563982067, 0.06680732146717198, 0.06969449202286575, 0.062318268142332996]
val_losses [2.007367958625158, 1.3874376565217972, 0.9192235847314199, 1.1488353868325551, 1.3302375346422195, 1.0093036241208513, 1.1135356989999612, 0.9050078004676227, 1.1637059199934205, 1.0364471470316252, 0.731509684532648, 0.9371166486370688, 1.6082298677414655, 1.2035085055783081, 1.0076625168090687, 1.577621384585897, 0.9900346224758929, 0.4980087485324475, 0.7650963343059023, 0.8169828985429679, 0.9276594540502022, 0.8244441495044157, 0.6905084095548469, 1.0048802967493733, 0.6156265944087257, 0.5717484436618785, 0.5735685712657869, 0.8026100716252889, 0.6335450588027015, 0.6367596980320135, 0.6726440298681458, 0.5277244216655769, 0.6356215531743753, 0.6216594284142047, 0.6861439585220068, 0.6645720836238372, 0.6343537898074525, 0.6169184974317129, 0.5942824387806468, 0.6382326251701064, 0.6967013260233216, 0.6794536177127156, 0.629173412185628, 0.6445528813928831, 0.6332415955296408, 0.5968609552558822, 0.6365063613591094, 0.663817967249391, 0.645924099823848, 0.6642488423899825]
train_accs [39.703980456962206, 56.473631268860466, 63.73042103750539, 68.78861905446185, 72.05058198016957, 76.18910763040667, 78.47391866647507, 80.21267423480386, 81.76462135364277, 83.35967811467165, 84.73918666475068, 86.1474349762897, 86.36298318723955, 87.65627245293864, 87.45509412271878, 89.63931599367726, 88.73401350768789, 91.63672941514585, 92.75758011208507, 92.98749820376491, 93.47607414858457, 93.36111510274465, 93.27489581836471, 93.41859462566461, 95.04239114815347, 95.5740767351631, 95.47348757005317, 95.87584423049289, 95.77525506538296, 96.09139244144274, 96.75240695502227, 96.65181778991234, 96.83862623940222, 97.35594194568185, 96.63744790918236, 97.15476361546199, 97.39905158787182, 97.51401063371173, 97.37031182641184, 97.39905158787182, 97.29846242276189, 97.90199741342147, 97.81577812904153, 97.8588877712315, 97.8732576519615, 97.83014800977152, 97.90199741342147, 98.03132633999138, 97.90199741342147, 97.90199741342147]
val_accs [33.65384615384615, 44.44444444444444, 59.82905982905983, 58.44017094017094, 51.81623931623932, 66.77350427350427, 58.22649572649573, 68.16239316239316, 61.75213675213675, 63.56837606837607, 76.38888888888889, 70.94017094017094, 61.965811965811966, 67.52136752136752, 72.54273504273505, 60.47008547008547, 73.07692307692308, 83.76068376068376, 78.84615384615384, 80.02136752136752, 76.81623931623932, 76.17521367521367, 81.62393162393163, 73.2905982905983, 84.72222222222223, 86.64529914529915, 83.44017094017094, 78.41880341880342, 84.50854700854701, 82.6923076923077, 81.08974358974359, 85.68376068376068, 83.11965811965813, 84.61538461538461, 86.0042735042735, 83.44017094017094, 83.97435897435898, 85.14957264957265, 86.11111111111111, 84.1880341880342, 83.22649572649573, 83.65384615384616, 84.72222222222223, 84.72222222222223, 85.25641025641026, 85.47008547008546, 85.14957264957265, 84.61538461538461, 85.14957264957265, 84.2948717948718]


