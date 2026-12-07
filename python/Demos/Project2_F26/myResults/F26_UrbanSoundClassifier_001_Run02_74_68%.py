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
train_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    # fold=[1,2,3,4,5,6,7,8]
    fold=[2,3,4,5,6,7,8,9]
)

# Create dataset for fold 9 (validating)
# Create dataset for fold 1 (validating)
val_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    # fold=9
    fold=1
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
  Train Loss: 1.6746, Train Acc: 38.32%
  Val Loss: 1.6151, Val Acc: 44.22%
  Best Val Acc: 44.22%
Epoch [2/50]
  Train Loss: 1.2487, Train Acc: 55.34%
  Val Loss: 1.5904, Val Acc: 55.33%
  Best Val Acc: 55.33%
Epoch [3/50]
  Train Loss: 1.0686, Train Acc: 62.45%
  Val Loss: 1.3912, Val Acc: 51.09%
  Best Val Acc: 55.33%
Epoch [4/50]
  Train Loss: 0.9258, Train Acc: 67.93%
  Val Loss: 1.3399, Val Acc: 53.72%
  Best Val Acc: 55.33%
Epoch [5/50]
  Train Loss: 0.8227, Train Acc: 71.99%
  Val Loss: 1.0459, Val Acc: 66.44%
  Best Val Acc: 66.44%
Epoch [6/50]
  Train Loss: 0.7427, Train Acc: 75.41%
  Val Loss: 1.2392, Val Acc: 67.70%
  Best Val Acc: 67.70%
Epoch [7/50]
  Train Loss: 0.7140, Train Acc: 76.26%
  Val Loss: 1.8011, Val Acc: 50.74%
  Best Val Acc: 67.70%
Epoch [8/50]
  Train Loss: 0.6462, Train Acc: 78.03%
  Val Loss: 0.8740, Val Acc: 70.90%
  Best Val Acc: 70.90%
Epoch [9/50]
  Train Loss: 0.5926, Train Acc: 80.93%
  Val Loss: 1.4457, Val Acc: 55.33%
  Best Val Acc: 70.90%
Epoch [10/50]
  Train Loss: 0.5537, Train Acc: 81.44%
  Val Loss: 1.3054, Val Acc: 58.88%
  Best Val Acc: 70.90%
Epoch [11/50]
  Train Loss: 0.4916, Train Acc: 84.04%
  Val Loss: 1.7835, Val Acc: 54.64%
  Best Val Acc: 70.90%
Epoch [12/50]
  Train Loss: 0.4555, Train Acc: 85.35%
  Val Loss: 1.3250, Val Acc: 65.86%
  Best Val Acc: 70.90%
Epoch [13/50]
  Train Loss: 0.4493, Train Acc: 85.42%
  Val Loss: 1.2303, Val Acc: 66.44%
  Best Val Acc: 70.90%
Epoch [14/50]
  Train Loss: 0.4197, Train Acc: 86.07%
  Val Loss: 2.2772, Val Acc: 54.07%
  Best Val Acc: 70.90%
Epoch [15/50]
  Train Loss: 0.3305, Train Acc: 89.29%
  Val Loss: 1.0646, Val Acc: 74.57%
  Best Val Acc: 74.57%
Epoch [16/50]
  Train Loss: 0.3215, Train Acc: 89.53%
  Val Loss: 1.4184, Val Acc: 68.38%
  Best Val Acc: 74.57%
Epoch [17/50]
  Train Loss: 0.2830, Train Acc: 90.59%
  Val Loss: 1.2213, Val Acc: 73.77%
  Best Val Acc: 74.57%
Epoch [18/50]
  Train Loss: 0.2834, Train Acc: 90.52%
  Val Loss: 1.7287, Val Acc: 60.94%
  Best Val Acc: 74.57%
Epoch [19/50]
  Train Loss: 0.2618, Train Acc: 91.71%
  Val Loss: 1.2205, Val Acc: 74.00%
  Best Val Acc: 74.57%
Epoch [20/50]
  Train Loss: 0.2504, Train Acc: 91.68%
  Val Loss: 1.2528, Val Acc: 70.45%
  Best Val Acc: 74.57%
Epoch [21/50]
  Train Loss: 0.2163, Train Acc: 93.02%
  Val Loss: 1.2614, Val Acc: 70.68%
  Best Val Acc: 74.57%
Epoch [22/50]
  Train Loss: 0.1998, Train Acc: 93.86%
  Val Loss: 1.2734, Val Acc: 74.68%
  Best Val Acc: 74.68%
Epoch [23/50]
  Train Loss: 0.1939, Train Acc: 94.06%
  Val Loss: 1.3831, Val Acc: 72.39%
  Best Val Acc: 74.68%
Epoch [24/50]
  Train Loss: 0.1786, Train Acc: 94.00%
  Val Loss: 1.4262, Val Acc: 72.05%
  Best Val Acc: 74.68%
Epoch [25/50]
  Train Loss: 0.1686, Train Acc: 94.60%
  Val Loss: 1.5478, Val Acc: 70.56%
  Best Val Acc: 74.68%
Epoch [26/50]
  Train Loss: 0.1779, Train Acc: 94.19%
  Val Loss: 1.3014, Val Acc: 72.97%
  Best Val Acc: 74.68%
Epoch [27/50]
  Train Loss: 0.1484, Train Acc: 95.14%
  Val Loss: 1.2191, Val Acc: 74.23%
  Best Val Acc: 74.68%
Epoch [28/50]
  Train Loss: 0.1439, Train Acc: 95.23%
  Val Loss: 1.3463, Val Acc: 72.85%
  Best Val Acc: 74.68%
Epoch [29/50]
  Train Loss: 0.1523, Train Acc: 95.13%
  Val Loss: 1.2894, Val Acc: 74.68%
  Best Val Acc: 74.68%
Epoch [30/50]
  Train Loss: 0.1373, Train Acc: 95.71%
  Val Loss: 1.2695, Val Acc: 74.23%
  Best Val Acc: 74.68%
Epoch [31/50]
  Train Loss: 0.1370, Train Acc: 95.60%
  Val Loss: 1.4863, Val Acc: 71.59%
  Best Val Acc: 74.68%
Epoch [32/50]
  Train Loss: 0.1352, Train Acc: 95.63%
  Val Loss: 1.4149, Val Acc: 73.88%
  Best Val Acc: 74.68%
Epoch [33/50]
  Train Loss: 0.1277, Train Acc: 95.94%
  Val Loss: 1.3019, Val Acc: 74.68%
  Best Val Acc: 74.68%
Epoch [34/50]
  Train Loss: 0.1306, Train Acc: 96.18%
  Val Loss: 1.3683, Val Acc: 73.65%
  Best Val Acc: 74.68%
Epoch [35/50]
  Train Loss: 0.1165, Train Acc: 96.40%
  Val Loss: 1.4082, Val Acc: 73.20%
  Best Val Acc: 74.68%
Epoch [36/50]
  Train Loss: 0.1153, Train Acc: 96.25%
  Val Loss: 1.3887, Val Acc: 74.00%
  Best Val Acc: 74.68%
Epoch [37/50]
  Train Loss: 0.1143, Train Acc: 96.41%
  Val Loss: 1.3037, Val Acc: 74.46%
  Best Val Acc: 74.68%
Epoch [38/50]
  Train Loss: 0.1070, Train Acc: 96.64%
  Val Loss: 1.5317, Val Acc: 72.51%
  Best Val Acc: 74.68%
Epoch [39/50]
  Train Loss: 0.1045, Train Acc: 96.55%
  Val Loss: 1.3085, Val Acc: 74.46%
  Best Val Acc: 74.68%
Epoch [40/50]
  Train Loss: 0.1069, Train Acc: 96.61%
  Val Loss: 1.3999, Val Acc: 74.34%
  Best Val Acc: 74.68%
Epoch [41/50]
  Train Loss: 0.1034, Train Acc: 96.87%
  Val Loss: 1.4500, Val Acc: 73.42%
  Best Val Acc: 74.68%
Epoch [42/50]
  Train Loss: 0.1032, Train Acc: 96.87%
  Val Loss: 1.4180, Val Acc: 74.68%
  Best Val Acc: 74.68%
Epoch [43/50]
  Train Loss: 0.1007, Train Acc: 96.84%
  Val Loss: 1.5991, Val Acc: 73.54%
  Best Val Acc: 74.68%
Epoch [44/50]
  Train Loss: 0.1011, Train Acc: 96.91%
  Val Loss: 1.4704, Val Acc: 74.57%
  Best Val Acc: 74.68%
Epoch [45/50]
  Train Loss: 0.0970, Train Acc: 96.95%
  Val Loss: 1.4576, Val Acc: 74.11%
  Best Val Acc: 74.68%
Epoch [46/50]
  Train Loss: 0.1052, Train Acc: 96.88%
  Val Loss: 1.4721, Val Acc: 74.46%
  Best Val Acc: 74.68%
Epoch [47/50]
  Train Loss: 0.0990, Train Acc: 97.07%
  Val Loss: 1.4651, Val Acc: 74.00%
  Best Val Acc: 74.68%
Epoch [48/50]
  Train Loss: 0.1001, Train Acc: 96.82%
  Val Loss: 1.4896, Val Acc: 74.11%
  Best Val Acc: 74.68%
Epoch [49/50]
  Train Loss: 0.1047, Train Acc: 96.84%
  Val Loss: 1.4756, Val Acc: 74.46%
  Best Val Acc: 74.68%
Epoch [50/50]
  Train Loss: 0.1033, Train Acc: 96.72%
  Val Loss: 1.4325, Val Acc: 74.46%
  Best Val Acc: 74.68%
  
print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.6746023302728479, 1.2487180262804032, 1.0686271168968895, 0.9258105139840733, 0.8226591940630567, 0.7426574996926568, 0.7140336177565835, 0.6462285322221842, 0.5926408775828101, 0.5536796151237054, 0.4915910829197277, 0.4555440582334995, 0.4493380245159973, 0.41971743540330364, 0.33051093776117674, 0.3214570926671678, 0.28297353075309234, 0.2833669256757606, 0.26181849393654955, 0.2504195732487874, 0.21630788301541046, 0.19984179039231756, 0.19392617585306818, 0.1786085356026888, 0.1686262352307412, 0.17794936340810222, 0.14840714734216984, 0.14391728435770015, 0.152346018333496, 0.1373128226958215, 0.13702208684672687, 0.13521404812451113, 0.1276532254562798, 0.1305950340899554, 0.11650403706695546, 0.11527504539117217, 0.11425561251711439, 0.10700932485051454, 0.1044942316937853, 0.10688389910977672, 0.1033772769426419, 0.10315727050077508, 0.10067811553705144, 0.10112671988423574, 0.09695045148678631, 0.10516816621688618, 0.09900596652349287, 0.10008236551868983, 0.1047472653021528, 0.10333546872293069]
val_losses [1.6151235135538238, 1.5903788757111346, 1.391221949564559, 1.339902255418045, 1.0459029327279754, 1.239177971546139, 1.801101871633104, 0.8739779253623315, 1.4456588221447808, 1.3053700753620692, 1.7834967382784401, 1.324961586090337, 1.2302648281412465, 2.2771679434393133, 1.0645610860415868, 1.418408463110349, 1.2213024976663291, 1.7286594754883222, 1.220472497083912, 1.2527981314009853, 1.2614067163251872, 1.2734155737395798, 1.3830604744809014, 1.4262026212444263, 1.5477724336752934, 1.3013876176472488, 1.2191396322367447, 1.346280601773677, 1.289412088925019, 1.2694602498418786, 1.486296416850694, 1.4148623796978168, 1.3018799480632879, 1.3682865225044745, 1.4081548224785365, 1.3886550854326092, 1.303749833621883, 1.531658025849278, 1.3085345182833927, 1.3998633928630235, 1.450036964753443, 1.4179592346107321, 1.5990671610260117, 1.4704407140130311, 1.457639720374053, 1.4721247445974899, 1.4650564987844388, 1.4896036235066796, 1.4756493654650902, 1.432468662753568]
train_accs [38.322415266305896, 55.340358872116205, 62.44659641127884, 67.92936485331815, 71.98803759612646, 75.40586727428084, 76.26032469381943, 78.02620336086585, 80.93135858729707, 81.44403303902023, 84.03588721162062, 85.34605525491313, 85.41726003987468, 86.07234406152094, 89.29080034178297, 89.53289661065223, 90.58672742808317, 90.51552264312161, 91.71176303047565, 91.68328111649103, 93.02193107376816, 93.86214753631444, 94.06152093420678, 94.00455710623754, 94.60267729991456, 94.18968954713756, 95.14383366562232, 95.22927940757619, 95.12959270863001, 95.71347194531472, 95.59954428937624, 95.62802620336086, 95.94132725719169, 96.18342352606095, 96.3970378809456, 96.2546283110225, 96.41127883793791, 96.63913414981486, 96.553688407861, 96.61065223583024, 96.86698946169183, 96.86698946169183, 96.83850754770721, 96.90971233266876, 96.95243520364569, 96.88123041868414, 97.06636285958416, 96.8242665907149, 96.83850754770721, 96.72457989176873]
val_accs [44.215349369988544, 55.32646048109966, 51.088201603665524, 53.72279495990836, 66.43757159221077, 67.69759450171821, 50.74455899198167, 70.9049255441008, 55.32646048109966, 58.87743413516609, 54.63917525773196, 65.86483390607101, 66.43757159221077, 54.06643757159221, 74.5704467353952, 68.38487972508591, 73.76861397479954, 60.93928980526918, 73.99770904925543, 70.44673539518901, 70.67583046964491, 74.68499427262314, 72.39404352806415, 72.0504009163803, 70.56128293241696, 72.96678121420389, 74.22680412371135, 72.85223367697594, 74.68499427262314, 74.22680412371135, 71.5922107674685, 73.88316151202748, 74.68499427262314, 73.65406643757159, 73.19587628865979, 73.99770904925543, 74.45589919816724, 72.5085910652921, 74.45589919816724, 74.3413516609393, 73.42497136311569, 74.68499427262314, 73.53951890034364, 74.5704467353952, 74.1122565864834, 74.45589919816724, 73.99770904925543, 74.1122565864834, 74.45589919816724, 74.45589919816724]
