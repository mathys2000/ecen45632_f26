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
train_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    # fold=[1,2,3,4,5,6,7,8]
    #fold=[2,3,4,5,6,7,8,9]
    fold=[1,3,4,5,6,7,8,9]
)

# Create dataset for fold 9 (validating)
# Create dataset for fold 1 (validating)
# Create dataset for fold 2 (validating)
val_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    # fold=9
    # fold=1
    fold=2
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
  Train Loss: 1.6520, Train Acc: 38.50%
  Val Loss: 1.2733, Val Acc: 53.04%
  Best Val Acc: 53.04%
Epoch [2/50]
  Train Loss: 1.2300, Train Acc: 55.56%
  Val Loss: 1.1194, Val Acc: 61.26%
  Best Val Acc: 61.26%
Epoch [3/50]
  Train Loss: 1.0724, Train Acc: 62.07%
  Val Loss: 1.0779, Val Acc: 58.90%
  Best Val Acc: 61.26%
Epoch [4/50]
  Train Loss: 0.9316, Train Acc: 67.95%
  Val Loss: 1.3998, Val Acc: 55.18%
  Best Val Acc: 61.26%
Epoch [5/50]
  Train Loss: 0.8296, Train Acc: 71.63%
  Val Loss: 0.9742, Val Acc: 66.44%
  Best Val Acc: 66.44%
Epoch [6/50]
  Train Loss: 0.7627, Train Acc: 73.80%
  Val Loss: 1.2947, Val Acc: 61.82%
  Best Val Acc: 66.44%
Epoch [7/50]
  Train Loss: 0.6823, Train Acc: 77.77%
  Val Loss: 2.3901, Val Acc: 41.55%
  Best Val Acc: 66.44%
Epoch [8/50]
  Train Loss: 0.6403, Train Acc: 78.22%
  Val Loss: 0.9508, Val Acc: 68.13%
  Best Val Acc: 68.13%
Epoch [9/50]
  Train Loss: 0.5806, Train Acc: 80.21%
  Val Loss: 1.4127, Val Acc: 62.84%
  Best Val Acc: 68.13%
Epoch [10/50]
  Train Loss: 0.5415, Train Acc: 82.35%
  Val Loss: 1.8888, Val Acc: 64.19%
  Best Val Acc: 68.13%
Epoch [11/50]
  Train Loss: 0.5128, Train Acc: 83.25%
  Val Loss: 1.5367, Val Acc: 56.19%
  Best Val Acc: 68.13%
Epoch [12/50]
  Train Loss: 0.4737, Train Acc: 84.26%
  Val Loss: 1.2850, Val Acc: 66.89%
  Best Val Acc: 68.13%
Epoch [13/50]
  Train Loss: 0.4340, Train Acc: 85.39%
  Val Loss: 1.4919, Val Acc: 59.46%
  Best Val Acc: 68.13%
Epoch [14/50]
  Train Loss: 0.4093, Train Acc: 86.58%
  Val Loss: 1.1589, Val Acc: 64.75%
  Best Val Acc: 68.13%
Epoch [15/50]
  Train Loss: 0.3198, Train Acc: 90.01%
  Val Loss: 1.3181, Val Acc: 71.06%
  Best Val Acc: 71.06%
Epoch [16/50]
  Train Loss: 0.3094, Train Acc: 89.84%
  Val Loss: 0.8612, Val Acc: 75.79%
  Best Val Acc: 75.79%
Epoch [17/50]
  Train Loss: 0.2816, Train Acc: 90.82%
  Val Loss: 1.5133, Val Acc: 58.56%
  Best Val Acc: 75.79%
Epoch [18/50]
  Train Loss: 0.2652, Train Acc: 91.45%
  Val Loss: 0.9972, Val Acc: 73.31%
  Best Val Acc: 75.79%
Epoch [19/50]
  Train Loss: 0.2567, Train Acc: 91.45%
  Val Loss: 1.5090, Val Acc: 65.77%
  Best Val Acc: 75.79%
Epoch [20/50]
  Train Loss: 0.2412, Train Acc: 92.19%
  Val Loss: 1.0196, Val Acc: 73.42%
  Best Val Acc: 75.79%
Epoch [21/50]
  Train Loss: 0.2358, Train Acc: 92.18%
  Val Loss: 1.1493, Val Acc: 67.57%
  Best Val Acc: 75.79%
Epoch [22/50]
  Train Loss: 0.2218, Train Acc: 92.78%
  Val Loss: 1.0560, Val Acc: 71.96%
  Best Val Acc: 75.79%
Epoch [23/50]
  Train Loss: 0.1876, Train Acc: 93.75%
  Val Loss: 0.8906, Val Acc: 78.72%
  Best Val Acc: 78.72%
Epoch [24/50]
  Train Loss: 0.1751, Train Acc: 94.51%
  Val Loss: 1.3044, Val Acc: 69.93%
  Best Val Acc: 78.72%
Epoch [25/50]
  Train Loss: 0.1602, Train Acc: 94.86%
  Val Loss: 1.1825, Val Acc: 76.01%
  Best Val Acc: 78.72%
Epoch [26/50]
  Train Loss: 0.1627, Train Acc: 94.85%
  Val Loss: 1.1537, Val Acc: 75.56%
  Best Val Acc: 78.72%
Epoch [27/50]
  Train Loss: 0.1632, Train Acc: 94.78%
  Val Loss: 1.0046, Val Acc: 75.00%
  Best Val Acc: 78.72%
Epoch [28/50]
  Train Loss: 0.1495, Train Acc: 95.20%
  Val Loss: 1.1006, Val Acc: 72.86%
  Best Val Acc: 78.72%
Epoch [29/50]
  Train Loss: 0.1444, Train Acc: 95.70%
  Val Loss: 1.0605, Val Acc: 75.79%
  Best Val Acc: 78.72%
Epoch [30/50]
  Train Loss: 0.1305, Train Acc: 95.95%
  Val Loss: 1.0560, Val Acc: 75.00%
  Best Val Acc: 78.72%
Epoch [31/50]
  Train Loss: 0.1242, Train Acc: 95.99%
  Val Loss: 1.0386, Val Acc: 76.69%
  Best Val Acc: 78.72%
Epoch [32/50]
  Train Loss: 0.1179, Train Acc: 96.32%
  Val Loss: 1.0494, Val Acc: 78.04%
  Best Val Acc: 78.72%
Epoch [33/50]
  Train Loss: 0.1189, Train Acc: 96.43%
  Val Loss: 1.0579, Val Acc: 76.13%
  Best Val Acc: 78.72%
Epoch [34/50]
  Train Loss: 0.1142, Train Acc: 96.47%
  Val Loss: 1.2191, Val Acc: 76.13%
  Best Val Acc: 78.72%
Epoch [35/50]
  Train Loss: 0.1095, Train Acc: 96.75%
  Val Loss: 1.0834, Val Acc: 77.93%
  Best Val Acc: 78.72%
Epoch [36/50]
  Train Loss: 0.1055, Train Acc: 96.66%
  Val Loss: 1.0535, Val Acc: 79.39%
  Best Val Acc: 79.39%
Epoch [37/50]
  Train Loss: 0.1006, Train Acc: 96.86%
  Val Loss: 1.1084, Val Acc: 77.93%
  Best Val Acc: 79.39%
Epoch [38/50]
  Train Loss: 0.1029, Train Acc: 96.83%
  Val Loss: 1.0200, Val Acc: 79.28%
  Best Val Acc: 79.39%
Epoch [39/50]
  Train Loss: 0.1021, Train Acc: 96.70%
  Val Loss: 1.0494, Val Acc: 78.15%
  Best Val Acc: 79.39%
Epoch [40/50]
  Train Loss: 0.0963, Train Acc: 97.16%
  Val Loss: 1.1525, Val Acc: 76.24%
  Best Val Acc: 79.39%
Epoch [41/50]
  Train Loss: 0.0960, Train Acc: 97.02%
  Val Loss: 1.0969, Val Acc: 78.83%
  Best Val Acc: 79.39%
Epoch [42/50]
  Train Loss: 0.0896, Train Acc: 97.47%
  Val Loss: 1.1351, Val Acc: 77.25%
  Best Val Acc: 79.39%
Epoch [43/50]
  Train Loss: 0.0872, Train Acc: 97.20%
  Val Loss: 1.0964, Val Acc: 78.15%
  Best Val Acc: 79.39%
Epoch [44/50]
  Train Loss: 0.0939, Train Acc: 97.03%
  Val Loss: 1.0883, Val Acc: 77.25%
  Best Val Acc: 79.39%
Epoch [45/50]
  Train Loss: 0.0888, Train Acc: 97.33%
  Val Loss: 1.1577, Val Acc: 78.27%
  Best Val Acc: 79.39%
Epoch [46/50]
  Train Loss: 0.0904, Train Acc: 96.99%
  Val Loss: 1.1783, Val Acc: 76.58%
  Best Val Acc: 79.39%
Epoch [47/50]
  Train Loss: 0.0819, Train Acc: 97.36%
  Val Loss: 1.1355, Val Acc: 77.70%
  Best Val Acc: 79.39%
Epoch [48/50]
  Train Loss: 0.0882, Train Acc: 97.45%
  Val Loss: 1.1611, Val Acc: 77.25%
  Best Val Acc: 79.39%
Epoch [49/50]
  Train Loss: 0.0849, Train Acc: 97.09%
  Val Loss: 1.0922, Val Acc: 79.05%
  Best Val Acc: 79.39%
Epoch [50/50]
  Train Loss: 0.0878, Train Acc: 97.32%
  Val Loss: 1.1350, Val Acc: 77.70%
  Best Val Acc: 79.39%
  
print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.6520060134804957, 1.2300188478813867, 1.072364279668625, 0.9315751682133435, 0.8296150822345525, 0.7626830693249289, 0.6823137940064957, 0.6403380804546347, 0.5805709019779615, 0.5415029510787633, 0.5128223384352035, 0.47370272970090715, 0.4340175025539311, 0.40925018884003433, 0.319795625241788, 0.30942605731830203, 0.2816271123446558, 0.2651631683961714, 0.2566881364543144, 0.24115887966398233, 0.2357704269372301, 0.22179457322443458, 0.18761110142485737, 0.1750670800062075, 0.1601928388657363, 0.1627285798594832, 0.16320703552874255, 0.14954340706268945, 0.1443836864032974, 0.13046615882074997, 0.1242110577144035, 0.11785725198822207, 0.1188660097482814, 0.11417997945695435, 0.10947751760117064, 0.10546754551923847, 0.10057722773938758, 0.10294355638750476, 0.10205073658478996, 0.09630332371755822, 0.09595590537269366, 0.08955856185984802, 0.08724208979029634, 0.0938600439399685, 0.0888321446106008, 0.09039954141156586, 0.0819359550966996, 0.08823462619475986, 0.08493570420788983, 0.08775400220667391]
val_losses [1.273298470037324, 1.1193691800747598, 1.077855268759387, 1.3998484340097224, 0.9742444205496993, 1.2947135473202382, 2.3900598399341106, 0.9508119342582566, 1.412727227567562, 1.8888283330681068, 1.5366808354322399, 1.2849713654723018, 1.4918666057721046, 1.1588736960797437, 1.3180937805612172, 0.8612019766587764, 1.5133052870930572, 0.9972236447834543, 1.5089847341712033, 1.0196397782835578, 1.1492640144923436, 1.0559975908004813, 0.8905693184850472, 1.3043510694322842, 1.1824749625021858, 1.1537076812237501, 1.004611809272319, 1.1005783886648715, 1.0604967896028288, 1.0559507763412381, 1.0385683011596225, 1.0494049334499453, 1.0578599534263569, 1.2191357848434043, 1.0833695556170173, 1.0534914953168482, 1.1083505332935601, 1.019958559290639, 1.0493769628062313, 1.1525145966027464, 1.0968825717988824, 1.135147386529882, 1.0964192867146008, 1.0882767874947084, 1.1577180651282626, 1.178279795783705, 1.1355103968443083, 1.1610643682735307, 1.092202243993857, 1.1349950302392244]
train_accs [38.504352790067074, 55.558726987298414, 62.066504923647784, 67.9463393749108, 71.62837162837162, 73.79763094048808, 77.76509205080633, 78.22177822177822, 80.20550877693735, 82.34622520336806, 83.24532610246897, 84.25859854431283, 85.38604252889967, 86.58484372770087, 90.00999000999, 89.83873269587555, 90.82346225203368, 91.45140573712003, 91.45140573712003, 92.19352076494934, 92.17924932210647, 92.77864992150707, 93.74910803482231, 94.50549450549451, 94.86228057656629, 94.84800913372342, 94.77665191950906, 95.2047952047952, 95.7042957042957, 95.94691023262452, 95.98972456115314, 96.31796774653918, 96.43213928928215, 96.47495361781075, 96.74611103182532, 96.6604823747681, 96.86028257456829, 96.83173968888255, 96.7032967032967, 97.1599828742686, 97.01726844583987, 97.47395461681175, 97.2027972027972, 97.03153988868274, 97.33124018838305, 96.98872556015414, 97.35978307406879, 97.44541173112601, 97.08862566005423, 97.31696874554018]
val_accs [53.04054054054054, 61.26126126126126, 58.8963963963964, 55.18018018018018, 66.44144144144144, 61.82432432432432, 41.554054054054056, 68.13063063063063, 62.83783783783784, 64.1891891891892, 56.193693693693696, 66.89189189189189, 59.45945945945946, 64.75225225225225, 71.05855855855856, 75.78828828828829, 58.55855855855856, 73.3108108108108, 65.76576576576576, 73.42342342342343, 67.56756756756756, 71.95945945945945, 78.71621621621621, 69.93243243243244, 76.01351351351352, 75.56306306306307, 75.0, 72.86036036036036, 75.78828828828829, 75.0, 76.6891891891892, 78.04054054054055, 76.12612612612612, 76.12612612612612, 77.92792792792793, 79.39189189189189, 77.92792792792793, 79.27927927927928, 78.15315315315316, 76.23873873873873, 78.82882882882883, 77.25225225225225, 78.15315315315316, 77.25225225225225, 78.26576576576576, 76.57657657657657, 77.70270270270271, 77.25225225225225, 79.05405405405405, 77.70270270270271]

