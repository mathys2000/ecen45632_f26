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
train_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    fold=[1,2,3,4,5,6,7,8]
)

# Create dataset for fold 9 (validating)
val_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    fold=9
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
  Train Loss: 1.6338, Train Acc: 38.95%
  Val Loss: 1.3169, Val Acc: 53.92%
  Best Val Acc: 53.92%
Epoch [2/50]
  Train Loss: 1.2191, Train Acc: 56.55%
  Val Loss: 1.3512, Val Acc: 55.88%
  Best Val Acc: 55.88%
Epoch [3/50]
  Train Loss: 1.0360, Train Acc: 63.51%
  Val Loss: 1.4486, Val Acc: 55.88%
  Best Val Acc: 55.88%
Epoch [4/50]
  Train Loss: 0.9144, Train Acc: 68.96%
  Val Loss: 1.7873, Val Acc: 45.34%
  Best Val Acc: 55.88%
Epoch [5/50]
  Train Loss: 0.8293, Train Acc: 71.90%
  Val Loss: 1.2033, Val Acc: 60.66%
  Best Val Acc: 60.66%
Epoch [6/50]
  Train Loss: 0.6949, Train Acc: 76.61%
  Val Loss: 1.6166, Val Acc: 50.37%
  Best Val Acc: 60.66%
Epoch [7/50]
  Train Loss: 0.6723, Train Acc: 78.01%
  Val Loss: 1.5687, Val Acc: 61.52%
  Best Val Acc: 61.52%
Epoch [8/50]
  Train Loss: 0.6169, Train Acc: 79.76%
  Val Loss: 1.2320, Val Acc: 66.05%
  Best Val Acc: 66.05%
Epoch [9/50]
  Train Loss: 0.5402, Train Acc: 82.48%
  Val Loss: 0.8246, Val Acc: 74.51%
  Best Val Acc: 74.51%
Epoch [10/50]
  Train Loss: 0.5033, Train Acc: 83.54%
  Val Loss: 0.8392, Val Acc: 71.94%
  Best Val Acc: 74.51%
Epoch [11/50]
  Train Loss: 0.4651, Train Acc: 84.66%
  Val Loss: 0.7173, Val Acc: 75.98%
  Best Val Acc: 75.98%
Epoch [12/50]
  Train Loss: 0.4622, Train Acc: 84.86%
  Val Loss: 1.5463, Val Acc: 67.65%
  Best Val Acc: 75.98%
Epoch [13/50]
  Train Loss: 0.4117, Train Acc: 86.66%
  Val Loss: 0.7904, Val Acc: 78.43%
  Best Val Acc: 78.43%
Epoch [14/50]
  Train Loss: 0.4085, Train Acc: 86.69%
  Val Loss: 0.8114, Val Acc: 72.30%
  Best Val Acc: 78.43%
Epoch [15/50]
  Train Loss: 0.3560, Train Acc: 88.46%
  Val Loss: 1.6297, Val Acc: 65.81%
  Best Val Acc: 78.43%
Epoch [16/50]
  Train Loss: 0.3802, Train Acc: 87.84%
  Val Loss: 1.1911, Val Acc: 77.45%
  Best Val Acc: 78.43%
Epoch [17/50]
  Train Loss: 0.3421, Train Acc: 88.83%
  Val Loss: 1.5927, Val Acc: 66.18%
  Best Val Acc: 78.43%
Epoch [18/50]
  Train Loss: 0.2585, Train Acc: 91.69%
  Val Loss: 0.9674, Val Acc: 79.90%
  Best Val Acc: 79.90%
Epoch [19/50]
  Train Loss: 0.2338, Train Acc: 92.40%
  Val Loss: 0.9905, Val Acc: 76.47%
  Best Val Acc: 79.90%
Epoch [20/50]
  Train Loss: 0.2260, Train Acc: 92.56%
  Val Loss: 1.4115, Val Acc: 71.45%
  Best Val Acc: 79.90%
Epoch [21/50]
  Train Loss: 0.2138, Train Acc: 93.04%
  Val Loss: 1.1951, Val Acc: 77.08%
  Best Val Acc: 79.90%
Epoch [22/50]
  Train Loss: 0.2163, Train Acc: 92.95%
  Val Loss: 1.2905, Val Acc: 75.37%
  Best Val Acc: 79.90%
Epoch [23/50]
  Train Loss: 0.2098, Train Acc: 93.42%
  Val Loss: 0.6983, Val Acc: 80.51%
  Best Val Acc: 80.51%
Epoch [24/50]
  Train Loss: 0.1817, Train Acc: 94.18%
  Val Loss: 1.1589, Val Acc: 73.41%
  Best Val Acc: 80.51%
Epoch [25/50]
  Train Loss: 0.1922, Train Acc: 93.86%
  Val Loss: 2.0755, Val Acc: 67.03%
  Best Val Acc: 80.51%
Epoch [26/50]
  Train Loss: 0.1777, Train Acc: 94.08%
  Val Loss: 0.9497, Val Acc: 81.25%
  Best Val Acc: 81.25%
Epoch [27/50]
  Train Loss: 0.1890, Train Acc: 94.04%
  Val Loss: 1.5061, Val Acc: 73.04%
  Best Val Acc: 81.25%
Epoch [28/50]
  Train Loss: 0.1594, Train Acc: 94.91%
  Val Loss: 1.6763, Val Acc: 72.67%
  Best Val Acc: 81.25%
Epoch [29/50]
  Train Loss: 0.1618, Train Acc: 94.82%
  Val Loss: 1.0010, Val Acc: 77.08%
  Best Val Acc: 81.25%
Epoch [30/50]
  Train Loss: 0.1209, Train Acc: 96.27%
  Val Loss: 1.0606, Val Acc: 77.82%
  Best Val Acc: 81.25%
Epoch [31/50]
  Train Loss: 0.1198, Train Acc: 95.93%
  Val Loss: 1.0958, Val Acc: 81.74%
  Best Val Acc: 81.74%
Epoch [32/50]
  Train Loss: 0.1163, Train Acc: 96.23%
  Val Loss: 1.2273, Val Acc: 80.02%
  Best Val Acc: 81.74%
Epoch [33/50]
  Train Loss: 0.1220, Train Acc: 96.17%
  Val Loss: 0.9895, Val Acc: 79.78%
  Best Val Acc: 81.74%
Epoch [34/50]
  Train Loss: 0.1113, Train Acc: 96.55%
  Val Loss: 1.2822, Val Acc: 77.21%
  Best Val Acc: 81.74%
Epoch [35/50]
  Train Loss: 0.1015, Train Acc: 96.75%
  Val Loss: 1.1287, Val Acc: 81.25%
  Best Val Acc: 81.74%
Epoch [36/50]
  Train Loss: 0.0911, Train Acc: 97.17%
  Val Loss: 1.2145, Val Acc: 78.68%
  Best Val Acc: 81.74%
Epoch [37/50]
  Train Loss: 0.0813, Train Acc: 97.58%
  Val Loss: 1.0795, Val Acc: 79.78%
  Best Val Acc: 81.74%
Epoch [38/50]
  Train Loss: 0.0752, Train Acc: 97.57%
  Val Loss: 1.1981, Val Acc: 78.06%
  Best Val Acc: 81.74%
Epoch [39/50]
  Train Loss: 0.0744, Train Acc: 97.54%
  Val Loss: 1.2930, Val Acc: 79.29%
  Best Val Acc: 81.74%
Epoch [40/50]
  Train Loss: 0.0735, Train Acc: 97.68%
  Val Loss: 1.2376, Val Acc: 78.92%
  Best Val Acc: 81.74%
Epoch [41/50]
  Train Loss: 0.0709, Train Acc: 97.58%
  Val Loss: 1.0155, Val Acc: 80.76%
  Best Val Acc: 81.74%
Epoch [42/50]
  Train Loss: 0.0850, Train Acc: 97.63%
  Val Loss: 1.1001, Val Acc: 79.17%
  Best Val Acc: 81.74%
Epoch [43/50]
  Train Loss: 0.0662, Train Acc: 97.87%
  Val Loss: 1.2098, Val Acc: 79.04%
  Best Val Acc: 81.74%
Epoch [44/50]
  Train Loss: 0.0687, Train Acc: 97.78%
  Val Loss: 1.3355, Val Acc: 78.43%
  Best Val Acc: 81.74%
Epoch [45/50]
  Train Loss: 0.0691, Train Acc: 97.82%
  Val Loss: 1.0948, Val Acc: 81.37%
  Best Val Acc: 81.74%
Epoch [46/50]
  Train Loss: 0.0640, Train Acc: 98.12%
  Val Loss: 1.0863, Val Acc: 80.39%
  Best Val Acc: 81.74%
Epoch [47/50]
  Train Loss: 0.0711, Train Acc: 97.68%
  Val Loss: 1.1832, Val Acc: 79.78%
  Best Val Acc: 81.74%
Epoch [48/50]
  Train Loss: 0.0621, Train Acc: 98.21%
  Val Loss: 1.1690, Val Acc: 80.39%
  Best Val Acc: 81.74%
Epoch [49/50]
  Train Loss: 0.0573, Train Acc: 98.50%
  Val Loss: 1.1327, Val Acc: 80.39%
  Best Val Acc: 81.74%
Epoch [50/50]
  Train Loss: 0.0559, Train Acc: 98.40%
  Val Loss: 1.1065, Val Acc: 81.13%
  Best Val Acc: 81.74%

print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.6337874284735672, 1.2191330709972896, 1.0360262689289745, 0.9144197801748911, 0.8293254180802955, 0.6949288546367809, 0.6722826799293896, 0.6168577580435856, 0.5401748482574213, 0.5032562493338241, 0.46507411685075845, 0.46221947300809996, 0.4117387558023135, 0.40846450801368234, 0.35595654186096276, 0.38017323086256377, 0.3420735962756045, 0.2584907984411394, 0.23382417911344822, 0.2259671341392908, 0.21377550542086093, 0.21630211473182515, 0.20978277091037584, 0.1817373428913253, 0.19219815578345242, 0.17770507029333227, 0.1890137906077209, 0.15939830044947295, 0.1617920252553246, 0.12086479981253678, 0.11980208789778722, 0.11629134230105928, 0.12198257521801703, 0.11129663391709999, 0.10151152100061646, 0.0911300581657571, 0.08125250807518626, 0.07515264055188242, 0.07438897913917564, 0.07349743940112358, 0.0709277836790493, 0.08495588796129366, 0.06615447900299956, 0.06873284831332664, 0.06912572971368963, 0.06403019020820523, 0.07109532070656617, 0.06212774128967745, 0.05734988524072997, 0.05590352029455742]
val_losses [1.3168966030845275, 1.3511940298172145, 1.4485967302551637, 1.7873453247728042, 1.203333491155018, 1.6166200371136745, 1.568743918950741, 1.2320333862533936, 0.8245921756472223, 0.8391785466542038, 0.7172588222803404, 1.546281629222099, 0.7904310249007092, 0.8114151988008346, 1.6296802559651882, 1.1910780894454196, 1.5926778248887365, 0.9673973794455588, 0.9905358782059641, 1.4115348975039803, 1.1950590145914668, 1.2904721504259773, 0.6982519063704575, 1.158920656191745, 2.0754819694333353, 0.9497037780221524, 1.5060771251553957, 1.6762847918921624, 1.0009606573753094, 1.0605732294616945, 1.0957550992327294, 1.2273175521212176, 0.9895456606663777, 1.2822262155912953, 1.128701063032937, 1.2144501258063884, 1.0795028147448824, 1.198100706898213, 1.2930325595523169, 1.2375891923572624, 1.0155075596804328, 1.1001278569344197, 1.209815674149114, 1.335526246803615, 1.0947763639045478, 1.086268433452529, 1.1831532522969905, 1.1689695284921282, 1.132691196192843, 1.1064987081246302]
train_accs [38.946178838819044, 56.54753496256534, 63.51179545133493, 68.96454301455007, 71.90281113151575, 76.6068653764656, 78.00536798982907, 79.75702782878938, 82.48340161039695, 83.54287328718746, 84.65885012007345, 84.85661816640769, 86.66478316146349, 86.69303573951123, 88.4588218674954, 87.83726515044498, 88.82610538211611, 91.69374205396242, 92.4000565051561, 92.5554456844187, 93.0357395112304, 92.95098177708716, 93.41714931487498, 94.17996892216415, 93.85506427461506, 94.08108489899703, 94.03870603192541, 94.91453595140557, 94.81565192823845, 96.27065969769741, 95.93162876112446, 96.22828083062579, 96.1717756745303, 96.55318547817488, 96.75095352450911, 97.17474219522532, 97.58440457691765, 97.57027828789377, 97.54202570984603, 97.68328860008475, 97.58440457691765, 97.62678344398927, 97.8669303573951, 97.78217262325187, 97.82455149032349, 98.12120355982483, 97.68328860008475, 98.20596129396807, 98.50261336346942, 98.4037293403023]
val_accs [53.92156862745098, 55.88235294117647, 55.88235294117647, 45.34313725490196, 60.661764705882355, 50.36764705882353, 61.51960784313726, 66.05392156862744, 74.50980392156863, 71.93627450980392, 75.98039215686275, 67.6470588235294, 78.43137254901961, 72.30392156862744, 65.80882352941177, 77.45098039215686, 66.17647058823529, 79.90196078431373, 76.47058823529412, 71.44607843137256, 77.08333333333333, 75.36764705882354, 80.51470588235294, 73.40686274509804, 67.0343137254902, 81.25, 73.03921568627452, 72.67156862745098, 77.08333333333333, 77.81862745098039, 81.74019607843137, 80.02450980392157, 79.77941176470588, 77.20588235294117, 81.25, 78.67647058823529, 79.77941176470588, 78.06372549019608, 79.28921568627452, 78.92156862745098, 80.75980392156863, 79.16666666666667, 79.04411764705883, 78.43137254901961, 81.37254901960785, 80.3921568627451, 79.77941176470588, 80.3921568627451, 80.3921568627451, 81.12745098039215]

