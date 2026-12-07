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
train_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    # fold=[1,2,3,4,5,6,7,8]
    #fold=[2,3,4,5,6,7,8,9]
    #fold=[1,3,4,5,6,7,8,9]
    fold=[1,2,4,5,6,7,8,9]
)

# Create dataset for fold 9 (validating)
# Create dataset for fold 1 (validating)
# Create dataset for fold 2 (validating)
# Create dataset for fold 3 (validating)
val_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    # fold=9
    # fold=1
    # fold=2
    fold=3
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
  Train Loss: 1.6160, Train Acc: 40.77%
  Val Loss: 1.3709, Val Acc: 44.43%
  Best Val Acc: 44.43%
Epoch [2/50]
  Train Loss: 1.2035, Train Acc: 56.76%
  Val Loss: 1.6048, Val Acc: 48.43%
  Best Val Acc: 48.43%
Epoch [3/50]
  Train Loss: 1.0204, Train Acc: 65.02%
  Val Loss: 1.4878, Val Acc: 50.59%
  Best Val Acc: 50.59%
Epoch [4/50]
  Train Loss: 0.8733, Train Acc: 69.94%
  Val Loss: 1.5226, Val Acc: 51.57%
  Best Val Acc: 51.57%
Epoch [5/50]
  Train Loss: 0.7737, Train Acc: 73.07%
  Val Loss: 1.4307, Val Acc: 54.49%
  Best Val Acc: 54.49%
Epoch [6/50]
  Train Loss: 0.6977, Train Acc: 76.57%
  Val Loss: 1.6908, Val Acc: 49.84%
  Best Val Acc: 54.49%
Epoch [7/50]
  Train Loss: 0.6430, Train Acc: 78.92%
  Val Loss: 1.5395, Val Acc: 55.03%
  Best Val Acc: 55.03%
Epoch [8/50]
  Train Loss: 0.5355, Train Acc: 82.47%
  Val Loss: 1.0611, Val Acc: 64.43%
  Best Val Acc: 64.43%
Epoch [9/50]
  Train Loss: 0.4948, Train Acc: 83.99%
  Val Loss: 0.9524, Val Acc: 69.51%
  Best Val Acc: 69.51%
Epoch [10/50]
  Train Loss: 0.4659, Train Acc: 84.92%
  Val Loss: 0.9311, Val Acc: 67.89%
  Best Val Acc: 69.51%
Epoch [11/50]
  Train Loss: 0.4427, Train Acc: 85.70%
  Val Loss: 0.9963, Val Acc: 68.65%
  Best Val Acc: 69.51%
Epoch [12/50]
  Train Loss: 0.4150, Train Acc: 86.28%
  Val Loss: 1.3690, Val Acc: 68.97%
  Best Val Acc: 69.51%
Epoch [13/50]
  Train Loss: 0.3991, Train Acc: 87.36%
  Val Loss: 1.1176, Val Acc: 66.59%
  Best Val Acc: 69.51%
Epoch [14/50]
  Train Loss: 0.3796, Train Acc: 87.76%
  Val Loss: 1.0345, Val Acc: 66.59%
  Best Val Acc: 69.51%
Epoch [15/50]
  Train Loss: 0.3535, Train Acc: 88.38%
  Val Loss: 1.1153, Val Acc: 70.05%
  Best Val Acc: 70.05%
Epoch [16/50]
  Train Loss: 0.3540, Train Acc: 88.67%
  Val Loss: 1.2655, Val Acc: 62.49%
  Best Val Acc: 70.05%
Epoch [17/50]
  Train Loss: 0.2804, Train Acc: 91.10%
  Val Loss: 0.9812, Val Acc: 68.76%
  Best Val Acc: 70.05%
Epoch [18/50]
  Train Loss: 0.2690, Train Acc: 91.51%
  Val Loss: 1.0274, Val Acc: 70.05%
  Best Val Acc: 70.05%
Epoch [19/50]
  Train Loss: 0.2716, Train Acc: 91.09%
  Val Loss: 1.0336, Val Acc: 67.03%
  Best Val Acc: 70.05%
Epoch [20/50]
  Train Loss: 0.2487, Train Acc: 92.20%
  Val Loss: 1.2090, Val Acc: 71.46%
  Best Val Acc: 71.46%
Epoch [21/50]
  Train Loss: 0.2369, Train Acc: 92.30%
  Val Loss: 1.4189, Val Acc: 62.59%
  Best Val Acc: 71.46%
Epoch [22/50]
  Train Loss: 0.2346, Train Acc: 92.53%
  Val Loss: 1.3603, Val Acc: 64.22%
  Best Val Acc: 71.46%
Epoch [23/50]
  Train Loss: 0.2033, Train Acc: 93.24%
  Val Loss: 1.0578, Val Acc: 69.84%
  Best Val Acc: 71.46%
Epoch [24/50]
  Train Loss: 0.1947, Train Acc: 93.83%
  Val Loss: 0.9502, Val Acc: 72.22%
  Best Val Acc: 72.22%
Epoch [25/50]
  Train Loss: 0.1872, Train Acc: 93.85%
  Val Loss: 1.1131, Val Acc: 68.86%
  Best Val Acc: 72.22%
Epoch [26/50]
  Train Loss: 0.1831, Train Acc: 94.05%
  Val Loss: 1.0300, Val Acc: 70.92%
  Best Val Acc: 72.22%
Epoch [27/50]
  Train Loss: 0.1864, Train Acc: 93.96%
  Val Loss: 1.0800, Val Acc: 71.24%
  Best Val Acc: 72.22%
Epoch [28/50]
  Train Loss: 0.1762, Train Acc: 94.55%
  Val Loss: 1.1651, Val Acc: 70.16%
  Best Val Acc: 72.22%
Epoch [29/50]
  Train Loss: 0.1638, Train Acc: 94.89%
  Val Loss: 1.1189, Val Acc: 70.27%
  Best Val Acc: 72.22%
Epoch [30/50]
  Train Loss: 0.1542, Train Acc: 95.49%
  Val Loss: 1.1412, Val Acc: 71.35%
  Best Val Acc: 72.22%
Epoch [31/50]
  Train Loss: 0.1622, Train Acc: 94.88%
  Val Loss: 1.0925, Val Acc: 68.65%
  Best Val Acc: 72.22%
Epoch [32/50]
  Train Loss: 0.1516, Train Acc: 95.51%
  Val Loss: 1.1390, Val Acc: 70.27%
  Best Val Acc: 72.22%
Epoch [33/50]
  Train Loss: 0.1499, Train Acc: 95.28%
  Val Loss: 1.1645, Val Acc: 72.11%
  Best Val Acc: 72.22%
Epoch [34/50]
  Train Loss: 0.1501, Train Acc: 95.32%
  Val Loss: 1.0991, Val Acc: 70.16%
  Best Val Acc: 72.22%
Epoch [35/50]
  Train Loss: 0.1392, Train Acc: 95.60%
  Val Loss: 1.1434, Val Acc: 70.27%
  Best Val Acc: 72.22%
Epoch [36/50]
  Train Loss: 0.1446, Train Acc: 95.47%
  Val Loss: 1.0553, Val Acc: 71.57%
  Best Val Acc: 72.22%
Epoch [37/50]
  Train Loss: 0.1360, Train Acc: 96.00%
  Val Loss: 1.0300, Val Acc: 72.76%
  Best Val Acc: 72.76%
Epoch [38/50]
  Train Loss: 0.1378, Train Acc: 95.57%
  Val Loss: 1.1108, Val Acc: 70.16%
  Best Val Acc: 72.76%
Epoch [39/50]
  Train Loss: 0.1392, Train Acc: 95.61%
  Val Loss: 1.0624, Val Acc: 72.32%
  Best Val Acc: 72.76%
Epoch [40/50]
  Train Loss: 0.1324, Train Acc: 95.94%
  Val Loss: 1.1679, Val Acc: 69.30%
  Best Val Acc: 72.76%
Epoch [41/50]
  Train Loss: 0.1381, Train Acc: 95.70%
  Val Loss: 1.0653, Val Acc: 74.05%
  Best Val Acc: 74.05%
Epoch [42/50]
  Train Loss: 0.1281, Train Acc: 96.00%
  Val Loss: 1.0768, Val Acc: 73.08%
  Best Val Acc: 74.05%
Epoch [43/50]
  Train Loss: 0.1376, Train Acc: 95.88%
  Val Loss: 1.1173, Val Acc: 72.76%
  Best Val Acc: 74.05%
Epoch [44/50]
  Train Loss: 0.1275, Train Acc: 96.07%
  Val Loss: 1.0826, Val Acc: 71.57%
  Best Val Acc: 74.05%
Epoch [45/50]
  Train Loss: 0.1436, Train Acc: 95.58%
  Val Loss: 1.1825, Val Acc: 70.49%
  Best Val Acc: 74.05%
Epoch [46/50]
  Train Loss: 0.1288, Train Acc: 95.54%
  Val Loss: 1.1143, Val Acc: 71.03%
  Best Val Acc: 74.05%
Epoch [47/50]
  Train Loss: 0.1304, Train Acc: 95.93%
  Val Loss: 1.0979, Val Acc: 71.03%
  Best Val Acc: 74.05%
Epoch [48/50]
  Train Loss: 0.1352, Train Acc: 95.81%
  Val Loss: 1.1207, Val Acc: 70.81%
  Best Val Acc: 74.05%
Epoch [49/50]
  Train Loss: 0.1298, Train Acc: 95.88%
  Val Loss: 1.1407, Val Acc: 71.89%
  Best Val Acc: 74.05%
Epoch [50/50]
  Train Loss: 0.1200, Train Acc: 96.37%
  Val Loss: 1.1176, Val Acc: 71.89%
  Best Val Acc: 74.05%
  
print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.6160303824538484, 1.2034936500798672, 1.0203772654773993, 0.8733493707595615, 0.7736727732037185, 0.6977122237376117, 0.6430178355733189, 0.535547841852958, 0.4948177505797202, 0.4658994026003628, 0.4426800595647698, 0.41501763025555044, 0.3991314554843334, 0.3795774803590884, 0.35349178632054856, 0.3540240747495255, 0.2803623063335998, 0.268978745462971, 0.27159894984044614, 0.24868960339370944, 0.2368941249308783, 0.23457572024759896, 0.2032805886119604, 0.1947259126111455, 0.1872353979104429, 0.1830658424526043, 0.1863851167449574, 0.17619499882016706, 0.1638219457358942, 0.15421114295481816, 0.16221564304117764, 0.1515894729319379, 0.14991259605649415, 0.15006547008529988, 0.13924390181830718, 0.14464569897519067, 0.13601641577386528, 0.1377630791917375, 0.1392111395904367, 0.1324243769733184, 0.1381357279520721, 0.1281052175396626, 0.1375839812851964, 0.12747028976713026, 0.14357591995866884, 0.12875037999191416, 0.13043346843434447, 0.1352096044740409, 0.1297583756797494, 0.12003407283011105]
val_losses [1.3708736238808468, 1.6047821990374862, 1.487756507150058, 1.5226032343404046, 1.4307341678389187, 1.6908330156885345, 1.5394553799053718, 1.06113327525813, 0.9523604640672947, 0.9311339045906889, 0.9962990741277563, 1.3690367991040493, 1.1175820652780861, 1.0344577169623868, 1.1152537506202171, 1.2655228828561718, 0.9811848553604093, 1.027363713702251, 1.0336230225090324, 1.2090495925011306, 1.41894766302972, 1.3603167803636913, 1.0578155588230183, 0.9501761898462628, 1.1131276418936664, 1.0300251462593162, 1.0799985147755722, 1.1650781241598829, 1.1189422028717295, 1.1411992709698349, 1.0925272356333404, 1.1390390108371604, 1.1644933110681073, 1.0991331449998865, 1.143432897290793, 1.055323510141722, 1.0300091738202448, 1.1107766164530968, 1.0623526056778843, 1.16794842494459, 1.065294928206452, 1.0767959991534208, 1.1172875845483665, 1.082581333559135, 1.1824619508637437, 1.114304048812081, 1.0979139116945966, 1.1207258989713316, 1.140722186144056, 1.1175966900612773]
train_accs [40.77474892395983, 56.757532281205165, 65.02152080344332, 69.94261119081779, 73.0703012912482, 76.57101865136299, 78.92395982783357, 82.46771879483501, 83.98852223816355, 84.92109038737446, 85.6958393113343, 86.28407460545193, 87.36011477761836, 87.76183644189383, 88.37876614060258, 88.66571018651364, 91.10473457675754, 91.50645624103299, 91.09038737446198, 92.1951219512195, 92.29555236728838, 92.52510760401722, 93.24246771879484, 93.83070301291248, 93.84505021520803, 94.04591104734577, 93.95982783357245, 94.5480631276901, 94.89239598278336, 95.49497847919656, 94.8780487804878, 95.50932568149211, 95.27977044476327, 95.32281205164993, 95.59540889526542, 95.46628407460545, 95.99713055954089, 95.56671449067431, 95.60975609756098, 95.93974175035868, 95.6958393113343, 95.99713055954089, 95.88235294117646, 96.06886657101865, 95.58106169296987, 95.53802008608321, 95.92539454806312, 95.81061692969871, 95.88235294117646, 96.37015781922526]
val_accs [44.432432432432435, 48.432432432432435, 50.5945945945946, 51.567567567567565, 54.486486486486484, 49.83783783783784, 55.027027027027025, 64.43243243243244, 69.51351351351352, 67.89189189189189, 68.64864864864865, 68.97297297297297, 66.5945945945946, 66.5945945945946, 70.05405405405405, 62.486486486486484, 68.75675675675676, 70.05405405405405, 67.02702702702703, 71.45945945945945, 62.5945945945946, 64.21621621621621, 69.83783783783784, 72.21621621621621, 68.86486486486487, 70.91891891891892, 71.24324324324324, 70.16216216216216, 70.27027027027027, 71.35135135135135, 68.64864864864865, 70.27027027027027, 72.10810810810811, 70.16216216216216, 70.27027027027027, 71.56756756756756, 72.75675675675676, 70.16216216216216, 72.32432432432432, 69.29729729729729, 74.05405405405405, 73.08108108108108, 72.75675675675676, 71.56756756756756, 70.48648648648648, 71.02702702702703, 71.02702702702703, 70.8108108108108, 71.89189189189189, 71.89189189189189]


