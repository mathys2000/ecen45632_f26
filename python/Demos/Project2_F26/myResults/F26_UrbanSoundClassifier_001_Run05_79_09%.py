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
    fold=[1,2,3,5,6,7,8,9]
)

# Create dataset for fold 9 (validating)
# Create dataset for fold 1 (validating)
# Create dataset for fold 2 (validating)
# Create dataset for fold 3 (validating)
# Create dataset for fold 4 (validating)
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
    fold=4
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
  Train Loss: 1.6668, Train Acc: 38.25%
  Val Loss: 1.4552, Val Acc: 45.15%
  Best Val Acc: 45.15%
Epoch [2/50]
  Train Loss: 1.2446, Train Acc: 54.79%
  Val Loss: 1.3323, Val Acc: 55.25%
  Best Val Acc: 55.25%
Epoch [3/50]
  Train Loss: 1.0688, Train Acc: 62.93%
  Val Loss: 1.2444, Val Acc: 54.75%
  Best Val Acc: 55.25%
Epoch [4/50]
  Train Loss: 0.9521, Train Acc: 66.92%
  Val Loss: 1.0357, Val Acc: 60.61%
  Best Val Acc: 60.61%
Epoch [5/50]
  Train Loss: 0.8256, Train Acc: 71.66%
  Val Loss: 1.5021, Val Acc: 51.21%
  Best Val Acc: 60.61%
Epoch [6/50]
  Train Loss: 0.7704, Train Acc: 73.56%
  Val Loss: 1.6271, Val Acc: 54.24%
  Best Val Acc: 60.61%
Epoch [7/50]
  Train Loss: 0.6849, Train Acc: 77.15%
  Val Loss: 1.3082, Val Acc: 62.12%
  Best Val Acc: 62.12%
Epoch [8/50]
  Train Loss: 0.6601, Train Acc: 78.03%
  Val Loss: 1.2194, Val Acc: 62.22%
  Best Val Acc: 62.22%
Epoch [9/50]
  Train Loss: 0.5942, Train Acc: 80.36%
  Val Loss: 0.9353, Val Acc: 70.61%
  Best Val Acc: 70.61%
Epoch [10/50]
  Train Loss: 0.5215, Train Acc: 83.32%
  Val Loss: 1.3160, Val Acc: 63.84%
  Best Val Acc: 70.61%
Epoch [11/50]
  Train Loss: 0.4926, Train Acc: 84.19%
  Val Loss: 0.8281, Val Acc: 71.82%
  Best Val Acc: 71.82%
Epoch [12/50]
  Train Loss: 0.4558, Train Acc: 85.30%
  Val Loss: 0.8707, Val Acc: 70.81%
  Best Val Acc: 71.82%
Epoch [13/50]
  Train Loss: 0.4277, Train Acc: 85.63%
  Val Loss: 1.0464, Val Acc: 68.79%
  Best Val Acc: 71.82%
Epoch [14/50]
  Train Loss: 0.4165, Train Acc: 86.39%
  Val Loss: 0.8640, Val Acc: 74.55%
  Best Val Acc: 74.55%
Epoch [15/50]
  Train Loss: 0.3853, Train Acc: 87.08%
  Val Loss: 1.1336, Val Acc: 66.87%
  Best Val Acc: 74.55%
Epoch [16/50]
  Train Loss: 0.3694, Train Acc: 88.28%
  Val Loss: 1.0670, Val Acc: 73.64%
  Best Val Acc: 74.55%
Epoch [17/50]
  Train Loss: 0.3484, Train Acc: 88.86%
  Val Loss: 1.4841, Val Acc: 56.57%
  Best Val Acc: 74.55%
Epoch [18/50]
  Train Loss: 0.2821, Train Acc: 91.05%
  Val Loss: 0.7801, Val Acc: 75.35%
  Best Val Acc: 75.35%
Epoch [19/50]
  Train Loss: 0.2332, Train Acc: 92.44%
  Val Loss: 0.9831, Val Acc: 70.30%
  Best Val Acc: 75.35%
Epoch [20/50]
  Train Loss: 0.2315, Train Acc: 92.30%
  Val Loss: 0.9913, Val Acc: 73.33%
  Best Val Acc: 75.35%
Epoch [21/50]
  Train Loss: 0.2307, Train Acc: 92.64%
  Val Loss: 0.8428, Val Acc: 75.66%
  Best Val Acc: 75.66%
Epoch [22/50]
  Train Loss: 0.2171, Train Acc: 92.90%
  Val Loss: 0.8491, Val Acc: 76.46%
  Best Val Acc: 76.46%
Epoch [23/50]
  Train Loss: 0.2142, Train Acc: 93.08%
  Val Loss: 0.9546, Val Acc: 70.71%
  Best Val Acc: 76.46%
Epoch [24/50]
  Train Loss: 0.2006, Train Acc: 93.35%
  Val Loss: 1.2212, Val Acc: 68.69%
  Best Val Acc: 76.46%
Epoch [25/50]
  Train Loss: 0.1715, Train Acc: 94.80%
  Val Loss: 0.7378, Val Acc: 76.16%
  Best Val Acc: 76.46%
Epoch [26/50]
  Train Loss: 0.1548, Train Acc: 95.26%
  Val Loss: 0.8646, Val Acc: 74.04%
  Best Val Acc: 76.46%
Epoch [27/50]
  Train Loss: 0.1439, Train Acc: 95.55%
  Val Loss: 1.0791, Val Acc: 73.74%
  Best Val Acc: 76.46%
Epoch [28/50]
  Train Loss: 0.1395, Train Acc: 95.70%
  Val Loss: 0.8251, Val Acc: 74.85%
  Best Val Acc: 76.46%
Epoch [29/50]
  Train Loss: 0.1438, Train Acc: 95.48%
  Val Loss: 0.8563, Val Acc: 78.48%
  Best Val Acc: 78.48%
Epoch [30/50]
  Train Loss: 0.1296, Train Acc: 95.81%
  Val Loss: 1.1774, Val Acc: 68.38%
  Best Val Acc: 78.48%
Epoch [31/50]
  Train Loss: 0.1247, Train Acc: 95.92%
  Val Loss: 0.8545, Val Acc: 78.18%
  Best Val Acc: 78.48%
Epoch [32/50]
  Train Loss: 0.1188, Train Acc: 96.03%
  Val Loss: 0.9948, Val Acc: 74.75%
  Best Val Acc: 78.48%
Epoch [33/50]
  Train Loss: 0.1067, Train Acc: 96.48%
  Val Loss: 0.7216, Val Acc: 78.89%
  Best Val Acc: 78.89%
Epoch [34/50]
  Train Loss: 0.1043, Train Acc: 96.64%
  Val Loss: 0.7571, Val Acc: 79.09%
  Best Val Acc: 79.09%
Epoch [35/50]
  Train Loss: 0.1008, Train Acc: 96.77%
  Val Loss: 0.8639, Val Acc: 76.77%
  Best Val Acc: 79.09%
Epoch [36/50]
  Train Loss: 0.1002, Train Acc: 96.78%
  Val Loss: 0.7817, Val Acc: 77.68%
  Best Val Acc: 79.09%
Epoch [37/50]
  Train Loss: 0.0890, Train Acc: 97.13%
  Val Loss: 1.0971, Val Acc: 74.44%
  Best Val Acc: 79.09%
Epoch [38/50]
  Train Loss: 0.0912, Train Acc: 96.97%
  Val Loss: 1.0143, Val Acc: 75.56%
  Best Val Acc: 79.09%
Epoch [39/50]
  Train Loss: 0.1011, Train Acc: 96.87%
  Val Loss: 0.8982, Val Acc: 78.08%
  Best Val Acc: 79.09%
Epoch [40/50]
  Train Loss: 0.0832, Train Acc: 97.54%
  Val Loss: 0.9499, Val Acc: 75.86%
  Best Val Acc: 79.09%
Epoch [41/50]
  Train Loss: 0.0774, Train Acc: 97.41%
  Val Loss: 0.9431, Val Acc: 75.25%
  Best Val Acc: 79.09%
Epoch [42/50]
  Train Loss: 0.0776, Train Acc: 97.73%
  Val Loss: 0.9059, Val Acc: 76.46%
  Best Val Acc: 79.09%
Epoch [43/50]
  Train Loss: 0.0878, Train Acc: 97.16%
  Val Loss: 0.8265, Val Acc: 78.69%
  Best Val Acc: 79.09%
Epoch [44/50]
  Train Loss: 0.0734, Train Acc: 97.65%
  Val Loss: 0.9159, Val Acc: 75.56%
  Best Val Acc: 79.09%
Epoch [45/50]
  Train Loss: 0.0807, Train Acc: 97.34%
  Val Loss: 0.9431, Val Acc: 76.57%
  Best Val Acc: 79.09%
Epoch [46/50]
  Train Loss: 0.0765, Train Acc: 97.41%
  Val Loss: 0.9355, Val Acc: 76.87%
  Best Val Acc: 79.09%
Epoch [47/50]
  Train Loss: 0.0781, Train Acc: 97.44%
  Val Loss: 0.9069, Val Acc: 77.88%
  Best Val Acc: 79.09%
Epoch [48/50]
  Train Loss: 0.0753, Train Acc: 97.71%
  Val Loss: 0.9338, Val Acc: 77.07%
  Best Val Acc: 79.09%
Epoch [49/50]
  Train Loss: 0.0739, Train Acc: 97.60%
  Val Loss: 1.0161, Val Acc: 76.67%
  Best Val Acc: 79.09%
Epoch [50/50]
  Train Loss: 0.0706, Train Acc: 97.58%
  Val Loss: 0.9479, Val Acc: 76.06%
  Best Val Acc: 79.09%

print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.6667770931014307, 1.244603705075052, 1.0688226802481546, 0.9521156640516387, 0.8256263923313882, 0.7704129392902056, 0.6849234700202942, 0.6601339348902305, 0.59420262525479, 0.5215206084152063, 0.4925557629860662, 0.45576219267591284, 0.4276768249218111, 0.4164930440623451, 0.385295908001286, 0.3694326301553735, 0.3484096760620122, 0.28213826651443485, 0.23321420939087315, 0.2315210990642232, 0.23072591011791868, 0.21705841635250384, 0.21417388871864038, 0.20055154103923728, 0.17146904480264144, 0.1548465798539972, 0.14385699557519896, 0.13950345323731503, 0.14382098485819167, 0.12961031985469162, 0.12466709714175926, 0.11880921750950317, 0.10668460738789118, 0.10433094260817463, 0.10082044803399455, 0.10015490978494873, 0.0889826289063354, 0.0911765315104276, 0.10111511609499792, 0.08324789019254106, 0.07740121834514732, 0.07756775923944251, 0.0878364596757348, 0.07337317491571109, 0.08067541720595693, 0.07648373807401017, 0.07812497449426532, 0.07533900772169647, 0.07391922949399385, 0.07061265532737943]
val_losses [1.455219562976591, 1.3322593089072936, 1.244402078130553, 1.0356916150739115, 1.5021312813605032, 1.6271132773930026, 1.3082304058536407, 1.2193782776594162, 0.9352902851232718, 1.315966223516772, 0.828107206090804, 0.8707248554715226, 1.0464282121148802, 0.864041750139046, 1.1336074043365736, 1.0670284712236495, 1.4841385853416738, 0.780059945318968, 0.9831140171135625, 0.9913078127579102, 0.8428314111097867, 0.8490687040612102, 0.9545708624232981, 1.2211717018527128, 0.737825948065297, 0.8645993943115876, 1.0791077558552065, 0.8250897118160802, 0.8562669864585323, 1.1774353892241995, 0.8545376562228005, 0.9948472554885572, 0.7215945507970548, 0.7570887239229295, 0.8638597284894316, 0.781744841546301, 1.097135593333552, 1.0143251126301625, 0.8981771893318622, 0.9498986749639434, 0.9431081054912459, 0.9058740044673604, 0.826526987182367, 0.915879191477753, 0.9431346244584289, 0.9354942851669846, 0.9069284856649896, 0.9337556664381297, 1.0160934080279642, 0.9478500634431839]
train_accs [38.247646632874726, 54.786386676321506, 62.92541636495293, 66.92251991310644, 71.65821868211441, 73.55539464156408, 77.14699493120926, 78.03041274438813, 80.362056480811, 83.31643736422882, 84.18537291817523, 85.30050687907314, 85.63359884141926, 86.38667632150616, 87.08182476466328, 88.28385228095583, 88.86314265025344, 91.04996379435192, 92.44026068066619, 92.29543808834178, 92.64301230992035, 92.90369297610427, 93.07748008689356, 93.35264301230993, 94.80086893555395, 95.26430123099203, 95.55394641564084, 95.69876900796524, 95.48153511947864, 95.81462708182477, 95.91600289645184, 96.03186097031137, 96.48081100651702, 96.64011585807386, 96.77045619116582, 96.78493845039826, 97.13251267197683, 96.97320782041999, 96.87183200579291, 97.53801593048516, 97.4076755973932, 97.72628530050687, 97.16147719044172, 97.65387400434467, 97.33526430123099, 97.4076755973932, 97.43664011585807, 97.71180304127444, 97.59594496741492, 97.58146270818247]
val_accs [45.15151515151515, 55.25252525252525, 54.74747474747475, 60.60606060606061, 51.21212121212121, 54.24242424242424, 62.121212121212125, 62.22222222222222, 70.60606060606061, 63.83838383838384, 71.81818181818181, 70.8080808080808, 68.78787878787878, 74.54545454545455, 66.86868686868686, 73.63636363636364, 56.56565656565657, 75.35353535353535, 70.3030303030303, 73.33333333333333, 75.65656565656566, 76.46464646464646, 70.70707070707071, 68.68686868686869, 76.16161616161617, 74.04040404040404, 73.73737373737374, 74.84848484848484, 78.48484848484848, 68.38383838383838, 78.18181818181819, 74.74747474747475, 78.88888888888889, 79.0909090909091, 76.76767676767676, 77.67676767676768, 74.44444444444444, 75.55555555555556, 78.08080808080808, 75.85858585858585, 75.25252525252525, 76.46464646464646, 78.68686868686869, 75.55555555555556, 76.56565656565657, 76.86868686868686, 77.87878787878788, 77.07070707070707, 76.66666666666667, 76.06060606060606]


