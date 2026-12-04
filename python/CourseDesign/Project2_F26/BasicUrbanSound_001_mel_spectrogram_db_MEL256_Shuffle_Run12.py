Basic UrbanSound 001, mel_spectrogram_db_MEL128_Shuffle_Run12
Extend audio by repetition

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
import matplotlib.pyplot as plt

# Urban sound classes
CLASS_MAPPING = [
    'air_conditioner', 'car_horn', 'children_playing', 'dog_bark',
    'drilling', 'engine_idling', 'gun_shot', 'jackhammer',
    'siren', 'street_music'
]

# Parameters
BATCH_SIZE = 32
#BATCH_SIZE = 128
N_MELS = 128
#N_MELS = 256

ANNOTATIONS_FILE = "UrbanSound8K/metadata/UrbanSound8K.csv"
AUDIO_DIR = "UrbanSound8K/audio"
SAMPLE_RATE = 22050
#NUM_SAMPLES = 44100   # 2 sec at 22050 Hz
NUM_SAMPLES = 88200   # 4 sec at 22050 Hz

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

Using device: cpu

# Instantiate datasets and dataloaders
    
# Define transformation (Spectrogram)
spectrogram_transform = T.Spectrogram(
        n_fft=128,
        hop_length=512,
        normalized=True
)

spectrogram_transform_db = torch.nn.Sequential(
    T.Spectrogram(
        n_fft=256,
        hop_length=512,
        normalized=True
    ),
    T.AmplitudeToDB(top_db=80.0)
)

mel_spectrogram = T.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=2048,
        hop_length=512,
        n_mels=N_MELS
)

mel_spectrogram_db = torch.nn.Sequential(
    T.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=2048,
        #n_fft=4096,
        #hop_length=256,
        hop_length=512,
        n_mels=N_MELS
        ),
    T.AmplitudeToDB(top_db=80.0)
)

# Create dataset for folds 1,2,3,4,5,6,7,8 (training)
train_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    #transformation=spectrogram_transform,
    #transformation=spectrogram_transform_db,
    #transformation=mel_spectrogram,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    fold=[1,2,3,4,5,6,7,8]
    #fold=[3,4,5,6,7,8,9,10]
)

# Create dataset for fold 10 (validating)
val_dataset = UrbanSoundDataset(
    annotations_file=ANNOTATIONS_FILE,
    audio_dir=AUDIO_DIR,
    #transformation=spectrogram_transform,
    #transformation=spectrogram_transform_db,
    #transformation=mel_spectrogram,
    transformation=mel_spectrogram_db,
    target_sample_rate=SAMPLE_RATE,
    num_samples=NUM_SAMPLES,
    fold=10
    #fold=1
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

# Define Convolutional Neural Network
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

# Train and validate function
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

# Initialize the model

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')
    
# Initialize model
model = UrbanSoundCNN(n_mels=N_MELS, n_classes=len(CLASS_MAPPING))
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
#summary(model, (128, 173))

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

# Train the model
train_losses, val_losses, train_accs, val_accs = train_model(model, train_loader, val_loader, device, 50)

Epoch [1/50]
  Train Loss: 1.6904, Train Acc: 37.15%
  Val Loss: 1.2637, Val Acc: 51.85%
  Best Val Acc: 51.85%
Epoch [2/50]
  Train Loss: 1.2811, Train Acc: 53.68%
  Val Loss: 1.6758, Val Acc: 41.94%
  Best Val Acc: 51.85%
Epoch [3/50]
  Train Loss: 1.0552, Train Acc: 62.59%
  Val Loss: 1.2428, Val Acc: 52.21%
  Best Val Acc: 52.21%
Epoch [4/50]
  Train Loss: 0.9117, Train Acc: 68.58%
  Val Loss: 1.0993, Val Acc: 63.20%
  Best Val Acc: 63.20%
Epoch [5/50]
  Train Loss: 0.7968, Train Acc: 72.93%
  Val Loss: 1.7748, Val Acc: 42.89%
  Best Val Acc: 63.20%
Epoch [6/50]
  Train Loss: 0.7243, Train Acc: 75.65%
  Val Loss: 0.8365, Val Acc: 68.22%
  Best Val Acc: 68.22%
Epoch [7/50]
  Train Loss: 0.6524, Train Acc: 78.53%
  Val Loss: 0.7344, Val Acc: 73.95%
  Best Val Acc: 73.95%
Epoch [8/50]
  Train Loss: 0.6109, Train Acc: 79.40%
  Val Loss: 1.4469, Val Acc: 60.93%
  Best Val Acc: 73.95%
Epoch [9/50]
  Train Loss: 0.5740, Train Acc: 81.31%
  Val Loss: 0.7925, Val Acc: 71.09%
  Best Val Acc: 73.95%
Epoch [10/50]
  Train Loss: 0.5161, Train Acc: 82.71%
  Val Loss: 1.0991, Val Acc: 67.86%
  Best Val Acc: 73.95%
Epoch [11/50]
  Train Loss: 0.4943, Train Acc: 83.91%
  Val Loss: 1.0613, Val Acc: 67.26%
  Best Val Acc: 73.95%
Epoch [12/50]
  Train Loss: 0.4528, Train Acc: 85.38%
  Val Loss: 0.8984, Val Acc: 73.24%
  Best Val Acc: 73.95%
Epoch [13/50]
  Train Loss: 0.4228, Train Acc: 85.90%
  Val Loss: 0.9184, Val Acc: 71.80%
  Best Val Acc: 73.95%
Epoch [14/50]
  Train Loss: 0.3264, Train Acc: 89.76%
  Val Loss: 0.8664, Val Acc: 72.64%
  Best Val Acc: 73.95%
Epoch [15/50]
  Train Loss: 0.2971, Train Acc: 90.39%
  Val Loss: 0.6610, Val Acc: 79.09%
  Best Val Acc: 79.09%
Epoch [16/50]
  Train Loss: 0.3038, Train Acc: 90.22%
  Val Loss: 0.7296, Val Acc: 77.54%
  Best Val Acc: 79.09%
Epoch [17/50]
  Train Loss: 0.2796, Train Acc: 90.66%
  Val Loss: 0.6803, Val Acc: 76.82%
  Best Val Acc: 79.09%
Epoch [18/50]
  Train Loss: 0.2714, Train Acc: 91.28%
  Val Loss: 0.7457, Val Acc: 75.99%
  Best Val Acc: 79.09%
Epoch [19/50]
  Train Loss: 0.2464, Train Acc: 91.95%
  Val Loss: 0.7065, Val Acc: 79.21%
  Best Val Acc: 79.21%
Epoch [20/50]
  Train Loss: 0.2347, Train Acc: 92.57%
  Val Loss: 0.8104, Val Acc: 75.27%
  Best Val Acc: 79.21%
Epoch [21/50]
  Train Loss: 0.2332, Train Acc: 92.34%
  Val Loss: 1.0598, Val Acc: 74.31%
  Best Val Acc: 79.21%
Epoch [22/50]
  Train Loss: 0.2033, Train Acc: 93.29%
  Val Loss: 0.6774, Val Acc: 81.36%
  Best Val Acc: 81.36%
Epoch [23/50]
  Train Loss: 0.1801, Train Acc: 94.50%
  Val Loss: 0.7650, Val Acc: 80.76%
  Best Val Acc: 81.36%
Epoch [24/50]
  Train Loss: 0.1703, Train Acc: 94.11%
  Val Loss: 0.7202, Val Acc: 78.97%
  Best Val Acc: 81.36%
Epoch [25/50]
  Train Loss: 0.1691, Train Acc: 94.42%
  Val Loss: 0.7353, Val Acc: 78.97%
  Best Val Acc: 81.36%
Epoch [26/50]
  Train Loss: 0.1617, Train Acc: 94.80%
  Val Loss: 0.8070, Val Acc: 81.00%
  Best Val Acc: 81.36%
Epoch [27/50]
  Train Loss: 0.1561, Train Acc: 94.96%
  Val Loss: 0.6767, Val Acc: 83.15%
  Best Val Acc: 83.15%
Epoch [28/50]
  Train Loss: 0.1466, Train Acc: 95.20%
  Val Loss: 0.6883, Val Acc: 81.60%
  Best Val Acc: 83.15%
Epoch [29/50]
  Train Loss: 0.1180, Train Acc: 96.28%
  Val Loss: 0.6697, Val Acc: 82.56%
  Best Val Acc: 83.15%
Epoch [30/50]
  Train Loss: 0.1283, Train Acc: 95.96%
  Val Loss: 0.7394, Val Acc: 80.88%
  Best Val Acc: 83.15%
Epoch [31/50]
  Train Loss: 0.1233, Train Acc: 96.02%
  Val Loss: 0.8010, Val Acc: 80.17%
  Best Val Acc: 83.15%
Epoch [32/50]
  Train Loss: 0.1231, Train Acc: 96.26%
  Val Loss: 0.7059, Val Acc: 79.69%
  Best Val Acc: 83.15%
Epoch [33/50]
  Train Loss: 0.1177, Train Acc: 96.21%
  Val Loss: 0.7710, Val Acc: 79.33%
  Best Val Acc: 83.15%
Epoch [34/50]
  Train Loss: 0.1117, Train Acc: 96.54%
  Val Loss: 0.7378, Val Acc: 80.76%
  Best Val Acc: 83.15%
Epoch [35/50]
  Train Loss: 0.1036, Train Acc: 96.50%
  Val Loss: 0.8170, Val Acc: 80.76%
  Best Val Acc: 83.15%
Epoch [36/50]
  Train Loss: 0.1040, Train Acc: 96.41%
  Val Loss: 0.8185, Val Acc: 80.05%
  Best Val Acc: 83.15%
Epoch [37/50]
  Train Loss: 0.1110, Train Acc: 96.43%
  Val Loss: 0.8430, Val Acc: 80.53%
  Best Val Acc: 83.15%
Epoch [38/50]
  Train Loss: 0.1035, Train Acc: 96.64%
  Val Loss: 0.7468, Val Acc: 80.53%
  Best Val Acc: 83.15%
Epoch [39/50]
  Train Loss: 0.1021, Train Acc: 96.74%
  Val Loss: 0.7138, Val Acc: 81.84%
  Best Val Acc: 83.15%
Epoch [40/50]
  Train Loss: 0.1003, Train Acc: 96.77%
  Val Loss: 0.7718, Val Acc: 80.88%
  Best Val Acc: 83.15%
Epoch [41/50]
  Train Loss: 0.1020, Train Acc: 96.67%
  Val Loss: 0.8250, Val Acc: 80.17%
  Best Val Acc: 83.15%
Epoch [42/50]
  Train Loss: 0.0962, Train Acc: 96.78%
  Val Loss: 0.7831, Val Acc: 81.00%
  Best Val Acc: 83.15%
Epoch [43/50]
  Train Loss: 0.0956, Train Acc: 97.06%
  Val Loss: 0.8038, Val Acc: 80.88%
  Best Val Acc: 83.15%
Epoch [44/50]
  Train Loss: 0.0894, Train Acc: 97.16%
  Val Loss: 0.8504, Val Acc: 80.41%
  Best Val Acc: 83.15%
Epoch [45/50]
  Train Loss: 0.0880, Train Acc: 97.16%
  Val Loss: 0.8743, Val Acc: 80.88%
  Best Val Acc: 83.15%
Epoch [46/50]
  Train Loss: 0.0904, Train Acc: 97.01%
  Val Loss: 0.8659, Val Acc: 80.53%
  Best Val Acc: 83.15%
Epoch [47/50]
  Train Loss: 0.0953, Train Acc: 96.99%
  Val Loss: 0.7656, Val Acc: 82.32%
  Best Val Acc: 83.15%
Epoch [48/50]
  Train Loss: 0.0883, Train Acc: 97.12%
  Val Loss: 0.7816, Val Acc: 81.36%
  Best Val Acc: 83.15%
Epoch [49/50]
  Train Loss: 0.0930, Train Acc: 97.01%
  Val Loss: 0.7901, Val Acc: 81.60%
  Best Val Acc: 83.15%
Epoch [50/50]
  Train Loss: 0.0926, Train Acc: 96.93%
  Val Loss: 0.7889, Val Acc: 80.88%
  Best Val Acc: 83.15%
  
print(f"train_losses {train_losses}")
print(f"val_losses {val_losses}")
print(f"train_accs {train_accs}")
print(f"val_accs {val_accs}")

train_losses [1.690420022955886, 1.2810831706266146, 1.055202365727038, 0.9116971563917022, 0.79677298530802, 0.72428729083087, 0.6523990490146585, 0.6108661635636209, 0.5739898552094493, 0.5160521645400975, 0.4943331808925749, 0.4528101094671198, 0.4228442025345725, 0.32637909363518963, 0.2970932019152888, 0.3037920797092689, 0.27957222966460493, 0.2714055901359733, 0.24637890504757026, 0.23473625175386398, 0.23323412850364908, 0.20329834321127818, 0.18013233153216607, 0.17025111865688553, 0.1690804597393081, 0.16172839608043432, 0.15605390263587102, 0.1466152951255575, 0.11803415065069121, 0.12833777759727594, 0.12331026589900658, 0.12307772797591111, 0.11770629133559293, 0.11167232661617098, 0.10355043410415854, 0.10399301570781448, 0.11100532199247731, 0.10353882862087171, 0.10208445460418122, 0.10029016349984853, 0.10203894055322618, 0.09620512640607115, 0.09562528150802192, 0.08941985253739666, 0.08804616694305059, 0.09039815938150561, 0.09531203841345871, 0.08827230553688095, 0.09303322680260953, 0.09258621355921433]
val_losses [1.2636826855164986, 1.6758204553000353, 1.2427783338008103, 1.0992809306071312, 1.7748387073300331, 0.8364830731793687, 0.7344365015074059, 1.4469451912575297, 0.7924760317912808, 1.0990626315275829, 1.0612785273610994, 0.898387785035151, 0.9183697413515162, 0.8663873448278065, 0.6609835948933054, 0.7295587646119572, 0.6803065049979422, 0.7456618122997936, 0.7065072366450396, 0.8103906157969808, 1.0597962146555935, 0.6773877649274828, 0.7650399615522474, 0.720209395761938, 0.7353303957971986, 0.8070033265243249, 0.6767204515549734, 0.6882546636344934, 0.6697438374308318, 0.7394473332290848, 0.8009533631999081, 0.7059365910029521, 0.7709884515842768, 0.7378029077684645, 0.816978524611504, 0.81851713570197, 0.8430453427286854, 0.7468301627819461, 0.7138453152427381, 0.7717978683929821, 0.8250415283837356, 0.7830607078676285, 0.8038097338630231, 0.8503723837256311, 0.8743489976655433, 0.8658681387411585, 0.7655912905918538, 0.7815832942907475, 0.790087249205465, 0.7888717113614634]
train_accs [37.15214013278712, 53.67989829071903, 62.59358666478316, 68.5831332109055, 72.93403023025851, 75.64627772284221, 78.52804068371239, 79.40387060319254, 81.31091962141545, 82.70942223477893, 83.91015680180817, 85.37929086029101, 85.90196355417432, 89.75844045769176, 90.39412346376606, 90.22460799547959, 90.66252295521966, 91.2840796722701, 91.94801525639214, 92.56957197344258, 92.3435513490606, 93.29001271366012, 94.50487356971324, 94.10933747704478, 94.42011583557, 94.80152563921457, 94.95691481847719, 95.19706173188304, 96.28478598672129, 95.9598813391722, 96.0163864952677, 96.25653340867355, 96.21415454160191, 96.539059189151, 96.49668032207938, 96.41192258793615, 96.42604887696002, 96.63794321231812, 96.73682723548524, 96.76507981353298, 96.66619579036588, 96.77920610255686, 97.06173188303433, 97.16061590620144, 97.16061590620144, 97.00522672693883, 96.99110043791497, 97.11823703912982, 97.00522672693883, 96.93459528181947]
val_accs [51.851851851851855, 41.935483870967744, 52.210274790919954, 63.20191158900836, 42.89127837514934, 68.21983273596177, 73.95459976105137, 60.93189964157706, 71.08721624850656, 67.86140979689367, 67.26403823178016, 73.23775388291517, 71.80406212664278, 72.64038231780167, 79.09199522102747, 77.53882915173237, 76.82198327359617, 75.98566308243727, 79.21146953405018, 75.26881720430107, 74.31302270011948, 81.36200716845879, 80.76463560334528, 78.97252090800478, 78.97252090800478, 81.00358422939068, 83.15412186379929, 81.60095579450419, 82.55675029868578, 80.88410991636798, 80.16726403823178, 79.68936678614098, 79.33094384707287, 80.76463560334528, 80.76463560334528, 80.04778972520909, 80.52568697729988, 80.52568697729988, 81.83990442054959, 80.88410991636798, 80.16726403823178, 81.00358422939068, 80.88410991636798, 80.40621266427718, 80.88410991636798, 80.52568697729988, 82.31780167264039, 81.36200716845879, 81.60095579450419, 80.88410991636798]












