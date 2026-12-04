import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightweightCNN(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 16),   # [B, 1, 64, 297] -> [B, 16, 32, 148]
            ConvBlock(16, 32),  # [B, 16, 32, 148] -> [B, 32, 16, 74]
            ConvBlock(32, 64),  # [B, 32, 16, 74] -> [B, 64, 8, 37]
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))  # -> [B, 64, 1, 1]
        self.classifier = nn.Sequential(
            nn.Flatten(),       # -> [B, 64]
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        return self.classifier(x)


# Example usage with your input shape [1, 64, 297]
if __name__ == "__main__":
    model = LightweightCNN(n_classes=10)
    dummy_input = torch.randn(8, 1, 64, 297)  # Batch size of 8
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")    # [8, 10]

