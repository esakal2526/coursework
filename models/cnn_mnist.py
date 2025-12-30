# models/cnn_mnist.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        # ---- Feature extractor ----
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
        )

        # ---- Last conv block (for Grad-CAM) ----
        self.last_conv = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # ---- Global Average Pooling ----
        self.gap = nn.AdaptiveAvgPool2d(1)

        # ---- Classifier ----
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = F.relu(self.last_conv(x))
        x = self.gap(x)          # [B, 128, 1, 1]
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x