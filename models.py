"""Model architectures, copied from the thesis notebook (sections 7 and 8).
EfficientNet-B0 is built with weights=None: our own trained weights are loaded afterwards."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=(64, 128, 256, 512)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)
        c = in_channels
        for f in features:
            self.downs.append(DoubleConv(c, f))
            c = f
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(f * 2, f))
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for i, skip in enumerate(reversed(skips)):
            x = self.ups[2 * i](x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = self.ups[2 * i + 1](torch.cat([skip, x], dim=1))
        return self.final_conv(x)


class ClinicalMLP(nn.Module):
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, out_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class MultimodalClassifier(nn.Module):
    def __init__(self, clinical_dim):
        super().__init__()
        backbone = models.efficientnet_b0(weights=None)
        self.image_features = backbone.features
        self.image_pool = nn.AdaptiveAvgPool2d(1)
        self.image_proj = nn.Sequential(nn.Linear(1280, 128), nn.ReLU(), nn.Dropout(0.2))
        self.clinical_branch = ClinicalMLP(clinical_dim, out_dim=64)
        self.classifier = nn.Sequential(
            nn.Linear(192, 64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, 1),
        )
        self.gradcam_target_layer = self.image_features[-1]

    def forward(self, img, clinical):
        feat = self.image_features(img)
        pooled = self.image_pool(feat).flatten(1)
        img_vec = self.image_proj(pooled)
        clin_vec = self.clinical_branch(clinical)
        return self.classifier(torch.cat([img_vec, clin_vec], dim=1)).squeeze(1)
