# model3.py
"""
TARGET:
  - ≤8,000 params; add a **dilated 3x3 (d=2)** late for a cheap RF bump.
  - Consistent ≥99.4% in last few epochs within ≤15 epochs.
RESULT: (fill after run)
  - Best test accuracy: __.__%
  - Last-3 epoch test accuracy all ≥ 99.4%?: Yes/No
ANALYSIS: (write after run)
  - Proven layout: 8→12 → pool → 12→16 → pool → dilated16 → 1×1→10 → GAP.
"""
import torch.nn as nn

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

class Model_3(nn.Module):
    def __init__(self, p_drop: float = 0.05):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU(inplace=True),
            nn.Conv2d(8,12,3, padding=1, bias=False), nn.BatchNorm2d(12), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout(p_drop),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(12,12,3, padding=1, bias=False), nn.BatchNorm2d(12), nn.ReLU(inplace=True),
            nn.Conv2d(12,16,3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout(p_drop),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(16,16,3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(16,10,1, bias=False)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.head(x)
        x = self.gap(x).squeeze(-1).squeeze(-1)
        return x
