from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class MLPRegressor(nn.Module):
    """Feed-forward network that outputs one number: projected fantasy points."""

    def __init__(self, in_dim: int, hidden: List[int], dropout: float = 0.15):
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
