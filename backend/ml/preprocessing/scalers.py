from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class Scaler:
    """Standardizes features. Must be fit on training rows only."""

    mean: np.ndarray
    std: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)

    def to_json(self) -> Dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @staticmethod
    def from_json(data: Dict) -> "Scaler":
        return Scaler(
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
        )

    @staticmethod
    def fit(X: np.ndarray, eps: float = 1e-6) -> "Scaler":
        X = X.astype(np.float64)
        std = X.std(axis=0)
        # avoid divide-by-zero on constant columns
        return Scaler(mean=X.mean(axis=0), std=np.where(std < eps, 1.0, std))
