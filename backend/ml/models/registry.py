"""Loads every trained model once and keeps it in memory."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from ml.features.pipeline import POS_BUILDERS
from ml.models.mlp import MLPRegressor
from ml.preprocessing.scalers import Scaler
from ml.utils.io import FORMATS, MODELS_DIR, POSITIONS, SCHEMAS_DIR


class ModelArtifactError(RuntimeError):
    """A model file is missing or does not match the current code."""


@dataclass
class LoadedModel:
    model: MLPRegressor
    scaler: Scaler
    features: List[str]
    train_mean_points: float

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Scale raw features and run the network."""
        return self.model(torch.from_numpy(self.scaler.transform(X))).numpy()


def _load_one(pos: str, fmt: str, models_dir: Path, schemas_dir: Path) -> LoadedModel:
    ckpt = torch.load(models_dir / f"{pos}_{fmt}_model.pt", map_location="cpu", weights_only=True)
    features = json.loads((schemas_dir / f"{pos}_{fmt}_features.json").read_text())
    scaler = Scaler.from_json(json.loads((schemas_dir / f"{pos}_{fmt}_scaler.json").read_text()))

    # Order matters: the network only sees positions in an array, not names.
    if not ckpt["features"] == features == POS_BUILDERS[pos][1]:
        raise ModelArtifactError(
            f"{pos}-{fmt}: the model was trained on a different feature list. "
            "Rerun ml.build_dataset and ml.train."
        )
    if len(scaler.mean) != len(features) or len(scaler.std) != len(features):
        raise ModelArtifactError(f"{pos}-{fmt}: scaler size does not match the feature list")

    model = MLPRegressor(len(features), ckpt["hidden"], ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()  # turns dropout off, so the same input always gives the same output
    return LoadedModel(model, scaler, features, float(ckpt["train_mean_points"]))


class ModelRegistry:
    def __init__(self, models: Dict[Tuple[str, str], LoadedModel]):
        self._models = models

    def __len__(self) -> int:
        return len(self._models)

    def get(self, pos: str, fmt: str) -> LoadedModel:
        return self._models[(pos, fmt)]

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR, schemas_dir: Path = SCHEMAS_DIR) -> "ModelRegistry":
        keys = [(p, f) for p in POSITIONS for f in FORMATS]
        expected = [
            path
            for p, f in keys
            for path in (
                models_dir / f"{p}_{f}_model.pt",
                schemas_dir / f"{p}_{f}_features.json",
                schemas_dir / f"{p}_{f}_scaler.json",
            )
        ]
        missing = [str(path) for path in expected if not path.exists()]
        if missing:
            raise ModelArtifactError(
                f"{len(missing)} model file(s) missing:\n  "
                + "\n  ".join(missing)
                + "\nFrom backend/, run: python -m ml.build_dataset && python -m ml.train"
            )
        return cls({(p, f): _load_one(p, f, models_dir, schemas_dir) for p, f in keys})
