"""Train one network per position and scoring format.

Run from backend/:  python -m ml.train
"""
from __future__ import annotations

import argparse
import json
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.features.pipeline import to_matrix
from ml.models.mlp import MLPRegressor
from ml.preprocessing.scalers import Scaler
from ml.utils.io import DATASETS_DIR, FORMATS, MODELS_DIR, POSITIONS, SCHEMAS_DIR


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_feature_cols(pos: str, fmt: str) -> List[str]:
    with open(SCHEMAS_DIR / f"{pos}_{fmt}_features.json") as f:
        return json.load(f)


def load_split(pos: str, fmt: str, split: str) -> pd.DataFrame:
    path = DATASETS_DIR / f"{pos}_{fmt}_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}. Run: python -m ml.build_dataset")
    return pd.read_parquet(path)


def load_xy(pos: str, fmt: str, split: str, cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    df = load_split(pos, fmt, split)
    return to_matrix(df, cols), df["y"].to_numpy(dtype=np.float32)


@torch.no_grad()
def validate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    model.eval()
    err = model(X) - y
    return {"mse": err.pow(2).mean().item(), "mae": err.abs().mean().item()}


def train_one(pos: str, fmt: str, args: argparse.Namespace, hidden: List[int]) -> None:
    # Seed per model so each result does not depend on which models ran before it.
    set_seed(args.seed)

    cols = load_feature_cols(pos, fmt)
    X_train, y_train = load_xy(pos, fmt, "train", cols)
    X_val, y_val = load_xy(pos, fmt, "val", cols)

    scaler = Scaler.fit(X_train)  # training rows only
    train_ds = TensorDataset(
        torch.from_numpy(scaler.transform(X_train)), torch.from_numpy(y_train)
    )
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    Xv, yv = torch.from_numpy(scaler.transform(X_val)), torch.from_numpy(y_val)

    model = MLPRegressor(in_dim=len(cols), hidden=hidden, dropout=args.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    best = {"mae": float("inf")}
    best_state, best_epoch, epoch = None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        metrics = validate(model, Xv, yv)
        if args.verbose:
            print(f"[{pos}-{fmt}] epoch {epoch:03d} val_mae={metrics['mae']:.4f}")
        if metrics["mae"] + 1e-6 < best["mae"]:
            best, best_epoch = metrics, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break

    if best_state is None:
        raise RuntimeError(f"[{pos}-{fmt}] Validation error was never finite")

    torch.save(
        {
            "pos": pos,
            "format": fmt,
            "features": cols,
            "hidden": hidden,
            "dropout": args.dropout,
            "seed": args.seed,
            # Used by the API only when a player has no earlier games.
            "train_mean_points": float(y_train.mean()),
            "state_dict": best_state,
        },
        MODELS_DIR / f"{pos}_{fmt}_model.pt",
    )
    with open(SCHEMAS_DIR / f"{pos}_{fmt}_scaler.json", "w") as f:
        json.dump(scaler.to_json(), f, indent=2)
    print(
        f"{pos:<3}{fmt:<9} rows={len(y_train):<6} best_epoch={best_epoch:<3} "
        f"stopped={epoch:<3} val_mae={best['mae']:.3f} val_rmse={best['mse'] ** 0.5:.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--positions", nargs="+", default=POSITIONS, choices=POSITIONS)
    ap.add_argument("--formats", nargs="+", default=FORMATS, choices=FORMATS)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=300, help="Upper limit; early stopping ends sooner")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verbose", action="store_true", help="Print every epoch")
    args = ap.parse_args()

    # The networks are tiny. One CPU thread is fast and gives repeatable results.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"hidden={args.hidden} dropout={args.dropout} lr={args.lr} seed={args.seed}")
    for pos in args.positions:
        for fmt in args.formats:
            train_one(pos, fmt, args, args.hidden)
    print(f"Saved models to {MODELS_DIR}")


if __name__ == "__main__":
    main()
