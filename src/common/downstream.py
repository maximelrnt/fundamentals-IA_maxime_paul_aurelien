"""Modèles avals strictement figés selon l'énoncé (Section 3 du PDF Track 1).

1. QuijoteMLP : 500 -> 256 -> 128 -> 5, ReLU, MSELoss, Adam(1e-3), batch 64, 300 epochs,
   meilleure époque sur validation, métrique R² par paramètre.
2. BloodMNISTCNN : 3 blocs [Conv2d 3x3 -> ReLU -> MaxPool2d 2] (32, 64, 128 canaux),
   puis Linear(128 * 8 * 8 -> 8), CrossEntropyLoss, Adam(1e-3), batch 128, 15 epochs,
   meilleure époque sur validation, métriques Accuracy & Macro-F1.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, r2_score
from torch.utils.data import DataLoader, TensorDataset

from .config import QUIJOTE_PARAM_NAMES, SEED, get_device, set_seed
from .datasets import QuijoteSplitIndices, compute_log_pk_stats, standardize_log_pk


class QuijoteMLP(nn.Module):
    """MLP imposé pour la régression P(k) -> 5 paramètres cosmologiques."""

    def __init__(self, in_dim: int = 500, out_dim: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BloodMNISTCNN(nn.Module):
    """CNN imposé pour la classification BloodMNIST 64x64 (8 classes)."""

    def __init__(self, num_classes: int = 8) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(128 * 8 * 8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        h = torch.flatten(h, 1)
        return self.classifier(h)


@dataclass
class TrainedMLPBundle:
    """Modèle MLP entraîné avec ses statistiques de normalisation."""

    model: QuijoteMLP
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray
    best_epoch: int
    best_val_loss: float


def train_quijote_mlp(
    pk_train: np.ndarray,
    params_train: np.ndarray,
    pk_val: np.ndarray,
    params_val: np.ndarray,
    x_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    epochs: int = 300,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = SEED,
    device: Optional[torch.device] = None,
) -> TrainedMLPBundle:
    """Entraîne le MLP imposé sur Quijote P(k) et conserve la meilleure époque sur val.

    Paramètres
    ----------
    x_stats : Optionnel (mean, std) sur log10 P(k) du train clean (exigé par l'énoncé).
              Si None, calculé sur pk_train (sans NaN).
    """
    set_seed(seed)
    dev = device or get_device()

    if x_stats is None:
        x_mean, x_std = compute_log_pk_stats(pk_train)
    else:
        x_mean, x_std = x_stats

    y_mean = params_train.mean(axis=0).astype(np.float32)
    y_std = np.where(params_train.std(axis=0) < 1e-8, 1.0, params_train.std(axis=0)).astype(np.float32)

    X_tr = standardize_log_pk(pk_train, x_mean, x_std, fill_missing_with_zero=True)
    X_va = standardize_log_pk(pk_val, x_mean, x_std, fill_missing_with_zero=True)
    Y_tr = ((params_train - y_mean) / y_std).astype(np.float32)
    Y_va = ((params_val - y_mean) / y_std).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_va).to(dev)
    Y_va_t = torch.from_numpy(Y_va).to(dev)

    model = QuijoteMLP(in_dim=pk_train.shape[1], out_dim=params_train.shape[1]).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_va_t), Y_va_t).item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return TrainedMLPBundle(
        model=model,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
    )


def evaluate_quijote_mlp(
    bundle: TrainedMLPBundle,
    pk_test: np.ndarray,
    params_test: np.ndarray,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Évalue le MLP sur pk_test et retourne R² par paramètre + moyenne."""
    dev = device or get_device()
    X_te = standardize_log_pk(pk_test, bundle.x_mean, bundle.x_std, fill_missing_with_zero=True)
    bundle.model.to(dev).eval()
    with torch.no_grad():
        preds_norm = bundle.model(torch.from_numpy(X_te).to(dev)).cpu().numpy()
    preds = preds_norm * bundle.y_std[None, :] + bundle.y_mean[None, :]

    r2_per_param = {
        name: float(r2_score(params_test[:, i], preds[:, i]))
        for i, name in enumerate(QUIJOTE_PARAM_NAMES)
    }
    r2_mean = float(np.mean(list(r2_per_param.values())))
    return {
        "r2_per_param": r2_per_param,
        "r2_mean": r2_mean,
        "best_epoch": bundle.best_epoch,
    }


def _images_to_nchw_float(images: np.ndarray) -> torch.Tensor:
    """Convertit (N, H, W, 3) uint8 [0, 255] ou float [0, 1] en Tensor (N, 3, H, W) [0, 1]."""
    arr = images.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    return torch.from_numpy(np.transpose(arr, (0, 3, 1, 2)).copy())


@dataclass
class TrainedCNNBundle:
    """Modèle CNN entraîné sur BloodMNIST 64x64."""

    model: BloodMNISTCNN
    best_epoch: int
    best_val_loss: float


def train_bloodmnist_cnn(
    images_train: np.ndarray,
    labels_train: np.ndarray,
    images_val: np.ndarray,
    labels_val: np.ndarray,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = SEED,
    device: Optional[torch.device] = None,
) -> TrainedCNNBundle:
    """Entraîne le CNN imposé sur BloodMNIST 64x64 et garde la meilleure époque sur val."""
    set_seed(seed)
    dev = device or get_device()

    train_loader = DataLoader(
        TensorDataset(
            _images_to_nchw_float(images_train),
            torch.from_numpy(labels_train.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            _images_to_nchw_float(images_val),
            torch.from_numpy(labels_val.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=False,
    )

    model = BloodMNISTCNN(num_classes=8).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss_sum = 0.0
        n_val = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(dev), yb.to(dev)
                loss = criterion(model(xb), yb)
                val_loss_sum += float(loss.item()) * xb.size(0)
                n_val += xb.size(0)
        val_loss = val_loss_sum / max(n_val, 1)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return TrainedCNNBundle(model=model, best_epoch=best_epoch, best_val_loss=best_val_loss)


def evaluate_bloodmnist_cnn(
    bundle: TrainedCNNBundle,
    images_test: np.ndarray,
    labels_test: np.ndarray,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Évalue le CNN sur images_test et retourne Accuracy et Macro-F1."""
    dev = device or get_device()
    loader = DataLoader(
        TensorDataset(_images_to_nchw_float(images_test)),
        batch_size=batch_size,
        shuffle=False,
    )
    bundle.model.to(dev).eval()
    preds_list = []
    with torch.no_grad():
        for (xb,) in loader:
            logits = bundle.model(xb.to(dev))
            preds_list.append(logits.argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds_list, axis=0)
    y_true = labels_test.astype(np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "best_epoch": int(bundle.best_epoch),
    }


def run_quijote_reference_configs(
    pk_clean: np.ndarray,
    pk_corrupted: np.ndarray,
    params: np.ndarray,
    splits: QuijoteSplitIndices,
    epochs: int = 300,
    seed: int = SEED,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, Dict[str, object]], TrainedMLPBundle]:
    """Exécute les configurations de référence A (clean/clean), B (clean/corr), C (corr/corr).

    Retourne (metrics_dict, clean_mlp_bundle) afin que clean_mlp_bundle soit réutilisé
    pour toutes les évaluations de Config D sans ré-entraînement redondant.
    """
    clean_stats = compute_log_pk_stats(pk_clean[splits.train])

    bundle_clean = train_quijote_mlp(
        pk_clean[splits.train],
        params[splits.train],
        pk_clean[splits.val],
        params[splits.val],
        x_stats=clean_stats,
        epochs=epochs,
        seed=seed,
        device=device,
    )
    score_a = evaluate_quijote_mlp(bundle_clean, pk_clean[splits.test], params[splits.test], device=device)
    score_b = evaluate_quijote_mlp(bundle_clean, pk_corrupted[splits.test], params[splits.test], device=device)

    bundle_corr = train_quijote_mlp(
        pk_corrupted[splits.train],
        params[splits.train],
        pk_corrupted[splits.val],
        params[splits.val],
        x_stats=clean_stats,
        epochs=epochs,
        seed=seed,
        device=device,
    )
    score_c = evaluate_quijote_mlp(bundle_corr, pk_corrupted[splits.test], params[splits.test], device=device)

    return {"A": score_a, "B": score_b, "C": score_c}, bundle_clean


def run_bloodmnist_reference_configs(
    clean_data: Dict[str, np.ndarray],
    corr_data: Dict[str, np.ndarray],
    epochs: int = 15,
    seed: int = SEED,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, Dict[str, float]], TrainedCNNBundle]:
    """Exécute les configurations de référence A, B, C sur BloodMNIST 64x64."""
    bundle_clean = train_bloodmnist_cnn(
        clean_data["train_images"],
        clean_data["train_labels"],
        clean_data["val_images"],
        clean_data["val_labels"],
        epochs=epochs,
        seed=seed,
        device=device,
    )
    score_a = evaluate_bloodmnist_cnn(
        bundle_clean, clean_data["test_images"], clean_data["test_labels"], device=device
    )
    score_b = evaluate_bloodmnist_cnn(
        bundle_clean, corr_data["test_images"], corr_data["test_labels"], device=device
    )

    bundle_corr = train_bloodmnist_cnn(
        corr_data["train_images"],
        corr_data["train_labels"],
        corr_data["val_images"],
        corr_data["val_labels"],
        epochs=epochs,
        seed=seed,
        device=device,
    )
    score_c = evaluate_bloodmnist_cnn(
        bundle_corr, corr_data["test_images"], corr_data["test_labels"], device=device
    )

    return {"A": score_a, "B": score_b, "C": score_c}, bundle_clean
