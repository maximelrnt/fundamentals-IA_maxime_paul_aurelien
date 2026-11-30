"""Utilitaires communs pour la Partie 2 (GAN sur données corrompues — Paul).

Garanties scientifiques :
- Reproductibilité (SEED = 42).
- Portabilité device (CUDA / MPS / CPU) et chemins relatifs (pathlib.Path).
- Normalisation Quijote P(k) calculée EXCLUSIVEMENT sur les bins observés du split train corrompu.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

SEED: int = 42
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
CHECKPOINTS_DIR: Path = RESULTS_DIR / "checkpoints"
RECONSTRUCTIONS_DIR: Path = RESULTS_DIR / "reconstructions"
METRICS_DIR: Path = RESULTS_DIR / "metrics"


def set_seed(seed: int = SEED) -> None:
    """Fixe toutes les graines aléatoires pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str | None = None) -> torch.device:
    """Sélectionne automatiquement CUDA, MPS (Apple Silicon) ou CPU."""
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_quijote_split_indices(
    n_samples: int = 2000,
    n_train: int = 1600,
    n_val: int = 200,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retourne les indices train/val/test (1600/200/200) reproductibles.

    Peut être remplacé directement par les indices exportés par src/common/
    lors de l'intégration finale.
    """
    if n_train + n_val >= n_samples:
        raise ValueError("n_train + n_val doit être strictement inférieur à n_samples.")
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_samples)
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]
    return train_idx, val_idx, test_idx


@dataclass
class QuijoteCorruptedNormalizer:
    """Normaliseur par bin sur log10(P(k)), ajusté UNIQUEMENT sur train corrompu.

    Les bins manquants (NaN) sont ignorés lors du calcul de la moyenne et de
    l'écart-type, puis mis à 0.0 après standardisation.
    """

    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    eps: float = 1e-6
    log10_clip_min: float = -2.0
    log10_clip_max: float = 8.0

    def fit(self, pk_train_corrupted: np.ndarray) -> "QuijoteCorruptedNormalizer":
        """Estime moyenne et écart-type par bin sur log10(P_k) observé."""
        pk = np.asarray(pk_train_corrupted, dtype=np.float64)
        valid = np.isfinite(pk) & (pk > 0.0)
        log_pk = np.full_like(pk, np.nan, dtype=np.float64)
        log_pk[valid] = np.log10(pk[valid])

        mean = np.nanmean(log_pk, axis=0)
        std = np.nanstd(log_pk, axis=0)

        # Sécurité si un bin avait très peu de valeurs observées
        global_mean = float(np.nanmean(mean))
        global_std = float(np.nanmean(std))
        mean = np.where(np.isfinite(mean), mean, global_mean)
        std = np.where(np.isfinite(std) & (std > self.eps), std, max(global_std, self.eps))

        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        return self

    def transform(self, pk_corrupted: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Transforme P(k) corrompu en (x_norm, missing_mask).

        Returns:
            x_norm: float32 (N, D), bins manquants mis à 0.0.
            missing_mask: bool (N, D), True = manquant, False = observé.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("Appelez fit() avant transform().")
        pk = np.asarray(pk_corrupted, dtype=np.float64)
        missing_mask = ~np.isfinite(pk) | (pk <= 0.0)
        x_norm = np.zeros_like(pk, dtype=np.float32)
        valid = ~missing_mask
        log_vals = np.log10(np.where(valid, pk, 1.0))
        norm_vals = (log_vals - self.mean[None, :]) / self.std[None, :]
        x_norm[valid] = norm_vals[valid].astype(np.float32)
        return x_norm, missing_mask

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        """Convertit x_norm standardisé vers l'espace P(k) linéaire strictement positif."""
        if self.mean is None or self.std is None:
            raise RuntimeError("Appelez fit() avant inverse_transform().")
        log_pk = np.asarray(x_norm, dtype=np.float64) * self.std[None, :] + self.mean[None, :]
        log_pk = np.clip(log_pk, self.log10_clip_min, self.log10_clip_max)
        return np.power(10.0, log_pk).astype(np.float32)
