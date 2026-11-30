"""Chargement des datasets Quijote P(k) et BloodMNIST et gestion des splits officiels.

RÈGLE ANTI-DATA-LEAKAGE :
- Les fonctions `load_quijote_corrupted` et `load_bloodmnist_corrupted` sont autorisées
  pour l'entraînement des modèles de reconstruction (Baselines, VAE, GAN, Diffusion).
- Les fonctions `load_quijote_clean` et `load_bloodmnist_clean` sont STRICTEMENT réservées
  à l'évaluation (Configs A, B, D et métriques a priori).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .config import DATA_DIR, SEED


@dataclass(frozen=True)
class QuijoteSplitIndices:
    """Indices de découpage 1600 / 200 / 200 partagés par tout le groupe."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def get_quijote_split_indices(
    n_samples: int = 2000,
    n_train: int = 1600,
    n_val: int = 200,
    seed: int = SEED,
) -> QuijoteSplitIndices:
    """Retourne la permutation fixe (seed=42) 1600 / 200 / 200 pour Quijote P(k)."""
    if n_train + n_val >= n_samples:
        raise ValueError(f"Split invalide: {n_train}+{n_val} >= {n_samples}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    return QuijoteSplitIndices(
        train=perm[:n_train],
        val=perm[n_train : n_train + n_val],
        test=perm[n_train + n_val :],
    )


def load_quijote_corrupted(data_dir: Path = DATA_DIR) -> Dict[str, np.ndarray]:
    """Charge quijote_pk_corrupted.npz (autorisé pour l'entraînement génératif)."""
    path = Path(data_dir) / "quijote_pk_corrupted.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. Téléchargez les données SharePoint dans data/."
        )
    d = np.load(path)
    pk = d["Pk"].astype(np.float32)
    mask = np.isnan(pk)  # True = bin manquant
    return {
        "Pk": pk,
        "mask": mask,
        "k": d["k"].astype(np.float32),
        "params": d["params"].astype(np.float32),
        "n_removed": d["n_removed"].astype(np.int32),
    }


def load_quijote_clean(data_dir: Path = DATA_DIR) -> Dict[str, np.ndarray]:
    """Charge quijote_pk_clean.npz — ÉVALUATION UNIQUEMENT."""
    path = Path(data_dir) / "quijote_pk_clean.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. Téléchargez les données SharePoint dans data/."
        )
    d = np.load(path)
    return {
        "Pk": d["Pk"].astype(np.float32),
        "k": d["k"].astype(np.float32),
        "params": d["params"].astype(np.float32),
    }


def load_bloodmnist_corrupted(
    resolution: int = 64,
    data_dir: Path = DATA_DIR,
) -> Dict[str, np.ndarray]:
    """Charge bloodmnist_{64,128}_corrupted_b23-27c.npz (autorisé pour l'entraînement)."""
    if resolution not in (64, 128):
        raise ValueError("resolution doit être 64 ou 128.")
    path = Path(data_dir) / f"bloodmnist_{resolution}_corrupted_b23-27c.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. Téléchargez les données SharePoint dans data/."
        )
    d = np.load(path)
    out: Dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        out[f"{split}_images"] = d[f"{split}_images"].astype(np.uint8)
        out[f"{split}_mask"] = d[f"{split}_mask"].astype(bool)
        out[f"{split}_labels"] = d[f"{split}_labels"].ravel().astype(np.int64)
        if f"{split}_block_frac" in d:
            out[f"{split}_block_frac"] = d[f"{split}_block_frac"].astype(np.float32)
        if f"{split}_pixel_frac" in d:
            out[f"{split}_pixel_frac"] = d[f"{split}_pixel_frac"].astype(np.float32)
    return out


def load_bloodmnist_clean(
    resolution: int = 64,
    data_dir: Path = DATA_DIR,
) -> Dict[str, np.ndarray]:
    """Charge bloodmnist_{64,128}.npz — ÉVALUATION UNIQUEMENT."""
    if resolution not in (64, 128):
        raise ValueError("resolution doit être 64 ou 128.")
    path = Path(data_dir) / f"bloodmnist_{resolution}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. Téléchargez les données SharePoint dans data/."
        )
    d = np.load(path)
    out: Dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        out[f"{split}_images"] = d[f"{split}_images"].astype(np.uint8)
        out[f"{split}_labels"] = d[f"{split}_labels"].ravel().astype(np.int64)
    return out


def safe_log10_pk(pk: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Calcule log10(P(k)) en préservant les NaN et en évitant log(<=0)."""
    out = np.full_like(pk, np.nan, dtype=np.float32)
    valid = ~np.isnan(pk)
    out[valid] = np.log10(np.clip(pk[valid], eps, None))
    return out


def compute_log_pk_stats(
    pk_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcule moyenne et écart-type par bin de log10(P(k)) en ignorant les NaN."""
    log_pk = safe_log10_pk(pk_train)
    mean = np.nanmean(log_pk, axis=0).astype(np.float32)
    std = np.nanstd(log_pk, axis=0).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    return mean, std


def standardize_log_pk(
    pk: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    fill_missing_with_zero: bool = True,
) -> np.ndarray:
    """Standardise log10(P(k)) par bin puis remplace éventuellement les NaN par 0."""
    log_pk = safe_log10_pk(pk)
    norm = (log_pk - mean[None, :]) / std[None, :]
    if fill_missing_with_zero:
        norm = np.where(np.isnan(norm), 0.0, norm)
    return norm.astype(np.float32)


def enforce_observed_pk(pk_obs: np.ndarray, pk_pred: np.ndarray) -> np.ndarray:
    """Conserve strictement les bins observés et ne remplace que les NaN."""
    mask = np.isnan(pk_obs)
    rec = np.where(mask, pk_pred, pk_obs).astype(np.float32)
    if np.isnan(rec).any():
        raise ValueError("La reconstruction P(k) contient encore des NaN.")
    return rec


def enforce_observed_images(
    images_obs: np.ndarray,
    mask: np.ndarray,
    images_pred: np.ndarray,
) -> np.ndarray:
    """Conserve strictement les pixels observés (mask == False) et remplace mask == True.

    Accepte uint8 [0, 255] ou float32 [0, 1] ; retourne le même dtype que images_obs.
    """
    m = mask[..., None] if mask.ndim == 3 else mask
    if images_obs.dtype == np.uint8:
        if np.issubdtype(images_pred.dtype, np.floating) and images_pred.max() <= 1.0 + 1e-5:
            pred_u8 = np.clip(np.rint(images_pred * 255.0), 0, 255).astype(np.uint8)
        else:
            pred_u8 = np.clip(np.rint(images_pred), 0, 255).astype(np.uint8)
        return np.where(m, pred_u8, images_obs).astype(np.uint8)
    pred_f = images_pred.astype(np.float32)
    if pred_f.max() > 1.5:
        pred_f = pred_f / 255.0
    return np.where(m, np.clip(pred_f, 0.0, 1.0), images_obs.astype(np.float32)).astype(np.float32)
