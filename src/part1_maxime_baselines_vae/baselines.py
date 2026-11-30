"""Baselines de reconstruction entraînées EXCLUSIVEMENT sur données corrompues.

- Tabulaire Quijote P(k) :
  1. Mean imputation (moyenne par bin en log10 P(k) sur les valeurs observées du train)
  2. KNN imputation (KNNImputer sur log10 P(k) standardisé, fit sur le train corrompu)
  3. Interpolation le long de k (linéaire ou cubique en échelle log10(k) - log10(P(k)))

- Images BloodMNIST :
  1. Mean value filling (moyenne par canal RGB calculée sur les pixels observés du train)
  2. OpenCV inpainting (cv2.inpaint TELEA ou Navier-Stokes, avec repli scipy si cv2 absent)
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.interpolate import interp1d
from sklearn.impute import KNNImputer

from src.common.datasets import (
    compute_log_pk_stats,
    enforce_observed_images,
    enforce_observed_pk,
    safe_log10_pk,
)


def impute_pk_mean(
    pk_corrupted: np.ndarray,
    train_indices: np.ndarray,
) -> np.ndarray:
    """Imputation par la moyenne par bin (en log10 P(k)) estimée sur le train corrompu."""
    log_pk = safe_log10_pk(pk_corrupted)
    bin_means = np.nanmean(log_pk[train_indices], axis=0).astype(np.float32)
    global_mean = float(np.nanmean(bin_means))
    bin_means = np.where(np.isnan(bin_means), global_mean, bin_means)

    log_pred = np.broadcast_to(bin_means[None, :], log_pk.shape).copy()
    pk_pred = (10.0**log_pred).astype(np.float32)
    return enforce_observed_pk(pk_corrupted, pk_pred)


def impute_pk_knn(
    pk_corrupted: np.ndarray,
    train_indices: np.ndarray,
    n_neighbors: int = 10,
    weights: str = "distance",
) -> np.ndarray:
    """Imputation KNN sur log10 P(k) standardisé, fittée uniquement sur le train corrompu."""
    mean, std = compute_log_pk_stats(pk_corrupted[train_indices])
    log_pk = safe_log10_pk(pk_corrupted)
    norm = (log_pk - mean[None, :]) / std[None, :]

    imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights)
    imputer.fit(norm[train_indices])
    norm_rec = imputer.transform(norm).astype(np.float32)

    log_rec = norm_rec * std[None, :] + mean[None, :]
    pk_pred = (10.0**log_rec).astype(np.float32)
    return enforce_observed_pk(pk_corrupted, pk_pred)


def impute_pk_interpolation(
    pk_corrupted: np.ndarray,
    k: np.ndarray,
    kind: str = "linear",
) -> np.ndarray:
    """Interpolation 1D par spectre le long de log10(k) en espace log10(P(k)).

    Pour les bornes extérieures (bins manquants avant le premier ou après le dernier
    bin observé), utilise une extrapolation linéaire sur les points observés aux bords.
    """
    log_k = np.log10(k).astype(np.float64)
    log_pk = safe_log10_pk(pk_corrupted).astype(np.float64)
    n_samples, n_bins = log_pk.shape
    log_rec = log_pk.copy()

    for i in range(n_samples):
        obs = ~np.isnan(log_pk[i])
        if obs.sum() < 2:
            continue
        x_obs = log_k[obs]
        y_obs = log_pk[i, obs]

        if kind == "cubic" and obs.sum() >= 4:
            fn = interp1d(x_obs, y_obs, kind="cubic", bounds_error=False, fill_value="extrapolate")
            pred = fn(log_k)
            # Sécurise les bords extrapolés par une interpolation linéaire locale si besoin
            outside = (log_k < x_obs[0]) | (log_k > x_obs[-1])
            if np.any(outside):
                fn_lin = interp1d(x_obs, y_obs, kind="linear", fill_value="extrapolate")
                pred[outside] = fn_lin(log_k[outside])
        else:
            fn = interp1d(x_obs, y_obs, kind="linear", fill_value="extrapolate")
            pred = fn(log_k)

        log_rec[i] = pred

    # Sécurité contre tout débordement numérique lors de l'extrapolation
    log_rec = np.clip(log_rec, -10.0, 10.0)
    pk_pred = (10.0**log_rec).astype(np.float32)
    return enforce_observed_pk(pk_corrupted, pk_pred)


def reconstruct_bloodmnist_mean(
    corr_data: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Remplit les pixels masqués avec la moyenne RGB des pixels observés du train."""
    train_imgs = corr_data["train_images"].astype(np.float32)
    train_obs = ~corr_data["train_mask"]  # True = observé
    channel_means = np.array(
        [train_imgs[..., c][train_obs].mean() for c in range(3)],
        dtype=np.float32,
    )

    rec: Dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        imgs = corr_data[f"{split}_images"]
        mask = corr_data[f"{split}_mask"]
        fill = np.broadcast_to(channel_means[None, None, None, :], imgs.shape)
        rec[f"{split}_images"] = enforce_observed_images(imgs, mask, fill)
    return rec


def reconstruct_bloodmnist_opencv_inpaint(
    corr_data: Dict[str, np.ndarray],
    method: str = "telea",
    inpaint_radius: int = 3,
) -> Dict[str, np.ndarray]:
    """Inpainting classique OpenCV (cv2.inpaint TELEA ou Navier-Stokes) image par image."""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python est requis pour cv2.inpaint. Installez-le via `pip install opencv-python`."
        ) from exc

    flag = cv2.INPAINT_TELEA if method.lower() == "telea" else cv2.INPAINT_NS

    rec: Dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        imgs = corr_data[f"{split}_images"]
        masks = corr_data[f"{split}_mask"]
        out = np.empty_like(imgs, dtype=np.uint8)
        for i in range(imgs.shape[0]):
            m_u8 = masks[i].astype(np.uint8) * 255
            out[i] = cv2.inpaint(imgs[i], m_u8, inpaint_radius, flag)
        rec[f"{split}_images"] = enforce_observed_images(imgs, masks, out)
    return rec
