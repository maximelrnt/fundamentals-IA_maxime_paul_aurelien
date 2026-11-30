"""Pipeline d'évaluation unifié (a priori + a posteriori Configs D & E + Recovery + Export JSON).

Ce module est partagé par Maxime (Partie 1), Paul (Partie 2) et Aurélien (Partie 3)
pour garantir que toutes les méthodes sont comparées exactement sur les mêmes critères.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import METRICS_DIR, QUIJOTE_PARAM_NAMES, SEED
from .datasets import QuijoteSplitIndices, compute_log_pk_stats, safe_log10_pk
from .downstream import (
    TrainedCNNBundle,
    TrainedMLPBundle,
    evaluate_bloodmnist_cnn,
    evaluate_quijote_mlp,
    train_bloodmnist_cnn,
    train_quijote_mlp,
)


def compute_recovery(score_x: float, score_a: float, score_b: float) -> float:
    """Fraction de performance propre récupérée : (score_X - score_B) / (score_A - score_B)."""
    denom = score_a - score_b
    if abs(denom) < 1e-12:
        return 0.0
    return float((score_x - score_b) / denom)


def evaluate_quijote_a_priori(
    pk_clean: np.ndarray,
    pk_reconstructed: np.ndarray,
    mask_missing: np.ndarray,
) -> Dict[str, object]:
    """Erreur a priori sur log10(P(k)) calculée UNIQUEMENT sur les bins manquants (mask == True)."""
    log_clean = safe_log10_pk(pk_clean)
    log_rec = safe_log10_pk(pk_reconstructed)
    diff = log_rec - log_clean

    missing_vals = diff[mask_missing]
    mse_missing = float(np.mean(missing_vals**2))
    mae_missing = float(np.mean(np.abs(missing_vals)))
    rmse_missing = float(np.sqrt(mse_missing))

    # Erreur en fonction de k (par bin, sur les échantillons où ce bin est manquant)
    n_bins = pk_clean.shape[1]
    mae_per_k = np.zeros(n_bins, dtype=np.float32)
    rmse_per_k = np.zeros(n_bins, dtype=np.float32)
    for j in range(n_bins):
        m_j = mask_missing[:, j]
        if np.any(m_j):
            err_j = diff[m_j, j]
            mae_per_k[j] = float(np.mean(np.abs(err_j)))
            rmse_per_k[j] = float(np.sqrt(np.mean(err_j**2)))

    return {
        "mse_log10_missing": mse_missing,
        "rmse_log10_missing": rmse_missing,
        "mae_log10_missing": mae_missing,
        "mae_per_k": mae_per_k.tolist(),
        "rmse_per_k": rmse_per_k.tolist(),
    }


def evaluate_bloodmnist_a_priori(
    images_clean: np.ndarray,
    images_reconstructed: np.ndarray,
    mask_missing: np.ndarray,
) -> Dict[str, float]:
    """Erreur pixel a priori (MSE, MAE, PSNR) calculée UNIQUEMENT sur les pixels masqués."""
    c = images_clean.astype(np.float32)
    r = images_reconstructed.astype(np.float32)
    if c.max() > 1.5:
        c = c / 255.0
    if r.max() > 1.5:
        r = r / 255.0

    m = np.broadcast_to(mask_missing[..., None], c.shape)
    diff = r[m] - c[m]
    mse = float(np.mean(diff**2))
    mae = float(np.mean(np.abs(diff)))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    return {
        "mse_missing": mse,
        "mae_missing": mae,
        "psnr_missing_db": psnr,
    }


def evaluate_quijote_reconstruction(
    method_name: str,
    author: str,
    pk_clean: np.ndarray,
    pk_corrupted: np.ndarray,
    pk_reconstructed: np.ndarray,
    params: np.ndarray,
    splits: QuijoteSplitIndices,
    ref_metrics: Dict[str, Dict[str, object]],
    clean_mlp_bundle: TrainedMLPBundle,
    epochs: int = 300,
    seed: int = SEED,
    device: Optional[torch.device] = None,
    save_json: bool = True,
) -> Dict[str, object]:
    """Évaluation complète (a priori + Configs D et E + Recovery) pour une méthode sur Quijote P(k)."""
    mask_test = np.isnan(pk_corrupted[splits.test])
    a_priori = evaluate_quijote_a_priori(
        pk_clean[splits.test], pk_reconstructed[splits.test], mask_test
    )

    # Config D : train on clean, test on reconstructed
    score_d = evaluate_quijote_mlp(
        clean_mlp_bundle, pk_reconstructed[splits.test], params[splits.test], device=device
    )

    # Config E : train on reconstructed, test on reconstructed
    clean_stats = compute_log_pk_stats(pk_clean[splits.train])
    bundle_rec = train_quijote_mlp(
        pk_reconstructed[splits.train],
        params[splits.train],
        pk_reconstructed[splits.val],
        params[splits.val],
        x_stats=clean_stats,
        epochs=epochs,
        seed=seed,
        device=device,
    )
    score_e = evaluate_quijote_mlp(
        bundle_rec, pk_reconstructed[splits.test], params[splits.test], device=device
    )

    r2_a = ref_metrics["A"]["r2_per_param"]
    r2_b = ref_metrics["B"]["r2_per_param"]
    recovery_d_per_param = {
        p: compute_recovery(score_d["r2_per_param"][p], r2_a[p], r2_b[p])
        for p in QUIJOTE_PARAM_NAMES
    }
    recovery_e_per_param = {
        p: compute_recovery(score_e["r2_per_param"][p], r2_a[p], r2_b[p])
        for p in QUIJOTE_PARAM_NAMES
    }

    report: Dict[str, object] = {
        "method": method_name,
        "author": author,
        "dataset": "quijote_pk",
        "a_priori": {
            "mse_log10_missing": a_priori["mse_log10_missing"],
            "rmse_log10_missing": a_priori["rmse_log10_missing"],
            "mae_log10_missing": a_priori["mae_log10_missing"],
        },
        "a_posteriori": {
            "score_D": score_d,
            "score_E": score_e,
            "recovery_D": {
                "per_param": recovery_d_per_param,
                "mean": compute_recovery(
                    score_d["r2_mean"], ref_metrics["A"]["r2_mean"], ref_metrics["B"]["r2_mean"]
                ),
            },
            "recovery_E": {
                "per_param": recovery_e_per_param,
                "mean": compute_recovery(
                    score_e["r2_mean"], ref_metrics["A"]["r2_mean"], ref_metrics["B"]["r2_mean"]
                ),
            },
        },
    }

    if save_json:
        save_metrics_json(report, METRICS_DIR / f"{method_name}_quijote_pk.json")
    return report


def evaluate_bloodmnist_reconstruction(
    method_name: str,
    author: str,
    clean_data: Dict[str, np.ndarray],
    corr_data: Dict[str, np.ndarray],
    rec_data: Dict[str, np.ndarray],
    ref_metrics: Dict[str, Dict[str, float]],
    clean_cnn_bundle: TrainedCNNBundle,
    epochs: int = 15,
    seed: int = SEED,
    device: Optional[torch.device] = None,
    save_json: bool = True,
) -> Dict[str, object]:
    """Évaluation complète (a priori + Configs D et E + Recovery) sur BloodMNIST 64x64."""
    a_priori = evaluate_bloodmnist_a_priori(
        clean_data["test_images"], rec_data["test_images"], corr_data["test_mask"]
    )

    score_d = evaluate_bloodmnist_cnn(
        clean_cnn_bundle, rec_data["test_images"], clean_data["test_labels"], device=device
    )

    bundle_rec = train_bloodmnist_cnn(
        rec_data["train_images"],
        clean_data["train_labels"],
        rec_data["val_images"],
        clean_data["val_labels"],
        epochs=epochs,
        seed=seed,
        device=device,
    )
    score_e = evaluate_bloodmnist_cnn(
        bundle_rec, rec_data["test_images"], clean_data["test_labels"], device=device
    )

    report: Dict[str, object] = {
        "method": method_name,
        "author": author,
        "dataset": "bloodmnist_64",
        "a_priori": a_priori,
        "a_posteriori": {
            "score_D": score_d,
            "score_E": score_e,
            "recovery_D": {
                "accuracy": compute_recovery(
                    score_d["accuracy"], ref_metrics["A"]["accuracy"], ref_metrics["B"]["accuracy"]
                ),
                "macro_f1": compute_recovery(
                    score_d["macro_f1"], ref_metrics["A"]["macro_f1"], ref_metrics["B"]["macro_f1"]
                ),
            },
            "recovery_E": {
                "accuracy": compute_recovery(
                    score_e["accuracy"], ref_metrics["A"]["accuracy"], ref_metrics["B"]["accuracy"]
                ),
                "macro_f1": compute_recovery(
                    score_e["macro_f1"], ref_metrics["A"]["macro_f1"], ref_metrics["B"]["macro_f1"]
                ),
            },
        },
    }

    if save_json:
        save_metrics_json(report, METRICS_DIR / f"{method_name}_bloodmnist_64.json")
    return report


def save_metrics_json(payload: Dict[str, object], path: Path) -> None:
    """Sauvegarde un dictionnaire de métriques JSON formaté dans results/metrics/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def plot_bloodmnist_grid(
    clean_imgs: np.ndarray,
    corr_imgs: np.ndarray,
    rec_imgs: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: Path,
    n_examples: int = 6,
) -> None:
    """Génère et sauvegarde une grille visuelle Clean / Corrupted / Reconstructed."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, n_examples, figsize=(2.2 * n_examples, 6.8))
    rows = [("Clean", clean_imgs), ("Corrupted", corr_imgs), (title, rec_imgs)]
    for r_idx, (row_label, imgs) in enumerate(rows):
        for c_idx in range(n_examples):
            ax = axes[r_idx, c_idx]
            img = imgs[c_idx]
            if np.issubdtype(img.dtype, np.floating) and img.max() <= 1.0 + 1e-5:
                img = np.clip(img, 0.0, 1.0)
            ax.imshow(img)
            ax.axis("off")
            if c_idx == 0:
                ax.set_title(f"{row_label} (cls {labels[c_idx]})", fontsize=9)
            elif r_idx == 0:
                ax.set_title(f"cls {labels[c_idx]}", fontsize=9)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_quijote_error_vs_k(
    k: np.ndarray,
    errors_by_method: Dict[str, np.ndarray],
    save_path: Path,
    ylabel: str = "MAE sur log10 P(k) (bins manquants)",
) -> None:
    """Trace l'erreur a priori sur log10 P(k) en fonction du nombre d'onde k."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, err_k in errors_by_method.items():
        ax.semilogx(k, err_k, label=name, linewidth=1.6)
    ax.set_xlabel("k [h/Mpc]")
    ax.set_ylabel(ylabel)
    ax.set_title("Erreur de reconstruction a priori en fonction de l'échelle k")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
