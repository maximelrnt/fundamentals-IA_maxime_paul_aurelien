"""Script principal de la Partie 1 (Maxime) : Configs A/B/C, Baselines et Masked VAE.

Usage (depuis la racine du dépôt, une fois les fichiers .npz placés dans data/) :
    python -m src.part1_maxime_baselines_vae.run_part1 --dataset all
    python -m src.part1_maxime_baselines_vae.run_part1 --dataset quijote
    python -m src.part1_maxime_baselines_vae.run_part1 --dataset bloodmnist
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.common import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    SEED,
    ensure_dirs,
    evaluate_bloodmnist_reconstruction,
    evaluate_quijote_a_priori,
    evaluate_quijote_reconstruction,
    get_device,
    get_quijote_split_indices,
    load_bloodmnist_clean,
    load_bloodmnist_corrupted,
    load_quijote_clean,
    load_quijote_corrupted,
    plot_bloodmnist_grid,
    plot_quijote_error_vs_k,
    run_bloodmnist_reference_configs,
    run_quijote_reference_configs,
    save_metrics_json,
    set_seed,
)
from src.part1_maxime_baselines_vae import (
    impute_pk_interpolation,
    impute_pk_knn,
    impute_pk_mean,
    reconstruct_bloodmnist_mean,
    reconstruct_bloodmnist_opencv_inpaint,
    reconstruct_bloodmnist_with_vae,
    reconstruct_pk_with_vae,
    train_masked_vae_1d,
    train_masked_vae_2d,
)


def run_quijote_pipeline(vae_epochs: int = 250) -> None:
    """Exécute la table A/B/C, les baselines et le Masked VAE 1D sur Quijote P(k)."""
    device = get_device()
    print(f"[Quijote P(k)] Exécution sur {device}")

    corr = load_quijote_corrupted()
    clean = load_quijote_clean()
    splits = get_quijote_split_indices(n_samples=len(corr["Pk"]), seed=SEED)

    # 1. Table de référence A, B, C
    ref_metrics, clean_mlp_bundle = run_quijote_reference_configs(
        clean["Pk"], corr["Pk"], corr["params"], splits, device=device
    )
    save_metrics_json(
        {"dataset": "quijote_pk", "configs": ref_metrics},
        METRICS_DIR / "reference_abc_quijote_pk.json",
    )
    print(f"  Ref A R² moyen={ref_metrics['A']['r2_mean']:.4f} | B={ref_metrics['B']['r2_mean']:.4f} | C={ref_metrics['C']['r2_mean']:.4f}")

    # 2. Baselines (entraînées UNIQUEMENT sur corr["Pk"])
    reconstructions = {
        "baseline_mean": impute_pk_mean(corr["Pk"], splits.train),
        "baseline_knn": impute_pk_knn(corr["Pk"], splits.train, n_neighbors=10),
        "baseline_interp_linear": impute_pk_interpolation(corr["Pk"], corr["k"], kind="linear"),
        "baseline_interp_cubic": impute_pk_interpolation(corr["Pk"], corr["k"], kind="cubic"),
    }

    # 3. Masked VAE 1D (entraîné UNIQUEMENT sur corr["Pk"])
    vae_bundle = train_masked_vae_1d(
        corr["Pk"], splits.train, splits.val, epochs=vae_epochs, device=device
    )
    torch.save(vae_bundle.model.state_dict(), CHECKPOINTS_DIR / "masked_vae_1d_quijote.pt")
    reconstructions["masked_vae"] = reconstruct_pk_with_vae(vae_bundle, corr["Pk"], device=device)

    # 4. Évaluations a priori (par k) et a posteriori (Configs D & E)
    mae_per_k_map = {}
    mask_test = np.isnan(corr["Pk"][splits.test])
    for name, pk_rec in reconstructions.items():
        ap = evaluate_quijote_a_priori(clean["Pk"][splits.test], pk_rec[splits.test], mask_test)
        mae_per_k_map[name] = np.array(ap["mae_per_k"])
        rep = evaluate_quijote_reconstruction(
            method_name=name,
            author="Maxime",
            pk_clean=clean["Pk"],
            pk_corrupted=corr["Pk"],
            pk_reconstructed=pk_rec,
            params=corr["params"],
            splits=splits,
            ref_metrics=ref_metrics,
            clean_mlp_bundle=clean_mlp_bundle,
            device=device,
            save_json=True,
        )
        print(
            f"  [{name}] MAE_log10={rep['a_priori']['mae_log10_missing']:.4f} | "
            f"R²_D={rep['a_posteriori']['score_D']['r2_mean']:.4f} | "
            f"R²_E={rep['a_posteriori']['score_E']['r2_mean']:.4f}"
        )

    fig_out = FIGURES_DIR / "part1_baselines_vae" / "quijote_mae_vs_k_part1.png"
    plot_quijote_error_vs_k(corr["k"], mae_per_k_map, fig_out)
    print(f"  Figure enregistrée : {fig_out}")


def run_bloodmnist_pipeline(vae_epochs: int = 40) -> None:
    """Exécute la table A/B/C, les baselines et le Masked VAE 2D sur BloodMNIST 64x64."""
    device = get_device()
    print(f"[BloodMNIST 64x64] Exécution sur {device}")

    corr = load_bloodmnist_corrupted(resolution=64)
    clean = load_bloodmnist_clean(resolution=64)

    # 1. Table de référence A, B, C
    ref_metrics, clean_cnn_bundle = run_bloodmnist_reference_configs(
        clean, corr, device=device
    )
    save_metrics_json(
        {"dataset": "bloodmnist_64", "configs": ref_metrics},
        METRICS_DIR / "reference_abc_bloodmnist_64.json",
    )
    print(
        f"  Ref A Acc={ref_metrics['A']['accuracy']:.4f} | "
        f"B={ref_metrics['B']['accuracy']:.4f} | C={ref_metrics['C']['accuracy']:.4f}"
    )

    # 2. Baselines (UNIQUEMENT sur corr)
    reconstructions = {
        "baseline_mean": reconstruct_bloodmnist_mean(corr),
        "baseline_opencv_telea": reconstruct_bloodmnist_opencv_inpaint(corr, method="telea"),
    }

    # 3. Masked Conv2D VAE (UNIQUEMENT sur corr)
    vae_bundle = train_masked_vae_2d(corr, epochs=vae_epochs, device=device)
    torch.save(vae_bundle.model.state_dict(), CHECKPOINTS_DIR / "masked_vae_2d_bloodmnist.pt")
    reconstructions["masked_vae"] = reconstruct_bloodmnist_with_vae(vae_bundle, corr, device=device)

    # 4. Évaluations a priori + a posteriori + grilles visuelles
    fig_dir = FIGURES_DIR / "part1_baselines_vae"
    for name, rec_data in reconstructions.items():
        rep = evaluate_bloodmnist_reconstruction(
            method_name=name,
            author="Maxime",
            clean_data=clean,
            corr_data=corr,
            rec_data=rec_data,
            ref_metrics=ref_metrics,
            clean_cnn_bundle=clean_cnn_bundle,
            device=device,
            save_json=True,
        )
        print(
            f"  [{name}] PSNR={rep['a_priori']['psnr_missing_db']:.2f} dB | "
            f"Acc_D={rep['a_posteriori']['score_D']['accuracy']:.4f} | "
            f"Acc_E={rep['a_posteriori']['score_E']['accuracy']:.4f}"
        )
        plot_bloodmnist_grid(
            clean["test_images"],
            corr["test_images"],
            rec_data["test_images"],
            clean["test_labels"],
            title=name,
            save_path=fig_dir / f"bloodmnist_grid_{name}.png",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécution Partie 1 (Maxime)")
    parser.add_argument(
        "--dataset",
        choices=("all", "quijote", "bloodmnist"),
        default="all",
        help="Dataset à exécuter.",
    )
    parser.add_argument("--vae1d-epochs", type=int, default=250)
    parser.add_argument("--vae2d-epochs", type=int, default=40)
    args = parser.parse_args()

    set_seed(SEED)
    ensure_dirs()
    if args.dataset in ("all", "quijote"):
        run_quijote_pipeline(vae_epochs=args.vae1d_epochs)
    if args.dataset in ("all", "bloodmnist"):
        run_bloodmnist_pipeline(vae_epochs=args.vae2d_epochs)


if __name__ == "__main__":
    main()
