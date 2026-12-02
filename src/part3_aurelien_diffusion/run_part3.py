"""Script principal de la Partie 3 (Aurélien) : diffusion masquée sur données corrompues.

Usage (depuis la racine du dépôt, une fois les fichiers .npz placés dans data/) :
    python -m src.part3_aurelien_diffusion.run_part3 --dataset quijote
    python -m src.part3_aurelien_diffusion.run_part3 --dataset quijote --quick
    python -m src.part3_aurelien_diffusion.run_part3 --dataset quijote --resume
    python -m src.part3_aurelien_diffusion.run_part3 --dataset quijote --skip-training
    python -m src.part3_aurelien_diffusion.run_part3 --dataset bloodmnist --benchmark
    python -m src.part3_aurelien_diffusion.run_part3 --dataset bloodmnist --epochs-2d 40 --ddim-steps 50

Garanties :
- le débruiteur et sa normalisation ne voient que les données corrompues ;
- les données propres ne sont obtenues que par les chargeurs d'évaluation de src/common
  et ne sont transmises qu'aux fonctions d'évaluation et aux figures de contrôle ;
- le mode --quick n'écrase ni les métriques ni les checkpoints officiels (suffixe _quick).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

from src.common import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    QUIJOTE_PARAM_NAMES,
    RECONSTRUCTIONS_DIR,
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

from .diffusion_images import (
    ImageDiffusionConfig,
    benchmark_image_diffusion,
    load_image_diffusion_bundle,
    reconstruct_bloodmnist_with_diffusion,
    train_image_diffusion,
)
from .diffusion_tabular import (
    TabularDiffusionConfig,
    holdout_error_on_observed,
    load_tabular_diffusion_bundle,
    reconstruct_pk_with_diffusion,
    train_tabular_diffusion,
)

AUTHOR = "Aurelien"
METHOD_NAME = "diffusion"
PART3_FIG_DIR: Path = FIGURES_DIR / "part3_diffusion_synthese"


def check_pk_contract(pk_rec: np.ndarray, pk_corrupted: np.ndarray) -> None:
    """Vérifie le contrat d'interface des reconstructions tabulaires."""
    observed = ~np.isnan(pk_corrupted)
    assert pk_rec.shape == pk_corrupted.shape, "shape incorrecte"
    assert pk_rec.dtype == np.float32, "dtype incorrect"
    assert not np.isnan(pk_rec).any(), "NaN dans la reconstruction"
    assert (pk_rec > 0).all(), "valeurs non strictement positives"
    assert np.array_equal(pk_rec[observed], pk_corrupted[observed].astype(np.float32)), (
        "bins observés modifiés"
    )


def plot_training_curves(history: Dict[str, list], best_epoch: int, title: str, save_path: Path) -> None:
    """Courbes d'entraînement : loss totale et erreur sur bins / pixels cachés (train et val)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.semilogy(epochs, history["train_loss"], label="train: total masked loss", alpha=0.6)
    ax.semilogy(epochs, history["train_hidden_mse"], label="train: MSE on hidden observed entries")
    ax.semilogy(epochs, history["val_hidden_mse"], label="val: MSE on hidden observed entries (EMA)")
    if best_epoch > 0:
        ax.axvline(best_epoch, color="k", linestyle=":", linewidth=1.0, label=f"best epoch ({best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Denoising loss (standardized units)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pk_examples(
    k: np.ndarray,
    pk_clean: np.ndarray,
    pk_corrupted: np.ndarray,
    pk_rec: np.ndarray,
    indices: np.ndarray,
    save_path: Path,
) -> None:
    """Exemples du split test : spectre de référence, bins observés, reconstruction et résidu."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(indices)
    fig, axes = plt.subplots(2, n, figsize=(5.0 * n, 6.0), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    for col, idx in enumerate(indices):
        obs = ~np.isnan(pk_corrupted[idx])
        ax = axes[0, col]
        ax.loglog(k, pk_clean[idx], color="0.6", linewidth=2.5, label="clean (evaluation only)")
        ax.loglog(k, pk_rec[idx], color="C3", linewidth=1.0, label="diffusion reconstruction")
        ax.loglog(k[obs], pk_corrupted[idx][obs], ".", color="C0", markersize=3, label="observed bins")
        ax.set_title(f"Test simulation #{idx} ({int((~obs).sum())} missing bins)", fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
        if col == 0:
            ax.set_ylabel("P(k)")
            ax.legend(fontsize=8)
        ax2 = axes[1, col]
        resid = np.log10(pk_rec[idx]) - np.log10(pk_clean[idx])
        ax2.semilogx(k[~obs], resid[~obs], ".", color="C3", markersize=3)
        ax2.axhline(0.0, color="k", linewidth=0.8)
        ax2.set_xlabel("k [h/Mpc]")
        ax2.grid(True, which="both", alpha=0.3)
        if col == 0:
            ax2.set_ylabel("log10 residual (missing bins)")
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_quijote_pipeline(
    epochs: int = 300,
    ddim_steps: int = 50,
    n_samples: int = 1,
    quick: bool = False,
    resume: bool = False,
    skip_training: bool = False,
) -> Dict[str, object]:
    """Entraîne (ou recharge) la diffusion 1D, reconstruit les 2000 spectres et évalue D / E."""
    device = get_device()
    suffix = "_quick" if quick else ""
    print(f"[Quijote P(k)] Exécution sur {device}{' (mode rapide)' if quick else ''}")

    corr = load_quijote_corrupted()
    splits = get_quijote_split_indices(n_samples=len(corr["Pk"]), seed=SEED)
    ckpt_path = CHECKPOINTS_DIR / f"diffusion_quijote_pk{suffix}.pt"

    # 1. Entraînement UNIQUEMENT sur corr["Pk"] (train / val corrompus).
    if skip_training:
        bundle = load_tabular_diffusion_bundle(ckpt_path, device=device)
        print(f"  Checkpoint rechargé : {ckpt_path.name} (meilleure époque {bundle.best_epoch})")
    else:
        cfg = TabularDiffusionConfig(n_bins=corr["Pk"].shape[1], epochs=3 if quick else epochs)
        bundle = train_tabular_diffusion(
            corr["Pk"], corr["k"], splits.train, splits.val, cfg,
            device=device, checkpoint_path=ckpt_path, resume=resume,
            log_every=1 if quick else 25,
        )
    plot_training_curves(
        bundle.history, bundle.best_epoch, "Masked diffusion 1D on Quijote P(k)",
        PART3_FIG_DIR / f"diffusion_pk_training_curves{suffix}.png",
    )

    # 2. Reconstruction par DDIM + RePaint et vérification du contrat d'interface.
    steps = 5 if quick else ddim_steps
    t0 = time.time()
    pk_rec = reconstruct_pk_with_diffusion(bundle, corr["Pk"], ddim_steps=steps, n_samples=n_samples, device=device)
    print(f"  Reconstruction (2000, 500) en {time.time() - t0:.1f}s ({steps} pas DDIM, {n_samples} tirage(s))")
    check_pk_contract(pk_rec, corr["Pk"])
    RECONSTRUCTIONS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RECONSTRUCTIONS_DIR / f"diffusion_quijote_pk{suffix}.npz", Pk=pk_rec)

    # 3. Diagnostic sans données propres : erreur sur des bins observés volontairement cachés (val).
    holdout = holdout_error_on_observed(bundle, corr["Pk"][splits.val], ddim_steps=steps, device=device)
    print(f"  Diagnostic auto-supervisé (val corrompu) : MAE_log10 bins cachés = {holdout['mae_log10_heldout']:.5f}")

    # 4. Évaluation officielle (seul endroit où interviennent les données propres, via src/common).
    clean = load_quijote_clean()
    mlp_epochs = 20 if quick else 300
    ref_metrics, clean_mlp_bundle = run_quijote_reference_configs(
        clean["Pk"], corr["Pk"], corr["params"], splits, epochs=mlp_epochs, device=device
    )
    ref_path = METRICS_DIR / "reference_abc_quijote_pk.json"
    if not quick and not ref_path.exists():
        save_metrics_json({"dataset": "quijote_pk", "configs": ref_metrics}, ref_path)
    print(
        f"  Ref A R² moyen={ref_metrics['A']['r2_mean']:.4f} | "
        f"B={ref_metrics['B']['r2_mean']:.4f} | C={ref_metrics['C']['r2_mean']:.4f}"
    )

    report = evaluate_quijote_reconstruction(
        method_name=METHOD_NAME,
        author=AUTHOR,
        pk_clean=clean["Pk"],
        pk_corrupted=corr["Pk"],
        pk_reconstructed=pk_rec,
        params=corr["params"],
        splits=splits,
        ref_metrics=ref_metrics,
        clean_mlp_bundle=clean_mlp_bundle,
        epochs=mlp_epochs,
        device=device,
        save_json=not quick,
    )
    post = report["a_posteriori"]
    print(
        f"  [{METHOD_NAME}] MAE_log10={report['a_priori']['mae_log10_missing']:.5f} | "
        f"R²_D={post['score_D']['r2_mean']:.4f} | R²_E={post['score_E']['r2_mean']:.4f} | "
        f"Recovery D={100 * post['recovery_D']['mean']:.1f}% | E={100 * post['recovery_E']['mean']:.1f}%"
    )
    for name in QUIJOTE_PARAM_NAMES:
        print(
            f"    {name:>3} : A={ref_metrics['A']['r2_per_param'][name]:+.3f} "
            f"B={ref_metrics['B']['r2_per_param'][name]:+.3f} "
            f"C={ref_metrics['C']['r2_per_param'][name]:+.3f} "
            f"D={post['score_D']['r2_per_param'][name]:+.3f} "
            f"E={post['score_E']['r2_per_param'][name]:+.3f}"
        )

    # 5. Figures : erreur a priori en fonction de k et exemples de spectres reconstruits.
    mask_test = np.isnan(corr["Pk"][splits.test])
    a_priori = evaluate_quijote_a_priori(clean["Pk"][splits.test], pk_rec[splits.test], mask_test)
    plot_quijote_error_vs_k(
        corr["k"], {METHOD_NAME: np.array(a_priori["mae_per_k"])},
        PART3_FIG_DIR / f"diffusion_pk_mae_vs_k{suffix}.png",
    )
    plot_pk_examples(
        corr["k"], clean["Pk"], corr["Pk"], pk_rec, splits.test[:3],
        PART3_FIG_DIR / f"diffusion_pk_examples{suffix}.png",
    )
    print(f"  Figures enregistrées dans {PART3_FIG_DIR.relative_to(FIGURES_DIR.parents[1])}")
    return {"report": report, "ref_metrics": ref_metrics, "holdout": holdout}


def check_images_contract(rec: Dict[str, np.ndarray], corr: Dict[str, np.ndarray]) -> None:
    """Vérifie le contrat d'interface des reconstructions d'images (3 splits)."""
    for split in ("train", "val", "test"):
        imgs = rec[f"{split}_images"]
        n = len(imgs)
        obs_imgs, mask = corr[f"{split}_images"][:n], corr[f"{split}_mask"][:n]
        assert imgs.shape == obs_imgs.shape and imgs.dtype == np.uint8, f"{split}: shape ou dtype incorrect"
        assert np.array_equal(imgs[~mask], obs_imgs[~mask]), f"{split}: pixels observés modifiés"


def run_bloodmnist_benchmark(epochs: int = 40, ddim_steps: int = 50) -> Dict[str, float]:
    """Estime les durées d'entraînement et de reconstruction sur le périphérique courant."""
    device = get_device()
    stats = benchmark_image_diffusion(ImageDiffusionConfig(epochs=epochs), device=device, ddim_steps=ddim_steps)
    print(f"[BloodMNIST 64x64] Benchmark sur {device}")
    print(f"  Paramètres du U-Net          : {stats['n_params_millions']:.1f} M")
    print(f"  Pas d'entraînement (batch 64): {stats['train_step_s']:.3f} s -> {stats['epoch_minutes']:.1f} min / époque")
    print(f"  Entraînement {epochs} époques     : {stats['training_minutes'] / 60:.1f} h")
    print(f"  Reconstruction 17 092 images : {stats['reconstruction_minutes']:.0f} min ({ddim_steps} pas DDIM)")
    return stats


def run_bloodmnist_pipeline(
    epochs: int = 40,
    ddim_steps: int = 50,
    quick: bool = False,
    resume: bool = False,
    skip_training: bool = False,
) -> Dict[str, object]:
    """Entraîne (ou recharge) la diffusion 2D, reconstruit les 3 splits et évalue D / E."""
    device = get_device()
    suffix = "_quick" if quick else ""
    print(f"[BloodMNIST 64x64] Exécution sur {device}{' (mode rapide)' if quick else ''}")

    corr = load_bloodmnist_corrupted(resolution=64)
    ckpt_path = CHECKPOINTS_DIR / f"diffusion_bloodmnist_64{suffix}.pt"

    # 1. Entraînement UNIQUEMENT sur les images corrompues (train / val).
    if skip_training:
        bundle = load_image_diffusion_bundle(ckpt_path, device=device)
        print(f"  Checkpoint rechargé : {ckpt_path.name} (meilleure époque {bundle.best_epoch})")
    else:
        cfg = ImageDiffusionConfig(epochs=1 if quick else epochs)
        bundle = train_image_diffusion(
            corr, cfg, device=device, checkpoint_path=ckpt_path, resume=resume,
            max_train_batches=20 if quick else None, log_every_batches=10 if quick else 50,
        )
    plot_training_curves(
        bundle.history, bundle.best_epoch, "Masked diffusion 2D on BloodMNIST 64x64",
        PART3_FIG_DIR / f"diffusion_bloodmnist_training_curves{suffix}.png",
    )

    # 2. Reconstruction batchée des 3 splits par DDIM + RePaint (mise en cache par split).
    steps = 5 if quick else ddim_steps
    t0 = time.time()
    rec = reconstruct_bloodmnist_with_diffusion(
        bundle, corr, ddim_steps=steps, device=device,
        cache_dir=None if quick else RECONSTRUCTIONS_DIR,
        max_images_per_split=512 if quick else None,
    )
    print(f"  Reconstruction des 3 splits en {(time.time() - t0) / 60:.1f} min ({steps} pas DDIM)")
    check_images_contract(rec, corr)

    # 3. Évaluation officielle (seul endroit où interviennent les données propres, via src/common).
    clean = load_bloodmnist_clean(resolution=64)
    if quick:
        n = 512
        corr = {key: v[:n] for key, v in corr.items()}
        clean = {key: v[:n] for key, v in clean.items()}
    cnn_epochs = 2 if quick else 15
    ref_metrics, clean_cnn_bundle = run_bloodmnist_reference_configs(clean, corr, epochs=cnn_epochs, device=device)
    ref_path = METRICS_DIR / "reference_abc_bloodmnist_64.json"
    if not quick and not ref_path.exists():
        save_metrics_json({"dataset": "bloodmnist_64", "configs": ref_metrics}, ref_path)
    print(
        f"  Ref A Acc={ref_metrics['A']['accuracy']:.4f} | "
        f"B={ref_metrics['B']['accuracy']:.4f} | C={ref_metrics['C']['accuracy']:.4f}"
    )

    report = evaluate_bloodmnist_reconstruction(
        method_name=METHOD_NAME,
        author=AUTHOR,
        clean_data=clean,
        corr_data=corr,
        rec_data=rec,
        ref_metrics=ref_metrics,
        clean_cnn_bundle=clean_cnn_bundle,
        epochs=cnn_epochs,
        device=device,
        save_json=not quick,
    )
    post = report["a_posteriori"]
    print(
        f"  [{METHOD_NAME}] PSNR={report['a_priori']['psnr_missing_db']:.2f} dB | "
        f"Acc_D={post['score_D']['accuracy']:.4f} F1_D={post['score_D']['macro_f1']:.4f} | "
        f"Acc_E={post['score_E']['accuracy']:.4f} F1_E={post['score_E']['macro_f1']:.4f} | "
        f"Recovery acc D={100 * post['recovery_D']['accuracy']:.1f}% E={100 * post['recovery_E']['accuracy']:.1f}%"
    )

    plot_bloodmnist_grid(
        clean["test_images"], corr["test_images"], rec["test_images"], clean["test_labels"],
        title=METHOD_NAME, save_path=PART3_FIG_DIR / f"diffusion_bloodmnist_grid{suffix}.png",
    )
    print(f"  Figures enregistrées dans {PART3_FIG_DIR.relative_to(FIGURES_DIR.parents[1])}")
    return {"report": report, "ref_metrics": ref_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécution Partie 3 (Aurélien) : diffusion masquée")
    parser.add_argument("--dataset", choices=("all", "quijote", "bloodmnist"), default="quijote")
    parser.add_argument("--epochs-1d", type=int, default=300, help="Époques de la diffusion 1D (Quijote).")
    parser.add_argument("--epochs-2d", type=int, default=40, help="Époques de la diffusion 2D (BloodMNIST).")
    parser.add_argument("--ddim-steps", type=int, default=50, help="Nombre de pas DDIM à la reconstruction.")
    parser.add_argument("--n-samples", type=int, default=1, help="Tirages moyennés par spectre (1 = un seul).")
    parser.add_argument("--quick", action="store_true", help="Test de bout en bout en quelques minutes.")
    parser.add_argument("--resume", action="store_true", help="Reprend l'entraînement depuis le checkpoint.")
    parser.add_argument("--skip-training", action="store_true", help="Recharge le checkpoint sans entraîner.")
    parser.add_argument("--benchmark", action="store_true", help="Estime les durées BloodMNIST puis quitte.")
    args = parser.parse_args()

    set_seed(SEED)
    ensure_dirs()
    if args.benchmark:
        run_bloodmnist_benchmark(epochs=args.epochs_2d, ddim_steps=args.ddim_steps)
        return
    if args.dataset in ("all", "quijote"):
        run_quijote_pipeline(
            epochs=args.epochs_1d, ddim_steps=args.ddim_steps, n_samples=args.n_samples,
            quick=args.quick, resume=args.resume, skip_training=args.skip_training,
        )
    if args.dataset in ("all", "bloodmnist"):
        run_bloodmnist_pipeline(
            epochs=args.epochs_2d, ddim_steps=args.ddim_steps,
            quick=args.quick, resume=args.resume, skip_training=args.skip_training,
        )


if __name__ == "__main__":
    main()
