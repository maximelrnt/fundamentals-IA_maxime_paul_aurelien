"""Configuration globale, chemins relatifs, seed et sélection du périphérique."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
METRICS_DIR: Path = RESULTS_DIR / "metrics"
RECONSTRUCTIONS_DIR: Path = RESULTS_DIR / "reconstructions"
CHECKPOINTS_DIR: Path = RESULTS_DIR / "checkpoints"
FIGURES_DIR: Path = PROJECT_ROOT / "rendu_pdf" / "figures"

QUIJOTE_PARAM_NAMES: tuple[str, ...] = ("Om", "Ob", "h", "ns", "s8")
BLOODMNIST_CLASS_NAMES: tuple[str, ...] = (
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature_granulocytes",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
)


def set_seed(seed: int = SEED) -> None:
    """Fixe toutes les graines aléatoires pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Retourne le meilleur périphérique disponible (CUDA, Apple MPS, ou CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dirs() -> None:
    """Crée les dossiers de sortie standard si absents."""
    for d in (METRICS_DIR, RECONSTRUCTIONS_DIR, CHECKPOINTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
