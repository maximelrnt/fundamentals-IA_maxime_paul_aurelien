"""Opérateurs de corruption simulée pour AmbientGAN / MisGAN (Partie 2 — Paul).

Principe clé (AmbientGAN / MisGAN) :
Avant de passer la sortie complète x_hat du générateur au discriminateur,
on lui applique un masque de corruption indépendant M_tilde tiré selon la même
loi que les données corrompues réelles (ou tiré directement dans la banque de
masques observés du jeu d'entraînement).

Convention stricte partout dans le projet :
- mask == 1.0 (ou True)  : entrée MANQUANTE (corrompue)
- mask == 0.0 (ou False) : entrée OBSERVÉE
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch


def sample_pk_mask(
    batch_size: int,
    n_bins: int = 500,
    min_removed: int = 350,
    max_removed: int = 400,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Génère un batch de masques 1D pour Quijote P(k) (350 à 400 bins manquants).

    Returns:
        missing_mask: float32 (B, n_bins) avec 1.0 = manquant, 0.0 = observé.
    """
    n_removed = torch.randint(
        low=min_removed,
        high=max_removed + 1,
        size=(batch_size, 1),
        device=device,
    )
    # Tire une permutation aléatoire par échantillon via argsort de bruit uniforme
    noise = torch.rand((batch_size, n_bins), device=device)
    ranks = torch.argsort(torch.argsort(noise, dim=1), dim=1)
    missing_mask = (ranks < n_removed).to(torch.float32)
    return missing_mask


def sample_bloodmnist_mask(
    batch_size: int,
    height: int = 64,
    width: int = 64,
    block_frac_range: Tuple[float, float] = (0.23, 0.27),
    pixel_frac_range: Tuple[float, float] = (0.23, 0.27),
    center_jitter_frac: float = 0.15,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Génère un batch de masques 2D simulant la corruption BloodMNIST 64x64.

    Loi de corruption du sujet :
    - Un bloc carré central décalé aléatoirement couvrant b ~ U(0.23, 0.27)
      de la surface totale de l'image.
    - Des pixels aléatoires hors bloc couvrant p ~ U(0.23, 0.27) des pixels
      de l'image (total moyen ~50% de pixels manquants).

    Returns:
        missing_mask: float32 (B, 1, H, W) avec 1.0 = manquant, 0.0 = observé.
    """
    masks = torch.zeros((batch_size, 1, height, width), dtype=torch.float32, device=device)
    total_pixels = height * width
    max_jitter_y = int(round(height * center_jitter_frac))
    max_jitter_x = int(round(width * center_jitter_frac))

    for i in range(batch_size):
        b_frac = float(torch.empty(1).uniform_(*block_frac_range).item())
        p_frac = float(torch.empty(1).uniform_(*pixel_frac_range).item())

        side = max(1, min(height, width, int(round(math.sqrt(b_frac * total_pixels)))))
        cy = height // 2 + int(torch.randint(-max_jitter_y, max_jitter_y + 1, (1,)).item())
        cx = width // 2 + int(torch.randint(-max_jitter_x, max_jitter_x + 1, (1,)).item())

        y0 = max(0, min(height - side, cy - side // 2))
        x0 = max(0, min(width - side, cx - side // 2))

        block_mask = torch.zeros((height, width), dtype=torch.bool, device=device)
        block_mask[y0 : y0 + side, x0 : x0 + side] = True

        # Bruit impulsionnel hors bloc
        outside_count = int((~block_mask).sum().item())
        if outside_count > 0:
            # p_frac est exprimé par rapport à la surface totale ; on ajuste sur l'extérieur
            prob_outside = min(1.0, (p_frac * total_pixels) / outside_count)
            rand_mask = (torch.rand((height, width), device=device) < prob_outside) & (~block_mask)
            full_mask = block_mask | rand_mask
        else:
            full_mask = block_mask

        masks[i, 0] = full_mask.to(torch.float32)

    return masks


class MaskBankSampler:
    """Tire des masques indépendants M_tilde dans la banque des masques réels du train.

    Avantage théorique (MisGAN / AmbientGAN) : garantit que la loi de M_tilde
    appliquée au générateur correspond exactement à la distribution empirique
    des masques réels du jeu d'entraînement, sans aucun écart de modélisation.
    """

    def __init__(self, train_missing_masks: np.ndarray | torch.Tensor) -> None:
        if isinstance(train_missing_masks, np.ndarray):
            arr = torch.from_numpy(train_missing_masks.astype(np.float32))
        else:
            arr = train_missing_masks.detach().to(dtype=torch.float32).cpu()

        # Pour les images (N, H, W), on ajoute l'axe canal -> (N, 1, H, W)
        if arr.ndim == 3:
            arr = arr.unsqueeze(1)
        self.masks = arr
        self.n_masks = int(arr.shape[0])

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """Retourne un batch aléatoire de masques (float32, 1.0 = manquant)."""
        idx = torch.randint(0, self.n_masks, (batch_size,))
        return self.masks[idx].to(device=device, non_blocking=True)


def apply_corruption(x: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
    """Applique un masque de corruption (1 = manquant -> 0, 0 = observé -> conservé)."""
    obs_mask = 1.0 - missing_mask
    return x * obs_mask


def sample_extra_self_supervised_mask(
    missing_mask: torch.Tensor,
    extra_hide_prob: float = 0.10,
) -> torch.Tensor:
    """Masque aléatoirement une fraction supplémentaire des entrées observées.

    Utilisé pendant l'entraînement du générateur pour fournir un signal L1
    auto-supervisé sur des pixels/bins observés temporairement cachés,
    en complément du signal adversarial AmbientGAN.

    Returns:
        extra_mask: float32 (même shape que missing_mask), 1.0 sur les entrées
            qui étaient observées mais temporairement masquées au générateur.
    """
    if extra_hide_prob <= 0.0:
        return torch.zeros_like(missing_mask)
    obs_mask = 1.0 - missing_mask
    rand_hide = (torch.rand_like(missing_mask) < extra_hide_prob).to(missing_mask.dtype)
    return obs_mask * rand_hide
