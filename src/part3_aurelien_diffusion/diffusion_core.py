"""Briques communes aux deux modèles de diffusion de la Partie 3 (1D P(k) et 2D BloodMNIST).

Contenu :
- embeddings sinusoïdaux (temps de diffusion t, position / nombre d'onde k) ;
- planning de bruit cosinus et bruitage direct q(x_t | x_0) ;
- moyenne mobile exponentielle (EMA) des poids du débruiteur ;
- échantillonneur d'inpainting DDIM avec remplacement RePaint des zones connues.

Convention de paramétrisation : le débruiteur prédit directement x_0 (x0-prediction).
C'est équivalent à la prédiction du bruit epsilon à une pondération de la loss près :
    eps_hat = (x_t - sqrt(alpha_bar_t) * x0_hat) / sqrt(1 - alpha_bar_t).
"""

from __future__ import annotations

import copy
import math
from typing import Callable, Optional

import torch
import torch.nn as nn


def sinusoidal_embedding(values: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Embedding sinusoïdal standard (Transformer / DDPM) d'un vecteur de scalaires (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=values.device, dtype=torch.float32) / half
    )
    args = values.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def cosine_alpha_bar(n_timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Planning cosinus (Nichol & Dhariwal 2021) : retourne alpha_bar_t pour t = 0..T-1."""
    steps = torch.arange(n_timesteps + 1, dtype=torch.float64)
    f = torch.cos(((steps / n_timesteps) + s) / (1.0 + s) * math.pi / 2.0) ** 2
    alpha_bar = f / f[0]
    betas = (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-6, 0.999)
    return torch.cumprod(1.0 - betas, dim=0).float()


class DiffusionSchedule:
    """Planning de bruit discret et opérations associées (bruitage direct, grille DDIM)."""

    def __init__(self, n_timesteps: int = 1000, device: Optional[torch.device] = None) -> None:
        self.n_timesteps = n_timesteps
        self.alpha_bar = cosine_alpha_bar(n_timesteps)
        if device is not None:
            self.alpha_bar = self.alpha_bar.to(device)

    def to(self, device: torch.device) -> "DiffusionSchedule":
        self.alpha_bar = self.alpha_bar.to(device)
        return self

    def _ab(self, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bar[t]
        return ab.view(-1, *([1] * (like.dim() - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Bruitage direct : x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps."""
        ab = self._ab(t, x0)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise

    def ddim_timesteps(self, n_steps: int) -> list[int]:
        """Sous-grille décroissante de n_steps instants, de T-1 jusqu'à 0."""
        n_steps = max(1, min(n_steps, self.n_timesteps))
        ts = torch.linspace(self.n_timesteps - 1, 0, n_steps).round().long().tolist()
        out: list[int] = []
        for t in ts:
            if not out or t != out[-1]:
                out.append(int(t))
        return out


class EMA:
    """Moyenne mobile exponentielle des poids (avec montée en charge progressive du decay)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.n_updates = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.n_updates += 1
        d = min(self.decay, (1.0 + self.n_updates) / (10.0 + self.n_updates))
        for p_ema, p in zip(self.shadow.parameters(), model.parameters()):
            p_ema.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for b_ema, b in zip(self.shadow.buffers(), model.buffers()):
            b_ema.copy_(b)


@torch.no_grad()
def ddim_repaint_sample(
    predict_x0: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_known: torch.Tensor,
    known_mask: torch.Tensor,
    schedule: DiffusionSchedule,
    n_steps: int = 50,
    eta: float = 0.0,
    x0_clip: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Inpainting par DDIM avec remplacement RePaint des coordonnées connues.

    À chaque instant t de la sous-grille DDIM :
      1. (RePaint) les coordonnées connues sont resynchronisées avec une version bruitée
         de l'observation réelle, tirée selon q(x_t | x_obs) ;
      2. le débruiteur estime x0_hat à partir de x_t complet ;
      3. un pas DDIM (déterministe si eta = 0) produit x_{t_prev}.
    Seules les coordonnées inconnues sont donc réellement générées.

    Paramètres
    ----------
    predict_x0 : fonction (x_t, t_batch) -> x0_hat, le conditionnement étant déjà capturé.
    x_known    : valeurs observées (0 là où inconnu), même shape que l'échantillon.
    known_mask : 1.0 = coordonnée observée, 0.0 = coordonnée à générer.
    """
    dev = x_known.device

    def randn() -> torch.Tensor:
        # Tirage sur CPU avec générateur dédié pour un résultat identique quel que soit le device.
        if generator is None:
            return torch.randn_like(x_known)
        return torch.randn(x_known.shape, generator=generator).to(dev)

    ts = schedule.ddim_timesteps(n_steps)
    x = randn()
    for i, t in enumerate(ts):
        ab_t = schedule.alpha_bar[t]
        ab_prev = schedule.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=dev)

        x_known_t = ab_t.sqrt() * x_known + (1.0 - ab_t).sqrt() * randn()
        x = known_mask * x_known_t + (1.0 - known_mask) * x

        t_batch = torch.full((x.shape[0],), t, device=dev, dtype=torch.long)
        x0_hat = predict_x0(x, t_batch)
        if x0_clip is not None:
            x0_hat = x0_hat.clamp(-x0_clip, x0_clip)

        eps_hat = (x - ab_t.sqrt() * x0_hat) / (1.0 - ab_t).sqrt()
        sigma = eta * ((1.0 - ab_prev) / (1.0 - ab_t)).sqrt() * (1.0 - ab_t / ab_prev).sqrt()
        dir_coef = (1.0 - ab_prev - sigma**2).clamp(min=0.0).sqrt()
        x = ab_prev.sqrt() * x0_hat + dir_coef * eps_hat
        if eta > 0.0 and i + 1 < len(ts):
            x = x + sigma * randn()

    return known_mask * x_known + (1.0 - known_mask) * x
