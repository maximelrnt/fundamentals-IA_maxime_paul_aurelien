"""AmbientGAN / MisGAN 1D pour la reconstruction de spectres Quijote P(k) (Partie 2 — Paul).

Architecture & Principe :
- Entraînement EXCLUSIVEMENT sur les spectres corrompus (quijote_pk_corrupted.npz,
  split train uniquement).
- Le Générateur conditionnel G(x_obs, obs_mask, z) produit un spectre complet x_hat
  dans l'espace log10(P(k)) standardisé.
- Avant passage au Discriminateur D (avec Spectral Normalization), un masque de
  corruption indépendant M_tilde est appliqué à x_hat (principe AmbientGAN / MisGAN),
  de sorte que D compare :
    - Vrai corrompu : [(1 - M) * x_real, 1 - M]
    - Faux corrompu : [(1 - M_tilde) * x_hat, 1 - M_tilde]
- La loss du générateur combine :
    1. Perte adversariale (Hinge GAN)
    2. Cohérence L1 sur les bins observés
    3. Signal auto-supervisé L1 sur une petite fraction de bins observés temporairement cachés
    4. Légère régularisation de régularité du 2e ordre (TV2) pour limiter les pics non physiques
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, TensorDataset

from .corruption import (
    MaskBankSampler,
    apply_corruption,
    sample_extra_self_supervised_mask,
    sample_pk_mask,
)
from .utils import (
    QuijoteCorruptedNormalizer,
    SEED,
    get_device,
    set_seed,
)


class ResMLPBlock(nn.Module):
    """Bloc résiduel MLP avec LayerNorm et activation SiLU."""

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.silu(self.norm1(x)))
        h = self.dropout(h)
        h = self.fc2(F.silu(self.norm2(h)))
        return x + h


class TabularAmbientGenerator(nn.Module):
    """Générateur conditionnel 1D ResMLP pour spectres P(k) (500 bins).

    Entrée : concaténation de [x_obs (D), obs_mask (D), z (latent_dim)].
    Sortie : spectre complet x_hat (D) en espace log10(P(k)) standardisé.
    """

    def __init__(
        self,
        n_bins: int = 500,
        latent_dim: int = 64,
        hidden_dim: int = 512,
        n_blocks: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_bins = n_bins
        self.latent_dim = latent_dim

        in_dim = 2 * n_bins + latent_dim
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResMLPBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, n_bins)

    def forward(
        self,
        x_obs: torch.Tensor,
        missing_mask: torch.Tensor,
        z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = x_obs.shape[0]
        if z is None:
            z = torch.randn((batch_size, self.latent_dim), device=x_obs.device, dtype=x_obs.dtype)
        obs_mask = 1.0 - missing_mask
        inp = torch.cat([x_obs * obs_mask, obs_mask, z], dim=1)
        h = self.input_proj(inp)
        for block in self.blocks:
            h = block(h)
        return self.output_proj(F.silu(self.out_norm(h)))


class TabularAmbientDiscriminator(nn.Module):
    """Discriminateur 1D avec Spectral Normalization pour AmbientGAN sur P(k).

    Reçoit un spectre corrompu [(1 - M) * x, 1 - M] et renvoie un score scalaire.
    """

    def __init__(self, n_bins: int = 500, hidden_dim: int = 512) -> None:
        super().__init__()
        in_dim = 2 * n_bins
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(in_dim, hidden_dim)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden_dim, hidden_dim)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden_dim // 2, 1)),
        )

    def forward(self, x_corrupted: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        obs_mask = 1.0 - missing_mask
        inp = torch.cat([x_corrupted * obs_mask, obs_mask], dim=1)
        return self.net(inp)


@dataclass
class TabularGANConfig:
    """Hyperparamètres d'entraînement du GAN 1D sur Quijote P(k)."""

    n_bins: int = 500
    latent_dim: int = 64
    g_hidden_dim: int = 512
    g_blocks: int = 4
    d_hidden_dim: int = 512
    dropout: float = 0.05
    epochs: int = 200
    batch_size: int = 64
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    betas: Tuple[float, float] = (0.5, 0.999)
    n_critic: int = 1
    lambda_adv: float = 0.1
    lambda_obs: float = 5.0
    lambda_ss: float = 10.0
    lambda_smooth: float = 0.05
    extra_hide_prob: float = 0.15
    use_mask_bank: bool = True
    seed: int = SEED


def _second_order_smoothness(x: torch.Tensor) -> torch.Tensor:
    """Régularisation de régularité du 2e ordre le long des bins k."""
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    return torch.mean(d2.pow(2))


def train_tabular_gan(
    pk_train_corrupted: np.ndarray,
    config: Optional[TabularGANConfig] = None,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[TabularAmbientGenerator, TabularAmbientDiscriminator, QuijoteCorruptedNormalizer, Dict[str, List[float]]]:
    """Entraîne l'AmbientGAN 1D EXCLUSIVEMENT sur le split train corrompu de Quijote.

    Args:
        pk_train_corrupted: tableau (N_train, 500) contenant des NaN sur les bins manquants.
        config: hyperparamètres TabularGANConfig.
        device: torch.device cible (auto-détecté si None).
        verbose: affiche l'avancement périodiquement.

    Returns:
        (generator, discriminator, normalizer, history)
    """
    cfg = config or TabularGANConfig()
    set_seed(cfg.seed)
    dev = device or get_device()

    # 1. Normalisation sans fuite (uniquement bins observés du train corrompu)
    normalizer = QuijoteCorruptedNormalizer().fit(pk_train_corrupted)
    x_norm, missing_mask_np = normalizer.transform(pk_train_corrupted)

    x_tensor = torch.from_numpy(x_norm)
    m_tensor = torch.from_numpy(missing_mask_np.astype(np.float32))
    dataset = TensorDataset(x_tensor, m_tensor)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    mask_bank = MaskBankSampler(missing_mask_np) if cfg.use_mask_bank else None

    # 2. Modèles et optimiseurs
    generator = TabularAmbientGenerator(
        n_bins=cfg.n_bins,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.g_hidden_dim,
        n_blocks=cfg.g_blocks,
        dropout=cfg.dropout,
    ).to(dev)
    discriminator = TabularAmbientDiscriminator(
        n_bins=cfg.n_bins,
        hidden_dim=cfg.d_hidden_dim,
    ).to(dev)

    opt_g = torch.optim.Adam(generator.parameters(), lr=cfg.lr_g, betas=cfg.betas)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=cfg.lr_d, betas=cfg.betas)

    history: Dict[str, List[float]] = {
        "d_loss": [],
        "g_loss": [],
        "g_adv": [],
        "g_obs": [],
        "g_ss": [],
    }

    for epoch in range(1, cfg.epochs + 1):
        generator.train()
        discriminator.train()

        ep_d, ep_g, ep_adv, ep_obs, ep_ss = 0.0, 0.0, 0.0, 0.0, 0.0
        n_batches = 0

        for x_real, m_real in loader:
            x_real = x_real.to(dev)
            m_real = m_real.to(dev)
            bsz = x_real.shape[0]
            obs_real = 1.0 - m_real

            # --- Mise à jour du Discriminateur (Hinge Loss + opérateur AmbientGAN) ---
            for _ in range(cfg.n_critic):
                opt_d.zero_grad(set_to_none=True)

                real_score = discriminator(x_real, m_real)
                loss_d_real = torch.mean(F.relu(1.0 - real_score))

                with torch.no_grad():
                    x_fake_full = generator(x_real, m_real)

                if mask_bank is not None:
                    m_tilde = mask_bank.sample(bsz, device=dev)
                else:
                    m_tilde = sample_pk_mask(bsz, n_bins=cfg.n_bins, device=dev)

                x_fake_corrupted = apply_corruption(x_fake_full, m_tilde)
                fake_score = discriminator(x_fake_corrupted, m_tilde)
                loss_d_fake = torch.mean(F.relu(1.0 + fake_score))

                loss_d = 0.5 * (loss_d_real + loss_d_fake)
                loss_d.backward()
                opt_d.step()

            # --- Mise à jour du Générateur ---
            opt_g.zero_grad(set_to_none=True)

            # Masquage auto-supervisé supplémentaire sur une fraction des bins observés
            extra_mask = sample_extra_self_supervised_mask(m_real, extra_hide_prob=cfg.extra_hide_prob)
            m_input = torch.clamp(m_real + extra_mask, 0.0, 1.0)
            x_input = apply_corruption(x_real, m_input)

            x_fake_full = generator(x_input, m_input)

            # Opérateur de corruption indépendant avant le discriminateur
            if mask_bank is not None:
                m_tilde = mask_bank.sample(bsz, device=dev)
            else:
                m_tilde = sample_pk_mask(bsz, n_bins=cfg.n_bins, device=dev)

            x_fake_corrupted = apply_corruption(x_fake_full, m_tilde)
            loss_g_adv = -torch.mean(discriminator(x_fake_corrupted, m_tilde))

            # Cohérence L1 sur les bins observés donnés en entrée
            obs_input = 1.0 - m_input
            loss_g_obs = torch.sum(torch.abs(x_fake_full - x_real) * obs_input) / (
                torch.sum(obs_input) + 1e-6
            )

            # Auto-supervision L1 sur les bins observés temporairement masqués
            if float(torch.sum(extra_mask).item()) > 0.0:
                loss_g_ss = torch.sum(torch.abs(x_fake_full - x_real) * extra_mask) / (
                    torch.sum(extra_mask) + 1e-6
                )
            else:
                loss_g_ss = torch.zeros((), device=dev)

            loss_smooth = _second_order_smoothness(x_fake_full)

            loss_g = (
                cfg.lambda_adv * loss_g_adv
                + cfg.lambda_obs * loss_g_obs
                + cfg.lambda_ss * loss_g_ss
                + cfg.lambda_smooth * loss_smooth
            )
            loss_g.backward()
            opt_g.step()

            ep_d += float(loss_d.item())
            ep_g += float(loss_g.item())
            ep_adv += float(loss_g_adv.item())
            ep_obs += float(loss_g_obs.item())
            ep_ss += float(loss_g_ss.item())
            n_batches += 1

        history["d_loss"].append(ep_d / max(1, n_batches))
        history["g_loss"].append(ep_g / max(1, n_batches))
        history["g_adv"].append(ep_adv / max(1, n_batches))
        history["g_obs"].append(ep_obs / max(1, n_batches))
        history["g_ss"].append(ep_ss / max(1, n_batches))

        if verbose and (epoch == 1 or epoch % 25 == 0 or epoch == cfg.epochs):
            print(
                f"[TabularGAN] Epoch {epoch:03d}/{cfg.epochs:03d} | "
                f"D: {history['d_loss'][-1]:.4f} | G: {history['g_loss'][-1]:.4f} | "
                f"obs_L1: {history['g_obs'][-1]:.4f} | ss_L1: {history['g_ss'][-1]:.4f}"
            )

    return generator, discriminator, normalizer, history


@torch.no_grad()
def reconstruct_pk(
    generator: TabularAmbientGenerator,
    normalizer: QuijoteCorruptedNormalizer,
    pk_corrupted: np.ndarray,
    batch_size: int = 256,
    n_samples_avg: int = 1,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Reconstruit un tableau de spectres P(k) en conservant EXACTEMENT les bins observés.

    Respecte le contrat d'interface GEMINI.md :
    - float32 de shape (N, 500), strictement positif, sans aucun NaN.
    - x_rec = (1 - M) * x_obs + M * x_pred.
    """
    dev = device or next(generator.parameters()).device
    generator.eval()

    x_norm, missing_mask = normalizer.transform(pk_corrupted)
    n_total = x_norm.shape[0]
    preds_norm = np.zeros_like(x_norm, dtype=np.float32)

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        xb = torch.from_numpy(x_norm[start:end]).to(dev)
        mb = torch.from_numpy(missing_mask[start:end].astype(np.float32)).to(dev)

        if n_samples_avg <= 1:
            z = torch.zeros((xb.shape[0], generator.latent_dim), device=dev, dtype=xb.dtype)
            pred_b = generator(xb, mb, z=z)
        else:
            acc = torch.zeros_like(xb)
            for _ in range(n_samples_avg):
                acc += generator(xb, mb)
            pred_b = acc / float(n_samples_avg)

        preds_norm[start:end] = pred_b.cpu().numpy()

    pk_pred = normalizer.inverse_transform(preds_norm)
    pk_obs = np.asarray(pk_corrupted, dtype=np.float32)

    # Conservation exacte des valeurs observées dans l'espace linéaire original
    pk_rec = np.where(missing_mask, pk_pred, pk_obs).astype(np.float32)
    return pk_rec


def save_tabular_gan_checkpoint(
    path: Path,
    generator: TabularAmbientGenerator,
    discriminator: TabularAmbientDiscriminator,
    normalizer: QuijoteCorruptedNormalizer,
    config: TabularGANConfig,
) -> None:
    """Sauvegarde les poids et statistiques de normalisation dans results/checkpoints/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "normalizer_mean": normalizer.mean,
            "normalizer_std": normalizer.std,
            "config": config.__dict__,
        },
        path,
    )
