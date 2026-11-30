"""Masked VAE 1D pour la reconstruction de spectres cosmologiques Quijote P(k).

Principe d'entraînement SANS données propres (ELBO masquée) :
- L'encodeur reçoit la concaténation [x_norm_obs, obs_mask] de dimension 2 * 500
  (où obs_mask = 1 si le bin est observé, 0 s'il est manquant).
- Un léger masquage auto-supervisé supplémentaire (extra_drop_prob) peut être appliqué
  à l'entrée de l'encodeur pendant l'entraînement afin d'obliger le décodeur à prédire
  des bins non vus à l'entrée tout en évaluant la loss uniquement sur les bins réellement
  observés dans le dataset corrompu.
- La loss de reconstruction est calculée EXCLUSIVEMENT sur les bins observés :
      L_rec = sum_{j in obs} (x_j - x_hat_j)^2 / |obs|
  combinée à une divergence KL avec warm-up (beta-annealing).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.common.config import SEED, get_device, set_seed
from src.common.datasets import (
    compute_log_pk_stats,
    enforce_observed_pk,
    standardize_log_pk,
)


class MaskedVAE1D(nn.Module):
    """VAE conditionné par le masque d'observation pour données tabulaires 1D P(k)."""

    def __init__(
        self,
        input_dim: int = 500,
        hidden_dims: tuple[int, int] = (512, 256),
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encodeur : [x_obs_filled, obs_mask] -> (mu, logvar)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(hidden_dims[1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[1], latent_dim)

        # Décodeur : z -> spectre complet standardisé (500 bins)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.GELU(),
            nn.Linear(hidden_dims[1], hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Linear(hidden_dims[0], input_dim),
        )

    def encode(self, x_filled: torch.Tensor, obs_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(torch.cat([x_filled * obs_mask, obs_mask], dim=-1))
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-10.0, max=10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(
        self,
        x_filled: torch.Tensor,
        obs_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x_filled, obs_mask)
        z = mu if deterministic else self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar


def masked_vae_1d_loss(
    x_true: torch.Tensor,
    x_hat: torch.Tensor,
    obs_mask: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ELBO masquée : MSE uniquement sur obs_mask == 1 + beta * KL."""
    sq_err = ((x_hat - x_true) ** 2) * obs_mask
    rec_loss = (sq_err.sum(dim=-1) / obs_mask.sum(dim=-1).clamp(min=1.0)).mean()
    kl_loss = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1)).mean()
    return rec_loss + beta * kl_loss, rec_loss, kl_loss


@dataclass
class TrainedVAE1DBundle:
    """VAE 1D entraîné avec statistiques du train corrompu."""

    model: MaskedVAE1D
    x_mean: np.ndarray
    x_std: np.ndarray
    best_val_loss: float
    best_epoch: int


def train_masked_vae_1d(
    pk_corrupted: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    latent_dim: int = 16,
    epochs: int = 250,
    batch_size: int = 64,
    lr: float = 1e-3,
    beta_max: float = 5e-3,
    warmup_epochs: int = 30,
    extra_drop_prob: float = 0.15,
    seed: int = SEED,
    device: Optional[torch.device] = None,
) -> TrainedVAE1DBundle:
    """Entraîne MaskedVAE1D uniquement sur pk_corrupted (train/val)."""
    set_seed(seed)
    dev = device or get_device()

    x_mean, x_std = compute_log_pk_stats(pk_corrupted[train_indices])
    X_all = standardize_log_pk(pk_corrupted, x_mean, x_std, fill_missing_with_zero=True)
    obs_all = (~np.isnan(pk_corrupted)).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_all[train_indices]),
            torch.from_numpy(obs_all[train_indices]),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_all[val_indices]).to(dev)
    M_va_t = torch.from_numpy(obs_all[val_indices]).to(dev)

    model = MaskedVAE1D(input_dim=pk_corrupted.shape[1], latent_dim=latent_dim).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        beta = beta_max * min(1.0, epoch / max(warmup_epochs, 1))
        model.train()
        for xb, mb in train_loader:
            xb, mb = xb.to(dev), mb.to(dev)
            if extra_drop_prob > 0.0:
                keep = (torch.rand_like(mb) > extra_drop_prob).float()
                mb_in = mb * keep
            else:
                mb_in = mb

            optimizer.zero_grad()
            x_hat, mu, logvar = model(xb, mb_in, deterministic=False)
            loss, _, _ = masked_vae_1d_loss(xb, x_hat, mb, mu, logvar, beta=beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            x_hat_va, mu_va, logvar_va = model(X_va_t, M_va_t, deterministic=True)
            val_loss, _, _ = masked_vae_1d_loss(
                X_va_t, x_hat_va, M_va_t, mu_va, logvar_va, beta=beta_max
            )
            val_loss_f = float(val_loss.item())
        if val_loss_f < best_val_loss:
            best_val_loss = val_loss_f
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return TrainedVAE1DBundle(
        model=model,
        x_mean=x_mean,
        x_std=x_std,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
    )


def reconstruct_pk_with_vae(
    bundle: TrainedVAE1DBundle,
    pk_corrupted: np.ndarray,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Reconstruit les bins manquants de pk_corrupted avec le VAE 1D entraîné."""
    dev = device or get_device()
    X_all = standardize_log_pk(
        pk_corrupted, bundle.x_mean, bundle.x_std, fill_missing_with_zero=True
    )
    obs_all = (~np.isnan(pk_corrupted)).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_all), torch.from_numpy(obs_all)),
        batch_size=batch_size,
        shuffle=False,
    )
    bundle.model.to(dev).eval()
    preds = []
    with torch.no_grad():
        for xb, mb in loader:
            x_hat, _, _ = bundle.model(xb.to(dev), mb.to(dev), deterministic=True)
            preds.append(x_hat.cpu().numpy())

    norm_pred = np.concatenate(preds, axis=0)
    log_pred = np.clip(norm_pred * bundle.x_std[None, :] + bundle.x_mean[None, :], -10.0, 10.0)
    pk_pred = (10.0**log_pred).astype(np.float32)
    return enforce_observed_pk(pk_corrupted, pk_pred)
