"""Masked Conv2D VAE pour la reconstruction d'images BloodMNIST 64x64.

Principe d'entraînement SANS données propres (ELBO masquée) :
- L'encodeur reçoit 4 canaux en entrée : [R, G, B, obs_mask] où obs_mask = 1 sur les
  pixels observés et 0 sur les pixels manquants.
- La loss de reconstruction (MSE + L1) est calculée EXCLUSIVEMENT sur les pixels observés.
- Un léger dropout aléatoire supplémentaire sur les pixels observés en entrée de l'encodeur
  permet au réseau d'apprendre à combler des zones manquantes sans jamais voir d'image clean.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.common.config import SEED, get_device, set_seed
from src.common.datasets import enforce_observed_images


class MaskedConvVAE2D(nn.Module):
    """VAE convolutionnel 2D conditionné par le masque d'observation (images 64x64x3)."""

    def __init__(self, latent_dim: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        # Entrée : (B, 4, 64, 64) -> (B, 256, 4, 4)
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

        # Décodeur : z -> (B, 3, 64, 64) dans [0, 1]
        self.fc_dec = nn.Linear(latent_dim, 256 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(
        self, x: torch.Tensor, obs_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x * obs_mask, obs_mask], dim=1)
        h = torch.flatten(self.encoder(inp), 1)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-10.0, max=10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, 256, 4, 4)
        return self.decoder(h)

    def forward(
        self,
        x: torch.Tensor,
        obs_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, obs_mask)
        z = mu if deterministic else self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def masked_vae_2d_loss(
    x_true: torch.Tensor,
    x_hat: torch.Tensor,
    obs_mask: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ELBO masquée 2D : MSE sur les pixels observés uniquement + beta * KL."""
    m3 = obs_mask.expand_as(x_true)
    sq_err = ((x_hat - x_true) ** 2) * m3
    rec_loss = (sq_err.sum(dim=(1, 2, 3)) / m3.sum(dim=(1, 2, 3)).clamp(min=1.0)).mean()
    kl_loss = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()
    return rec_loss + beta * kl_loss, rec_loss, kl_loss


def _prep_image_tensors(
    images: np.ndarray, mask_missing: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convertit images uint8 (N, H, W, 3) et mask_missing (N, H, W) en tenseurs NCHW."""
    x = images.astype(np.float32) / 255.0
    x_t = torch.from_numpy(np.transpose(x, (0, 3, 1, 2)).copy())
    obs_t = torch.from_numpy((~mask_missing).astype(np.float32)[:, None, :, :].copy())
    return x_t, obs_t


@dataclass
class TrainedVAE2DBundle:
    """VAE 2D entraîné sur BloodMNIST corrompu."""

    model: MaskedConvVAE2D
    best_val_loss: float
    best_epoch: int


def train_masked_vae_2d(
    corr_data: Dict[str, np.ndarray],
    latent_dim: int = 128,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    beta_max: float = 5e-4,
    warmup_epochs: int = 10,
    extra_drop_prob: float = 0.1,
    seed: int = SEED,
    device: Optional[torch.device] = None,
) -> TrainedVAE2DBundle:
    """Entraîne MaskedConvVAE2D uniquement sur corr_data (train/val corrompus)."""
    set_seed(seed)
    dev = device or get_device()

    X_tr, M_tr = _prep_image_tensors(corr_data["train_images"], corr_data["train_mask"])
    X_va, M_va = _prep_image_tensors(corr_data["val_images"], corr_data["val_mask"])

    train_loader = DataLoader(TensorDataset(X_tr, M_tr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_va, M_va), batch_size=batch_size, shuffle=False)

    model = MaskedConvVAE2D(latent_dim=latent_dim).to(dev)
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
                mb_in = mb * (torch.rand_like(mb) > extra_drop_prob).float()
            else:
                mb_in = mb

            optimizer.zero_grad()
            x_hat, mu, logvar = model(xb, mb_in, deterministic=False)
            loss, _, _ = masked_vae_2d_loss(xb, x_hat, mb, mu, logvar, beta=beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        val_loss_sum = 0.0
        n_val = 0
        with torch.no_grad():
            for xb, mb in val_loader:
                xb, mb = xb.to(dev), mb.to(dev)
                x_hat, mu, logvar = model(xb, mb, deterministic=True)
                loss, _, _ = masked_vae_2d_loss(xb, x_hat, mb, mu, logvar, beta=beta_max)
                val_loss_sum += float(loss.item()) * xb.size(0)
                n_val += xb.size(0)
        val_loss = val_loss_sum / max(n_val, 1)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return TrainedVAE2DBundle(model=model, best_val_loss=best_val_loss, best_epoch=best_epoch)


def reconstruct_bloodmnist_with_vae(
    bundle: TrainedVAE2DBundle,
    corr_data: Dict[str, np.ndarray],
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """Reconstruit les splits train/val/test de BloodMNIST avec le VAE 2D entraîné."""
    dev = device or get_device()
    bundle.model.to(dev).eval()
    rec: Dict[str, np.ndarray] = {}

    for split in ("train", "val", "test"):
        imgs = corr_data[f"{split}_images"]
        masks = corr_data[f"{split}_mask"]
        X_t, M_t = _prep_image_tensors(imgs, masks)
        loader = DataLoader(TensorDataset(X_t, M_t), batch_size=batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for xb, mb in loader:
                x_hat, _, _ = bundle.model(xb.to(dev), mb.to(dev), deterministic=True)
                preds.append(x_hat.cpu().numpy())
        pred_nchw = np.concatenate(preds, axis=0)
        pred_nhwc = np.transpose(pred_nchw, (0, 2, 3, 1))
        rec[f"{split}_images"] = enforce_observed_images(imgs, masks, pred_nhwc)
    return rec
