"""AmbientGAN / MisGAN 2D pour la reconstruction d'images BloodMNIST 64x64 (Partie 2 — Paul).

Architecture & Principe :
- Entraînement EXCLUSIVEMENT sur les images corrompues (bloodmnist_64_corrupted_b23-27c.npz,
  split train uniquement).
- Générateur conditionnel U-Net 2D prenant [x_obs (3), obs_mask (1), z_noise (noise_ch)]
  et produisant une image complète x_hat dans [0, 1].
- Avant passage au Discriminateur PatchGAN (SpectralNorm), un masque indépendant M_tilde
  est appliqué à x_hat (principe AmbientGAN / MisGAN), de sorte que D compare :
    - Vraie image corrompue : [(1 - M) * x_real, 1 - M]
    - Fausse image corrompue : [(1 - M_tilde) * x_hat, 1 - M_tilde]
- Combinaison perte adversariale Hinge + cohérence L1 observée + auto-supervision L1
  sur un petit sous-masque supplémentaire.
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
    sample_bloodmnist_mask,
    sample_extra_self_supervised_mask,
)
from .utils import SEED, get_device, set_seed


class ConvBlock(nn.Module):
    """Double convolution 3x3 avec InstanceNorm2d et LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int, use_norm: bool = True) -> None:
        super().__init__()
        layers: List[nn.Module] = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_norm)]
        if use_norm:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=not use_norm))
        if use_norm:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetAmbientGenerator(nn.Module):
    """Générateur U-Net 2D pour BloodMNIST 64x64.

    Utilise Upsample(bilinear) + Conv2d au décodeur pour éviter les artefacts
    en damier (checkerboard artifacts) des ConvTranspose2d.
    """

    def __init__(
        self,
        img_channels: int = 3,
        noise_channels: int = 4,
        base_channels: int = 48,
    ) -> None:
        super().__init__()
        self.img_channels = img_channels
        self.noise_channels = noise_channels
        c = base_channels

        in_ch = img_channels + 1 + noise_channels
        # Encodeur : 64 -> 32 -> 16 -> 8 -> 4
        self.enc1 = ConvBlock(in_ch, c, use_norm=False)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.enc4 = ConvBlock(c * 4, c * 8)

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c * 8, c * 8)

        # Décodeur : 4 -> 8 -> 16 -> 32 -> 64
        self.dec4 = ConvBlock(c * 8 + c * 8, c * 4)
        self.dec3 = ConvBlock(c * 4 + c * 4, c * 2)
        self.dec2 = ConvBlock(c * 2 + c * 2, c)
        self.dec1 = ConvBlock(c + c, c)

        self.out_conv = nn.Conv2d(c, img_channels, kernel_size=1)

    def forward(
        self,
        x_obs: torch.Tensor,
        missing_mask: torch.Tensor,
        z_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, _, h, w = x_obs.shape
        if z_map is None:
            z_map = torch.randn((bsz, self.noise_channels, h, w), device=x_obs.device, dtype=x_obs.dtype)

        obs_mask = 1.0 - missing_mask
        inp = torch.cat([x_obs * obs_mask, obs_mask, z_map], dim=1)

        e1 = self.enc1(inp)              # 64x64
        e2 = self.enc2(self.pool(e1))    # 32x32
        e3 = self.enc3(self.pool(e2))    # 16x16
        e4 = self.enc4(self.pool(e3))    # 8x8

        b = self.bottleneck(self.pool(e4))  # 4x4

        d4 = F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return torch.sigmoid(self.out_conv(d1))


class PatchGANDiscriminator(nn.Module):
    """Discriminateur PatchGAN 2D avec Spectral Normalization.

    Prend en entrée [(1 - M) * x (3), 1 - M (1)] et produit une carte de
    scores locaux (B, 1, 7, 7) sur des images 64x64.
    """

    def __init__(self, img_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        in_ch = img_channels + 1
        c = base_channels
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, c, kernel_size=4, stride=2, padding=1)),       # 32x32
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1)),       # 16x16
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)),   # 8x8
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(c * 4, c * 4, kernel_size=4, stride=1, padding=1)),   # 7x7
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(c * 4, 1, kernel_size=3, stride=1, padding=1)),       # 7x7
        )

    def forward(self, x_corrupted: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        obs_mask = 1.0 - missing_mask
        inp = torch.cat([x_corrupted * obs_mask, obs_mask], dim=1)
        return self.net(inp)


@dataclass
class ImageGANConfig:
    """Hyperparamètres d'entraînement du GAN 2D sur BloodMNIST 64x64."""

    img_channels: int = 3
    noise_channels: int = 4
    g_base_channels: int = 48
    d_base_channels: int = 64
    epochs: int = 40
    batch_size: int = 64
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    betas: Tuple[float, float] = (0.5, 0.999)
    lambda_adv: float = 0.05
    lambda_obs: float = 5.0
    lambda_ss: float = 10.0
    extra_hide_prob: float = 0.10
    use_mask_bank: bool = True
    use_amp: bool = True
    seed: int = SEED


def _to_nchw_float01(images: np.ndarray) -> torch.Tensor:
    """Convertit (N, H, W, 3) uint8 [0, 255] ou float [0, 1] en tensor (N, 3, H, W) float32 [0, 1]."""
    arr = np.asarray(images)
    if arr.dtype == np.uint8 or float(np.max(arr)) > 1.5:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    if arr.ndim == 4 and arr.shape[-1] == 3:
        arr = np.transpose(arr, (0, 3, 1, 2))
    return torch.from_numpy(np.ascontiguousarray(arr))


def _mask_to_n1hw(masks: np.ndarray) -> torch.Tensor:
    """Convertit un masque (N, H, W) ou (N, H, W, 1) ou (N, 1, H, W) en (N, 1, H, W) float32."""
    arr = np.asarray(masks, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    elif arr.ndim == 4 and arr.shape[-1] == 1:
        arr = np.transpose(arr, (0, 3, 1, 2))
    elif arr.ndim == 4 and arr.shape[-1] == 3:
        arr = arr[..., :1]
        arr = np.transpose(arr, (0, 3, 1, 2))
    return torch.from_numpy(np.ascontiguousarray(arr))


def train_image_gan(
    train_images_corrupted: np.ndarray,
    train_missing_masks: np.ndarray,
    config: Optional[ImageGANConfig] = None,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[UNetAmbientGenerator, PatchGANDiscriminator, Dict[str, List[float]]]:
    """Entraîne l'AmbientGAN 2D EXCLUSIVEMENT sur le split train corrompu de BloodMNIST.

    Args:
        train_images_corrupted: tableau (N, 64, 64, 3) uint8 ou float32 [0, 1].
        train_missing_masks: masque booléen/float (N, 64, 64) avec True/1 = manquant.
        config: hyperparamètres ImageGANConfig.
        device: torch.device cible.
        verbose: affiche les logs par époque.

    Returns:
        (generator, discriminator, history)
    """
    cfg = config or ImageGANConfig()
    set_seed(cfg.seed)
    dev = device or get_device()
    use_amp = cfg.use_amp and (dev.type == "cuda")

    x_tensor = _to_nchw_float01(train_images_corrupted)
    m_tensor = _mask_to_n1hw(train_missing_masks)

    dataset = TensorDataset(x_tensor, m_tensor)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(dev.type == "cuda"),
    )

    mask_bank = MaskBankSampler(m_tensor) if cfg.use_mask_bank else None

    generator = UNetAmbientGenerator(
        img_channels=cfg.img_channels,
        noise_channels=cfg.noise_channels,
        base_channels=cfg.g_base_channels,
    ).to(dev)
    discriminator = PatchGANDiscriminator(
        img_channels=cfg.img_channels,
        base_channels=cfg.d_base_channels,
    ).to(dev)

    opt_g = torch.optim.Adam(generator.parameters(), lr=cfg.lr_g, betas=cfg.betas)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=cfg.lr_d, betas=cfg.betas)

    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)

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
            x_real = x_real.to(dev, non_blocking=True)
            m_real = m_real.to(dev, non_blocking=True)
            bsz, _, h, w = x_real.shape

            # --- Mise à jour du Discriminateur PatchGAN ---
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                real_score = discriminator(x_real, m_real)
                loss_d_real = torch.mean(F.relu(1.0 - real_score))

                with torch.no_grad():
                    x_fake_full = generator(x_real, m_real)

                if mask_bank is not None:
                    m_tilde = mask_bank.sample(bsz, device=dev)
                else:
                    m_tilde = sample_bloodmnist_mask(bsz, height=h, width=w, device=dev)

                x_fake_corrupted = apply_corruption(x_fake_full, m_tilde)
                fake_score = discriminator(x_fake_corrupted, m_tilde)
                loss_d_fake = torch.mean(F.relu(1.0 + fake_score))
                loss_d = 0.5 * (loss_d_real + loss_d_fake)

            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            # --- Mise à jour du Générateur U-Net ---
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                extra_mask = sample_extra_self_supervised_mask(
                    m_real, extra_hide_prob=cfg.extra_hide_prob
                )
                m_input = torch.clamp(m_real + extra_mask, 0.0, 1.0)
                x_input = apply_corruption(x_real, m_input)

                x_fake_full = generator(x_input, m_input)

                if mask_bank is not None:
                    m_tilde = mask_bank.sample(bsz, device=dev)
                else:
                    m_tilde = sample_bloodmnist_mask(bsz, height=h, width=w, device=dev)

                x_fake_corrupted = apply_corruption(x_fake_full, m_tilde)
                loss_g_adv = -torch.mean(discriminator(x_fake_corrupted, m_tilde))

                obs_input = 1.0 - m_input
                loss_g_obs = torch.sum(torch.abs(x_fake_full - x_real) * obs_input) / (
                    torch.sum(obs_input) * cfg.img_channels + 1e-6
                )

                if float(torch.sum(extra_mask).item()) > 0.0:
                    loss_g_ss = torch.sum(torch.abs(x_fake_full - x_real) * extra_mask) / (
                        torch.sum(extra_mask) * cfg.img_channels + 1e-6
                    )
                else:
                    loss_g_ss = torch.zeros((), device=dev)

                loss_g = (
                    cfg.lambda_adv * loss_g_adv
                    + cfg.lambda_obs * loss_g_obs
                    + cfg.lambda_ss * loss_g_ss
                )

            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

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

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs):
            print(
                f"[ImageGAN] Epoch {epoch:03d}/{cfg.epochs:03d} | "
                f"D: {history['d_loss'][-1]:.4f} | G: {history['g_loss'][-1]:.4f} | "
                f"obs_L1: {history['g_obs'][-1]:.4f} | ss_L1: {history['g_ss'][-1]:.4f}"
            )

    return generator, discriminator, history


@torch.no_grad()
def reconstruct_bloodmnist_split(
    generator: UNetAmbientGenerator,
    images_corrupted: np.ndarray,
    missing_masks: np.ndarray,
    batch_size: int = 128,
    return_uint8: bool = True,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Reconstruit un split d'images BloodMNIST en conservant EXACTEMENT les pixels observés.

    Respecte le contrat d'interface GEMINI.md :
    - Shape (N, 64, 64, 3), dtype uint8 [0, 255] (par défaut) ou float32 [0, 1].
    - x_rec = (1 - M) * x_obs + M * x_pred.
    """
    dev = device or next(generator.parameters()).device
    generator.eval()

    x_tensor = _to_nchw_float01(images_corrupted)
    m_tensor = _mask_to_n1hw(missing_masks)
    n_total = x_tensor.shape[0]
    preds = np.zeros_like(x_tensor.numpy(), dtype=np.float32)

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        xb = x_tensor[start:end].to(dev)
        mb = m_tensor[start:end].to(dev)
        z_map = torch.zeros(
            (xb.shape[0], generator.noise_channels, xb.shape[2], xb.shape[3]),
            device=dev,
            dtype=xb.dtype,
        )
        pred_b = generator(xb, mb, z_map=z_map)
        # Conservation exacte des pixels observés en float32
        rec_b = (1.0 - mb) * xb + mb * pred_b
        preds[start:end] = rec_b.clamp(0.0, 1.0).cpu().numpy()

    # Retour au format NHWC (N, 64, 64, 3)
    rec_nhwc = np.transpose(preds, (0, 2, 3, 1))
    if return_uint8:
        rec_u8 = np.clip(np.round(rec_nhwc * 255.0), 0, 255).astype(np.uint8)
        # Si l'entrée était déjà uint8, préserver au bit près les pixels observés
        if np.asarray(images_corrupted).dtype == np.uint8:
            m_bool = _mask_to_n1hw(missing_masks).numpy()[:, 0, :, :, None] > 0.5
            rec_u8 = np.where(m_bool, rec_u8, images_corrupted).astype(np.uint8)
        return rec_u8
    return rec_nhwc.astype(np.float32)


def reconstruct_bloodmnist_all_splits(
    generator: UNetAmbientGenerator,
    corrupted_npz: Dict[str, np.ndarray],
    batch_size: int = 128,
    return_uint8: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """Reconstruit les 3 splits (train, val, test) au format attendu par src/common/evaluation.py."""
    outputs: Dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        img_key = f"{split}_images"
        mask_key = f"{split}_s_mask" if f"{split}_s_mask" in corrupted_npz else f"{split}_mask"
        outputs[img_key] = reconstruct_bloodmnist_split(
            generator=generator,
            images_corrupted=corrupted_npz[img_key],
            missing_masks=corrupted_npz[mask_key],
            batch_size=batch_size,
            return_uint8=return_uint8,
            device=device,
        )
    return outputs


def save_image_gan_checkpoint(
    path: Path,
    generator: UNetAmbientGenerator,
    discriminator: PatchGANDiscriminator,
    config: ImageGANConfig,
) -> None:
    """Sauvegarde les poids du GAN 2D dans results/checkpoints/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "config": config.__dict__,
        },
        path,
    )
