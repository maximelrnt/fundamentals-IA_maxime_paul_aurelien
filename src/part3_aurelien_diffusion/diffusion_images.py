"""Diffusion masquée 2D (DDPM / DDIM) pour l'inpainting de BloodMNIST 64x64.

Même principe que la version tabulaire, SANS données propres :
- images corrompues ramenées dans [-1, 1], pixels manquants mis à 0 et signalés par le masque ;
- débruiteur U-Net 2D léger (ResBlocks, embedding de temps, attention en 16x16 et 8x8)
  x0_theta(x_t, t, x_cond, m_cond) recevant 7 canaux : x_t (3), image visible (3), masque (1) ;
- masquage auto-supervisé imitant la corruption réelle : un bloc carré et des pixels isolés
  sont retirés du conditionnement parmi les pixels observés ;
- loss de débruitage calculée EXCLUSIVEMENT sur les pixels réellement observés
  (pixels cachés du conditionnement + pixels visibles avec un poids réduit) ;
- pixels réellement manquants : pas de cible, entrée bruitée obtenue par auto-imputation
  (estimation courante du modèle, sans gradient).

Reconstruction : DDIM (50 pas par défaut) avec remplacement RePaint des pixels connus,
par batches sur les 3 splits (train / val / test), puis `enforce_observed_images`.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.config import SEED, get_device, set_seed
from src.common.datasets import enforce_observed_images

from .diffusion_core import DiffusionSchedule, EMA, ddim_repaint_sample, sinusoidal_embedding


@dataclass
class ImageDiffusionConfig:
    """Hyperparamètres de la diffusion 2D (aucun n'est réglé à l'aide de données propres)."""

    image_size: int = 64
    base_channels: int = 64
    channel_mults: tuple[int, ...] = (1, 2, 2, 4)
    attn_resolutions: tuple[int, ...] = (16, 8)
    n_res_blocks: int = 1
    time_dim: int = 256
    dropout: float = 0.0
    n_timesteps: int = 1000
    epochs: int = 40
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.0
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    hide_block_prob: float = 0.9
    hide_block_side_min: int = 12
    hide_block_side_max: int = 34
    hide_pixel_frac_min: float = 0.05
    hide_pixel_frac_max: float = 0.30
    visible_loss_weight: float = 0.1
    val_subset: int = 512
    seed: int = SEED


class ResBlock2D(nn.Module):
    """Bloc résiduel 2D modulé par l'embedding de temps."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention2D(nn.Module):
    """Auto-attention spatiale (utilisée aux résolutions 16x16 et 8x8)."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return x + out.transpose(1, 2).reshape(b, c, h, w)


class _Stage(nn.Module):
    """Suite de ResBlocks, chacun éventuellement suivi d'une auto-attention."""

    def __init__(self, in_ch: int, out_ch: int, n_blocks: int, use_attn: bool, time_dim: int, dropout: float) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        self.attns = nn.ModuleList()
        for i in range(n_blocks):
            self.blocks.append(ResBlock2D(in_ch if i == 0 else out_ch, out_ch, time_dim, dropout))
            self.attns.append(SelfAttention2D(out_ch) if use_attn else nn.Identity())

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        for blk, attn in zip(self.blocks, self.attns):
            x = attn(blk(x, t_emb))
        return x


class ImageDenoiser2D(nn.Module):
    """U-Net 2D léger prédisant x_0 à partir de (x_t, t, x_cond, m_cond)."""

    def __init__(self, cfg: ImageDiffusionConfig) -> None:
        super().__init__()
        self.time_dim = cfg.time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_dim, cfg.time_dim),
            nn.SiLU(),
            nn.Linear(cfg.time_dim, cfg.time_dim),
        )
        chans = [cfg.base_channels * m for m in cfg.channel_mults]
        self.in_conv = nn.Conv2d(7, chans[0], 3, padding=1)

        self.down_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        prev, res = chans[0], cfg.image_size
        for i, ch in enumerate(chans):
            self.down_stages.append(
                _Stage(prev, ch, cfg.n_res_blocks, res in cfg.attn_resolutions, cfg.time_dim, cfg.dropout)
            )
            prev = ch
            if i < len(chans) - 1:
                self.downsamples.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                res //= 2

        self.mid1 = ResBlock2D(prev, prev, cfg.time_dim, cfg.dropout)
        self.mid_attn = SelfAttention2D(prev)
        self.mid2 = ResBlock2D(prev, prev, cfg.time_dim, cfg.dropout)

        self.up_convs = nn.ModuleList()
        self.up_stages = nn.ModuleList()
        for i in range(len(chans) - 2, -1, -1):
            res *= 2
            self.up_convs.append(nn.Conv2d(prev, chans[i], 3, padding=1))
            self.up_stages.append(
                _Stage(chans[i] * 2, chans[i], cfg.n_res_blocks, res in cfg.attn_resolutions, cfg.time_dim, cfg.dropout)
            )
            prev = chans[i]

        self.out_norm = nn.GroupNorm(8, prev)
        self.out_conv = nn.Conv2d(prev, 3, 3, padding=1)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_cond: torch.Tensor,
        m_cond: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_dim))
        h = self.in_conv(torch.cat([x_t, x_cond, m_cond], dim=1))
        skips = []
        for i, stage in enumerate(self.down_stages):
            h = stage(h, t_emb)
            if i < len(self.downsamples):
                skips.append(h)
                h = self.downsamples[i](h)
        h = self.mid2(self.mid_attn(self.mid1(h, t_emb)), t_emb)
        for up_conv, stage in zip(self.up_convs, self.up_stages):
            h = up_conv(F.interpolate(h, scale_factor=2.0, mode="nearest"))
            h = stage(torch.cat([h, skips.pop()], dim=1), t_emb)
        return self.out_conv(F.silu(self.out_norm(h)))


@dataclass
class TrainedDiffusion2DBundle:
    """Débruiteur 2D entraîné (poids EMA de la meilleure époque sur la validation corrompue)."""

    model: ImageDenoiser2D
    schedule: DiffusionSchedule
    cfg: ImageDiffusionConfig
    best_epoch: int
    best_val_loss: float
    history: Dict[str, List[float]] = field(default_factory=dict)


def _to_model_space(images_u8: torch.Tensor, missing: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, H, W, 3) uint8 + masque manquant (B, H, W) -> x dans [-1, 1] (0 si manquant), obs (B, 1, H, W)."""
    obs = (~missing).float()[:, None]
    x = images_u8.permute(0, 3, 1, 2).float() / 127.5 - 1.0
    return x * obs, obs


def sample_self_supervised_mask(
    obs: torch.Tensor,
    cfg: ImageDiffusionConfig,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Tire un masque caché (bloc carré + pixels isolés) restreint aux pixels observés.

    Imite la loi de corruption du jeu de données (bloc d'environ 32 px placé au hasard et
    pixels aléatoires) avec des tailles variables, pour apprendre l'inpainting des deux types.
    """
    b, _, h, w = obs.shape
    dev = obs.device

    def rand(*shape: int) -> torch.Tensor:
        if generator is None:
            return torch.rand(*shape, device=dev)
        return torch.rand(*shape, generator=generator).to(dev)

    span = cfg.hide_block_side_max - cfg.hide_block_side_min + 1
    side = cfg.hide_block_side_min + torch.floor(rand(b) * span)
    top = torch.floor(rand(b) * (h - side + 1))
    left = torch.floor(rand(b) * (w - side + 1))
    ys = torch.arange(h, device=dev).view(1, h, 1)
    xs = torch.arange(w, device=dev).view(1, 1, w)
    block = (
        (ys >= top.view(b, 1, 1)) & (ys < (top + side).view(b, 1, 1))
        & (xs >= left.view(b, 1, 1)) & (xs < (left + side).view(b, 1, 1))
    )
    block = block & (rand(b) < cfg.hide_block_prob).view(b, 1, 1)
    frac = cfg.hide_pixel_frac_min + (cfg.hide_pixel_frac_max - cfg.hide_pixel_frac_min) * rand(b)
    pixels = rand(b, h, w) < frac.view(b, 1, 1)
    return (block | pixels).float()[:, None] * obs


def _self_impute(
    model: nn.Module,
    x0_obs: torch.Tensor,
    obs: torch.Tensor,
    x_cond: torch.Tensor,
    m_cond: torch.Tensor,
    n_timesteps: int,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Complète les pixels réellement manquants par l'estimation courante du modèle (sans gradient)."""
    with torch.no_grad():
        t_max = torch.full((x0_obs.shape[0],), n_timesteps - 1, device=x0_obs.device, dtype=torch.long)
        x_T = torch.randn_like(x0_obs) if noise is None else noise
        x0_boot = model(x_T, t_max, x_cond, m_cond).clamp(-1.0, 1.0)
    return obs * x0_obs + (1.0 - obs) * x0_boot


def _denoising_loss(
    x0_hat: torch.Tensor,
    x0_obs: torch.Tensor,
    obs: torch.Tensor,
    hidden: torch.Tensor,
    visible_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE restreinte aux pixels observés : pixels cachés (poids 1) + pixels visibles (poids réduit)."""
    sq = ((x0_hat - x0_obs) ** 2).mean(dim=1, keepdim=True)
    visible = obs - hidden
    loss_hidden = (sq * hidden).sum() / hidden.sum().clamp(min=1.0)
    loss_visible = (sq * visible).sum() / visible.sum().clamp(min=1.0)
    return loss_hidden + visible_weight * loss_visible, loss_hidden


def _lr_at_epoch(cfg: ImageDiffusionConfig, epoch: int) -> float:
    """Décroissance cosinus sans état (compatible avec la reprise depuis un checkpoint)."""
    progress = (epoch - 1) / max(cfg.epochs - 1, 1)
    return cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def train_image_diffusion(
    corr_data: Dict[str, np.ndarray],
    cfg: Optional[ImageDiffusionConfig] = None,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[Path] = None,
    resume: bool = False,
    max_train_batches: Optional[int] = None,
    log_every_batches: int = 50,
) -> TrainedDiffusion2DBundle:
    """Entraîne le débruiteur 2D uniquement sur les splits train / val CORROMPUS.

    Le checkpoint (poids, EMA, optimiseur, historique) est écrit à chaque époque si
    `checkpoint_path` est fourni ; `resume=True` reprend à l'époque suivante.
    """
    cfg = cfg or ImageDiffusionConfig()
    set_seed(cfg.seed)
    dev = device or get_device()
    T = cfg.n_timesteps

    tr_images = torch.from_numpy(corr_data["train_images"])
    tr_missing = torch.from_numpy(corr_data["train_mask"])
    n_val = min(cfg.val_subset, len(corr_data["val_images"]))
    x_va, obs_va = _to_model_space(
        torch.from_numpy(corr_data["val_images"][:n_val]), torch.from_numpy(corr_data["val_mask"][:n_val])
    )
    g_val = torch.Generator().manual_seed(cfg.seed + 1)
    hidden_va = sample_self_supervised_mask(obs_va, cfg, generator=g_val)
    noise_va = torch.randn(x_va.shape, generator=g_val)
    boot_noise_va = torch.randn(x_va.shape, generator=g_val)
    t_grid = [T - 1, int(0.6 * T), int(0.3 * T), int(0.05 * T)]

    schedule = DiffusionSchedule(T, device=dev)
    model = ImageDenoiser2D(cfg).to(dev)
    ema = EMA(model, decay=cfg.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history: Dict[str, List[float]] = {"train_loss": [], "train_hidden_mse": [], "val_hidden_mse": []}
    best_val, best_epoch = float("inf"), 0
    best_state = copy.deepcopy(ema.shadow.state_dict())
    start_epoch = 1

    if resume and checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=True)
        model.load_state_dict(ckpt["model"])
        ema.shadow.load_state_dict(ckpt["ema"])
        ema.n_updates = int(ckpt["ema_updates"])
        optimizer.load_state_dict(ckpt["optimizer"])
        best_state = ckpt["best_ema"]
        best_val, best_epoch = float(ckpt["best_val"]), int(ckpt["best_epoch"])
        history = {key: list(v) for key, v in ckpt["history"].items()}
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"[ImageDiffusion] Reprise depuis l'époque {start_epoch - 1} ({Path(checkpoint_path).name})")

    def save_checkpoint(epoch: int) -> None:
        if checkpoint_path is None:
            return
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        tmp_path = Path(str(checkpoint_path) + ".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "ema": ema.shadow.state_dict(),
                "ema_updates": ema.n_updates,
                "optimizer": optimizer.state_dict(),
                "best_ema": best_state,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "history": history,
                "epoch": epoch,
                "cfg": {key: (list(v) if isinstance(v, tuple) else v) for key, v in asdict(cfg).items()},
            },
            tmp_path,
        )
        tmp_path.replace(checkpoint_path)

    @torch.no_grad()
    def validation_loss() -> float:
        net = ema.shadow
        total, count = 0.0, 0.0
        for start in range(0, n_val, 128):
            sl = slice(start, start + 128)
            xv, ov, hv = x_va[sl].to(dev), obs_va[sl].to(dev), hidden_va[sl].to(dev)
            m_cond = ov - hv
            x_cond = xv * m_cond
            x0_full = _self_impute(net, xv, ov, x_cond, m_cond, T, noise=boot_noise_va[sl].to(dev))
            for t_val in t_grid:
                t = torch.full((xv.shape[0],), t_val, device=dev, dtype=torch.long)
                x_t = schedule.q_sample(x0_full, t, noise_va[sl].to(dev))
                sq = ((net(x_t, t, x_cond, m_cond) - xv) ** 2).mean(dim=1, keepdim=True)
                total += float((sq * hv).sum())
                count += float(hv.sum())
        return total / max(count, 1.0)

    n_train = len(tr_images)
    n_batches_epoch = math.ceil(n_train / cfg.batch_size)
    if max_train_batches is not None:
        n_batches_epoch = min(n_batches_epoch, max_train_batches)
    t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        for group in optimizer.param_groups:
            group["lr"] = _lr_at_epoch(cfg, epoch)
        model.train()
        perm = torch.randperm(n_train)
        sum_loss, sum_hidden = 0.0, 0.0
        for b_idx in range(n_batches_epoch):
            idx = perm[b_idx * cfg.batch_size : (b_idx + 1) * cfg.batch_size]
            xb, ob = _to_model_space(tr_images[idx].to(dev), tr_missing[idx].to(dev))
            # Augmentation géométrique appliquée conjointement à l'image et à son masque.
            if torch.rand(()) < 0.5:
                xb, ob = xb.flip(3), ob.flip(3)
            if torch.rand(()) < 0.5:
                xb, ob = xb.flip(2), ob.flip(2)
            bsz = xb.shape[0]

            hidden = sample_self_supervised_mask(ob, cfg)
            m_cond = ob - hidden
            x_cond = xb * m_cond

            x0_full = _self_impute(model, xb, ob, x_cond, m_cond, T)
            t = torch.randint(0, T, (bsz,), device=dev)
            x_t = schedule.q_sample(x0_full, t, torch.randn_like(xb))

            x0_hat = model(x_t, t, x_cond, m_cond)
            loss, loss_hidden = _denoising_loss(x0_hat, xb, ob, hidden, cfg.visible_loss_weight)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            ema.update(model)

            sum_loss += float(loss.item())
            sum_hidden += float(loss_hidden.item())
            if log_every_batches and (b_idx + 1) % log_every_batches == 0:
                print(
                    f"[ImageDiffusion]   epoch {epoch:03d} batch {b_idx + 1:04d}/{n_batches_epoch} | "
                    f"hidden_mse: {sum_hidden / (b_idx + 1):.5f} | {time.time() - t_start:.0f}s",
                    flush=True,
                )

        val = validation_loss()
        history["train_loss"].append(sum_loss / n_batches_epoch)
        history["train_hidden_mse"].append(sum_hidden / n_batches_epoch)
        history["val_hidden_mse"].append(val)
        if val < best_val:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(ema.shadow.state_dict())
        print(
            f"[ImageDiffusion] Epoch {epoch:03d}/{cfg.epochs} | loss: {history['train_loss'][-1]:.5f} | "
            f"hidden_mse: {history['train_hidden_mse'][-1]:.5f} | val_hidden_mse: {val:.5f} | "
            f"best: {best_val:.5f} (ep {best_epoch}) | {time.time() - t_start:.0f}s",
            flush=True,
        )
        save_checkpoint(epoch)

    best_model = ImageDenoiser2D(cfg).to(dev)
    best_model.load_state_dict(best_state)
    best_model.eval()
    return TrainedDiffusion2DBundle(
        model=best_model, schedule=schedule, cfg=cfg,
        best_epoch=best_epoch, best_val_loss=best_val, history=history,
    )


def load_image_diffusion_bundle(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> TrainedDiffusion2DBundle:
    """Recharge le débruiteur 2D (meilleure époque EMA) depuis un checkpoint, sans ré-entraînement."""
    dev = device or get_device()
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=True)
    cfg_dict = dict(ckpt["cfg"])
    for key in ("channel_mults", "attn_resolutions"):
        cfg_dict[key] = tuple(cfg_dict[key])
    cfg = ImageDiffusionConfig(**cfg_dict)
    model = ImageDenoiser2D(cfg).to(dev)
    model.load_state_dict(ckpt["best_ema"])
    model.eval()
    return TrainedDiffusion2DBundle(
        model=model,
        schedule=DiffusionSchedule(cfg.n_timesteps, device=dev),
        cfg=cfg,
        best_epoch=int(ckpt["best_epoch"]),
        best_val_loss=float(ckpt["best_val"]),
        history={key: list(v) for key, v in ckpt["history"].items()},
    )


@torch.no_grad()
def reconstruct_bloodmnist_split(
    bundle: TrainedDiffusion2DBundle,
    images_obs: np.ndarray,
    missing_mask: np.ndarray,
    ddim_steps: int = 50,
    eta: float = 0.0,
    batch_size: int = 256,
    seed: int = SEED,
    device: Optional[torch.device] = None,
    desc: str = "",
) -> np.ndarray:
    """Inpainting DDIM + RePaint d'un split ; retourne (N, 64, 64, 3) uint8, pixels observés intacts."""
    dev = device or get_device()
    model = bundle.model.to(dev).eval()
    schedule = bundle.schedule.to(dev)
    gen = torch.Generator().manual_seed(seed)
    n = len(images_obs)
    pred = np.zeros(images_obs.shape, dtype=np.float32)
    t_start = time.time()
    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        x_known, known = _to_model_space(
            torch.from_numpy(images_obs[sl]).to(dev), torch.from_numpy(missing_mask[sl]).to(dev)
        )
        x_hat = ddim_repaint_sample(
            lambda x_t, t: model(x_t, t, x_known, known),
            x_known=x_known,
            known_mask=known,
            schedule=schedule,
            n_steps=ddim_steps,
            eta=eta,
            x0_clip=1.0,
            generator=gen,
        )
        pred[sl] = ((x_hat.clamp(-1.0, 1.0) + 1.0) / 2.0).permute(0, 2, 3, 1).cpu().numpy()
        if desc:
            done = min(start + batch_size, n)
            print(f"[ImageDiffusion]   {desc}: {done}/{n} images | {time.time() - t_start:.0f}s", flush=True)
    return enforce_observed_images(images_obs, missing_mask, pred)


def reconstruct_bloodmnist_with_diffusion(
    bundle: TrainedDiffusion2DBundle,
    corr_data: Dict[str, np.ndarray],
    ddim_steps: int = 50,
    batch_size: int = 256,
    seed: int = SEED,
    device: Optional[torch.device] = None,
    cache_dir: Optional[Path] = None,
    cache_prefix: str = "diffusion_bloodmnist_64",
    max_images_per_split: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Reconstruit les 3 splits (train, val, test) pour les configurations D et E.

    Si `cache_dir` est fourni, chaque split terminé est sauvegardé en .npz (non versionné) et
    rechargé lors d'une relance : une reconstruction interrompue reprend au split suivant.
    """
    rec: Dict[str, np.ndarray] = {}
    for i, split in enumerate(("train", "val", "test")):
        images = corr_data[f"{split}_images"]
        mask = corr_data[f"{split}_mask"]
        if max_images_per_split is not None:
            images, mask = images[:max_images_per_split], mask[:max_images_per_split]
        cache_path = None if cache_dir is None else Path(cache_dir) / f"{cache_prefix}_{split}_ddim{ddim_steps}.npz"
        if cache_path is not None and cache_path.exists():
            cached = np.load(cache_path)["images"]
            if len(cached) == len(images):
                rec[f"{split}_images"] = cached
                print(f"[ImageDiffusion] Split {split} rechargé depuis {cache_path.name}")
                continue
        rec[f"{split}_images"] = reconstruct_bloodmnist_split(
            bundle, images, mask, ddim_steps=ddim_steps, batch_size=batch_size,
            seed=seed + i, device=device, desc=split,
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, images=rec[f"{split}_images"])
    return rec


def benchmark_image_diffusion(
    cfg: Optional[ImageDiffusionConfig] = None,
    device: Optional[torch.device] = None,
    n_train_images: int = 11959,
    n_total_images: int = 17092,
    ddim_steps: int = 50,
    rec_batch_size: int = 256,
    n_iters: int = 5,
) -> Dict[str, float]:
    """Mesure le temps d'un pas d'entraînement et d'un pas de débruitage, puis extrapole."""
    cfg = cfg or ImageDiffusionConfig()
    dev = device or get_device()
    model = ImageDenoiser2D(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    n_params = sum(p.numel() for p in model.parameters())

    def sync() -> None:
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    b = cfg.batch_size
    x = torch.randn(b, 3, 64, 64, device=dev)
    m = (torch.rand(b, 1, 64, 64, device=dev) > 0.5).float()
    t = torch.randint(0, cfg.n_timesteps, (b,), device=dev)

    def train_step() -> None:
        with torch.no_grad():
            model(x, t, x * m, m)
        loss = ((model(x, t, x * m, m) - x) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        float(loss.item())

    train_step()
    sync()
    t0 = time.time()
    for _ in range(n_iters):
        train_step()
    sync()
    step_s = (time.time() - t0) / n_iters

    model.eval()
    xr = torch.randn(rec_batch_size, 3, 64, 64, device=dev)
    mr = (torch.rand(rec_batch_size, 1, 64, 64, device=dev) > 0.5).float()
    tr = torch.randint(0, cfg.n_timesteps, (rec_batch_size,), device=dev)
    with torch.no_grad():
        float(model(xr, tr, xr * mr, mr).mean().item())
        sync()
        t0 = time.time()
        for _ in range(n_iters):
            float(model(xr, tr, xr * mr, mr).mean().item())
        sync()
    fwd_s = (time.time() - t0) / n_iters

    epoch_min = step_s * math.ceil(n_train_images / b) / 60.0
    rec_min = fwd_s * math.ceil(n_total_images / rec_batch_size) * ddim_steps / 60.0
    return {
        "n_params_millions": n_params / 1e6,
        "train_step_s": step_s,
        "epoch_minutes": epoch_min,
        "training_minutes": epoch_min * cfg.epochs,
        "denoise_batch_s": fwd_s,
        "reconstruction_minutes": rec_min,
    }
