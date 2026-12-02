"""Diffusion masquée 1D (DDPM / DDIM) pour la reconstruction des spectres Quijote P(k).

Entraînement SANS données propres :
- Les spectres sont traités en log10 P(k) standardisé par bin, avec des statistiques
  calculées uniquement sur les bins observés du split train corrompu.
- Le débruiteur x0_theta(x_t, t, x_cond, m_cond) est un U-Net 1D le long de k, avec
  embedding sinusoïdal du temps de diffusion t et du nombre d'onde k.
- Masquage auto-supervisé : à chaque batch, une fraction aléatoire des bins observés est
  retirée du conditionnement. Le réseau doit donc les prédire à partir des autres bins,
  ce qui lui apprend à interpoler entre échelles.
- La loss de débruitage est calculée EXCLUSIVEMENT sur les bins réellement observés
  (bins cachés du conditionnement + bins visibles, ces derniers avec un poids plus faible).
- Les bins réellement manquants n'ont pas de cible. Pour que le réseau voie, comme à
  l'échantillonnage, un vecteur bruité complet, on y bruite l'estimation courante du
  modèle lui-même (auto-imputation sans gradient). Aucune loss n'y est calculée.

Reconstruction : DDIM avec remplacement RePaint des bins connus à chaque pas, puis
x_rec = (1 - M) * x_obs + M * x_hat via `enforce_observed_pk`.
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
from src.common.datasets import (
    compute_log_pk_stats,
    enforce_observed_pk,
    standardize_log_pk,
)

from .diffusion_core import DiffusionSchedule, EMA, ddim_repaint_sample, sinusoidal_embedding


@dataclass
class TabularDiffusionConfig:
    """Hyperparamètres de la diffusion 1D (aucun n'est réglé à l'aide de données propres)."""

    n_bins: int = 500
    base_channels: int = 32
    channel_mults: tuple[int, ...] = (1, 2, 4, 8)
    time_dim: int = 256
    k_emb_freqs: int = 8
    n_timesteps: int = 1000
    epochs: int = 300
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    hide_frac_min: float = 0.05
    hide_frac_max: float = 0.60
    visible_loss_weight: float = 0.1
    val_hide_frac: float = 0.30
    seed: int = SEED


class ResBlock1D(nn.Module):
    """Bloc résiduel 1D modulé par l'embedding de temps."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, kernel_size: int = 5) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention1D(nn.Module):
    """Auto-attention globale le long de k (appliquée à la résolution la plus basse)."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h, _ = self.attn(h, h, h, need_weights=False)
        return x + h.transpose(1, 2)


class TabularDenoiser1D(nn.Module):
    """U-Net 1D prédisant x_0 à partir de (x_t, t, x_cond, m_cond) et de la position en k.

    Entrées par bin : x_t, x_cond (0 hors conditionnement), m_cond (1 = bin visible),
    et un embedding sinusoïdal fixe de log k (plus l'indice linéaire normalisé).
    """

    def __init__(self, k: np.ndarray, cfg: TabularDiffusionConfig) -> None:
        super().__init__()
        self.n_bins = cfg.n_bins
        n_down = len(cfg.channel_mults) - 1
        factor = 2**n_down
        self.padded_len = int(math.ceil(cfg.n_bins / factor) * factor)
        self.time_dim = cfg.time_dim

        self.register_buffer("k_emb", self._build_k_embedding(k, cfg.k_emb_freqs, self.padded_len))
        k_ch = self.k_emb.shape[1]

        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_dim, cfg.time_dim),
            nn.SiLU(),
            nn.Linear(cfg.time_dim, cfg.time_dim),
        )

        chans = [cfg.base_channels * m for m in cfg.channel_mults]
        self.in_conv = nn.Conv1d(3 + k_ch, chans[0], 5, padding=2)

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        prev = chans[0]
        for i, ch in enumerate(chans):
            self.down_blocks.append(
                nn.ModuleList(
                    [ResBlock1D(prev, ch, cfg.time_dim), ResBlock1D(ch, ch, cfg.time_dim)]
                )
            )
            prev = ch
            if i < len(chans) - 1:
                self.downsamples.append(nn.Conv1d(ch, ch, 4, stride=2, padding=1))

        self.mid1 = ResBlock1D(prev, prev, cfg.time_dim)
        self.mid_attn = SelfAttention1D(prev)
        self.mid2 = ResBlock1D(prev, prev, cfg.time_dim)

        self.up_convs = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for i in range(len(chans) - 2, -1, -1):
            self.up_convs.append(nn.Conv1d(prev, chans[i], 3, padding=1))
            self.up_blocks.append(ResBlock1D(chans[i] * 2, chans[i], cfg.time_dim))
            prev = chans[i]

        self.out_norm = nn.GroupNorm(8, prev)
        self.out_conv = nn.Conv1d(prev, 1, 5, padding=2)

    @staticmethod
    def _build_k_embedding(k: np.ndarray, n_freqs: int, padded_len: int) -> torch.Tensor:
        """Embedding sinusoïdal de log k (fréquences dyadiques) + indice linéaire normalisé."""
        k = np.asarray(k, dtype=np.float64)
        n = len(k)
        if padded_len > n:
            step = k[-1] - k[-2]
            k = np.concatenate([k, k[-1] + step * np.arange(1, padded_len - n + 1)])
        log_k = np.log(k)
        u = (log_k - log_k[0]) / (log_k[n - 1] - log_k[0])
        feats = [np.linspace(0.0, 1.0, padded_len) * 2.0 - 1.0]
        for i in range(n_freqs):
            feats.append(np.sin((2.0**i) * math.pi * u))
            feats.append(np.cos((2.0**i) * math.pi * u))
        return torch.from_numpy(np.stack(feats, axis=0)[None].astype(np.float32))

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_cond: torch.Tensor,
        m_cond: torch.Tensor,
    ) -> torch.Tensor:
        b = x_t.shape[0]
        pad = self.padded_len - self.n_bins
        h = torch.stack([x_t, x_cond, m_cond], dim=1)
        if pad > 0:
            h = F.pad(h, (0, pad))
        h = torch.cat([h, self.k_emb.expand(b, -1, -1)], dim=1)

        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_dim))

        h = self.in_conv(h)
        skips = []
        for i, blocks in enumerate(self.down_blocks):
            for blk in blocks:
                h = blk(h, t_emb)
            if i < len(self.downsamples):
                skips.append(h)
                h = self.downsamples[i](h)

        h = self.mid2(self.mid_attn(self.mid1(h, t_emb)), t_emb)

        for up_conv, up_blk in zip(self.up_convs, self.up_blocks):
            h = up_conv(F.interpolate(h, scale_factor=2.0, mode="nearest"))
            h = up_blk(torch.cat([h, skips.pop()], dim=1), t_emb)

        out = self.out_conv(F.silu(self.out_norm(h)))[:, 0, :]
        return out[:, : self.n_bins]


@dataclass
class TrainedDiffusion1DBundle:
    """Débruiteur 1D entraîné (poids EMA de la meilleure époque) et statistiques du train corrompu."""

    model: TabularDenoiser1D
    schedule: DiffusionSchedule
    cfg: TabularDiffusionConfig
    x_mean: np.ndarray
    x_std: np.ndarray
    best_epoch: int
    best_val_loss: float
    history: Dict[str, List[float]] = field(default_factory=dict)


def _lr_at_epoch(cfg: TabularDiffusionConfig, epoch: int) -> float:
    """Décroissance cosinus sans état (permet la reprise depuis un checkpoint)."""
    progress = (epoch - 1) / max(cfg.epochs - 1, 1)
    return cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def _self_impute(
    model: nn.Module,
    x0_obs: torch.Tensor,
    obs: torch.Tensor,
    x_cond: torch.Tensor,
    m_cond: torch.Tensor,
    n_timesteps: int,
) -> torch.Tensor:
    """Complète les bins réellement manquants par l'estimation courante du modèle (sans gradient).

    L'estimation est obtenue en un pas depuis du bruit pur (t = T-1), donc à partir du seul
    conditionnement visible. Elle sert uniquement d'ENTRÉE bruitée ; aucune loss n'y est calculée.
    """
    with torch.no_grad():
        t_max = torch.full((x0_obs.shape[0],), n_timesteps - 1, device=x0_obs.device, dtype=torch.long)
        x0_boot = model(torch.randn_like(x0_obs), t_max, x_cond, m_cond)
    return obs * x0_obs + (1.0 - obs) * x0_boot


def _denoising_loss(
    x0_hat: torch.Tensor,
    x0_obs: torch.Tensor,
    obs: torch.Tensor,
    hidden: torch.Tensor,
    visible_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE restreinte aux bins observés : bins cachés (poids 1) + bins visibles (poids réduit)."""
    sq = (x0_hat - x0_obs) ** 2
    visible = obs * (1.0 - hidden)
    loss_hidden = (sq * hidden).sum() / hidden.sum().clamp(min=1.0)
    loss_visible = (sq * visible).sum() / visible.sum().clamp(min=1.0)
    return loss_hidden + visible_weight * loss_visible, loss_hidden


@torch.no_grad()
def _validation_loss(
    model: nn.Module,
    schedule: DiffusionSchedule,
    x_val: torch.Tensor,
    obs_val: torch.Tensor,
    hidden_val: torch.Tensor,
    noise_val: torch.Tensor,
    boot_noise_val: torch.Tensor,
    t_grid: List[int],
) -> float:
    """Erreur de débruitage sur des bins OBSERVÉS du split val corrompu, cachés du conditionnement.

    Masque, bruits et instants sont figés : la métrique est comparable d'une époque à l'autre.
    Elle n'utilise aucune donnée propre et sert à retenir la meilleure époque.
    """
    m_cond = obs_val * (1.0 - hidden_val)
    x_cond = x_val * m_cond
    n = x_val.shape[0]
    t_max = torch.full((n,), schedule.n_timesteps - 1, device=x_val.device, dtype=torch.long)
    x0_boot = model(boot_noise_val, t_max, x_cond, m_cond)
    x0_full = obs_val * x_val + (1.0 - obs_val) * x0_boot
    total = 0.0
    for t_val in t_grid:
        t = torch.full((n,), t_val, device=x_val.device, dtype=torch.long)
        x_t = schedule.q_sample(x0_full, t, noise_val)
        x0_hat = model(x_t, t, x_cond, m_cond)
        total += float((((x0_hat - x_val) ** 2) * hidden_val).sum() / hidden_val.sum().clamp(min=1.0))
    return total / len(t_grid)


def train_tabular_diffusion(
    pk_corrupted: np.ndarray,
    k: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    cfg: Optional[TabularDiffusionConfig] = None,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[Path] = None,
    resume: bool = False,
    save_every: int = 25,
    log_every: int = 25,
) -> TrainedDiffusion1DBundle:
    """Entraîne le débruiteur 1D uniquement sur pk_corrupted (splits train / val corrompus).

    Si `checkpoint_path` est fourni, l'état complet (poids, EMA, optimiseur, historique) y est
    sauvegardé périodiquement ; `resume=True` reprend l'entraînement à l'époque suivante.
    """
    cfg = cfg or TabularDiffusionConfig(n_bins=pk_corrupted.shape[1])
    set_seed(cfg.seed)
    dev = device or get_device()

    x_mean, x_std = compute_log_pk_stats(pk_corrupted[train_indices])
    x_all = standardize_log_pk(pk_corrupted, x_mean, x_std, fill_missing_with_zero=True)
    obs_all = (~np.isnan(pk_corrupted)).astype(np.float32)

    x_tr = torch.from_numpy(x_all[train_indices]).to(dev)
    obs_tr = torch.from_numpy(obs_all[train_indices]).to(dev)
    x_va = torch.from_numpy(x_all[val_indices]).to(dev)
    obs_va = torch.from_numpy(obs_all[val_indices]).to(dev)

    # Éléments figés de la validation auto-supervisée (générateur CPU dédié, indépendant du device).
    g_val = torch.Generator().manual_seed(cfg.seed + 1)
    hidden_va = ((torch.rand(x_va.shape, generator=g_val) < cfg.val_hide_frac).float().to(dev)) * obs_va
    noise_va = torch.randn(x_va.shape, generator=g_val).to(dev)
    boot_noise_va = torch.randn(x_va.shape, generator=g_val).to(dev)
    T = cfg.n_timesteps
    t_grid = [T - 1, int(0.75 * T), int(0.5 * T), int(0.25 * T), int(0.1 * T), int(0.02 * T)]

    schedule = DiffusionSchedule(T, device=dev)
    model = TabularDenoiser1D(k, cfg).to(dev)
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
        print(f"[TabularDiffusion] Reprise depuis l'époque {start_epoch - 1} ({checkpoint_path.name})")

    def save_checkpoint(epoch: int) -> None:
        if checkpoint_path is None:
            return
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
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
                "x_mean": torch.from_numpy(x_mean),
                "x_std": torch.from_numpy(x_std),
                "k": torch.from_numpy(np.asarray(k, dtype=np.float32)),
            },
            checkpoint_path,
        )

    n_train = x_tr.shape[0]
    t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        for group in optimizer.param_groups:
            group["lr"] = _lr_at_epoch(cfg, epoch)
        model.train()
        perm = torch.randperm(n_train, device=dev)
        sum_loss, sum_hidden, n_batches = 0.0, 0.0, 0
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            xb, ob = x_tr[idx], obs_tr[idx]
            bsz = xb.shape[0]

            # Masquage auto-supervisé d'une fraction aléatoire des bins observés.
            frac = cfg.hide_frac_min + (cfg.hide_frac_max - cfg.hide_frac_min) * torch.rand(bsz, 1, device=dev)
            hidden = (torch.rand_like(xb) < frac).float() * ob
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
            n_batches += 1

        val = _validation_loss(
            ema.shadow, schedule, x_va, obs_va, hidden_va, noise_va, boot_noise_va, t_grid
        )
        history["train_loss"].append(sum_loss / n_batches)
        history["train_hidden_mse"].append(sum_hidden / n_batches)
        history["val_hidden_mse"].append(val)
        if val < best_val:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(ema.shadow.state_dict())

        if epoch == 1 or epoch % log_every == 0 or epoch == cfg.epochs:
            print(
                f"[TabularDiffusion] Epoch {epoch:03d}/{cfg.epochs} | loss: {history['train_loss'][-1]:.5f} | "
                f"hidden_mse: {history['train_hidden_mse'][-1]:.5f} | val_hidden_mse: {val:.5f} | "
                f"best: {best_val:.5f} (ep {best_epoch}) | {time.time() - t_start:.0f}s"
            )
        if epoch % save_every == 0 or epoch == cfg.epochs:
            save_checkpoint(epoch)

    best_model = TabularDenoiser1D(k, cfg).to(dev)
    best_model.load_state_dict(best_state)
    best_model.eval()
    return TrainedDiffusion1DBundle(
        model=best_model,
        schedule=schedule,
        cfg=cfg,
        x_mean=x_mean,
        x_std=x_std,
        best_epoch=best_epoch,
        best_val_loss=best_val,
        history=history,
    )


def load_tabular_diffusion_bundle(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> TrainedDiffusion1DBundle:
    """Recharge le débruiteur (meilleure époque EMA) depuis un checkpoint, sans ré-entraînement."""
    dev = device or get_device()
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=True)
    cfg_dict = dict(ckpt["cfg"])
    cfg_dict["channel_mults"] = tuple(cfg_dict["channel_mults"])
    cfg = TabularDiffusionConfig(**cfg_dict)
    model = TabularDenoiser1D(ckpt["k"].cpu().numpy(), cfg).to(dev)
    model.load_state_dict(ckpt["best_ema"])
    model.eval()
    return TrainedDiffusion1DBundle(
        model=model,
        schedule=DiffusionSchedule(cfg.n_timesteps, device=dev),
        cfg=cfg,
        x_mean=ckpt["x_mean"].cpu().numpy(),
        x_std=ckpt["x_std"].cpu().numpy(),
        best_epoch=int(ckpt["best_epoch"]),
        best_val_loss=float(ckpt["best_val"]),
        history={key: list(v) for key, v in ckpt["history"].items()},
    )


@torch.no_grad()
def sample_standardized_pk(
    bundle: TrainedDiffusion1DBundle,
    x_obs_norm: np.ndarray,
    known: np.ndarray,
    ddim_steps: int = 50,
    n_samples: int = 1,
    eta: float = 0.0,
    batch_size: int = 500,
    seed: int = SEED,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Inpainting DDIM + RePaint en espace standardisé ; moyenne de n_samples tirages si > 1."""
    dev = device or get_device()
    model = bundle.model.to(dev).eval()
    schedule = bundle.schedule.to(dev)
    gen = torch.Generator().manual_seed(seed)
    out = np.zeros_like(x_obs_norm, dtype=np.float32)
    for start in range(0, len(x_obs_norm), batch_size):
        xk = torch.from_numpy(x_obs_norm[start : start + batch_size]).to(dev)
        mk = torch.from_numpy(known[start : start + batch_size].astype(np.float32)).to(dev)
        x_cond = xk * mk
        acc = torch.zeros_like(xk)
        for _ in range(n_samples):
            acc += ddim_repaint_sample(
                lambda x_t, t: model(x_t, t, x_cond, mk),
                x_known=x_cond,
                known_mask=mk,
                schedule=schedule,
                n_steps=ddim_steps,
                eta=eta,
                x0_clip=8.0,
                generator=gen,
            )
        out[start : start + batch_size] = (acc / n_samples).cpu().numpy()
    return out


def reconstruct_pk_with_diffusion(
    bundle: TrainedDiffusion1DBundle,
    pk_corrupted: np.ndarray,
    ddim_steps: int = 50,
    n_samples: int = 1,
    eta: float = 0.0,
    batch_size: int = 500,
    seed: int = SEED,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Reconstruit les bins manquants de pk_corrupted par inpainting DDIM + RePaint.

    Retourne un tableau float32 (N, 500) en P(k) linéaire, strictement positif, sans NaN,
    dont les bins observés sont strictement identiques à ceux de pk_corrupted.
    """
    x_norm = standardize_log_pk(pk_corrupted, bundle.x_mean, bundle.x_std, fill_missing_with_zero=True)
    known = ~np.isnan(pk_corrupted)
    x_hat = sample_standardized_pk(
        bundle, x_norm, known, ddim_steps=ddim_steps, n_samples=n_samples, eta=eta,
        batch_size=batch_size, seed=seed, device=device,
    )
    log_pred = np.clip(x_hat * bundle.x_std[None, :] + bundle.x_mean[None, :], -10.0, 10.0)
    pk_pred = (10.0**log_pred).astype(np.float32)
    return enforce_observed_pk(pk_corrupted, pk_pred)


def holdout_error_on_observed(
    bundle: TrainedDiffusion1DBundle,
    pk_corrupted: np.ndarray,
    hide_frac: float = 0.30,
    ddim_steps: int = 50,
    n_samples: int = 1,
    seed: int = SEED,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Diagnostic SANS données propres : cache une partie des bins observés, les reconstruit
    par l'échantillonneur complet, et mesure l'erreur en log10 P(k) sur ces bins cachés.
    """
    rng = np.random.default_rng(seed)
    observed = ~np.isnan(pk_corrupted)
    hidden = observed & (rng.random(pk_corrupted.shape) < hide_frac)
    x_norm = standardize_log_pk(pk_corrupted, bundle.x_mean, bundle.x_std, fill_missing_with_zero=True)
    x_hat = sample_standardized_pk(
        bundle, x_norm, observed & ~hidden, ddim_steps=ddim_steps, n_samples=n_samples,
        seed=seed, device=device,
    )
    err_log10 = ((x_hat - x_norm) * bundle.x_std[None, :])[hidden]
    return {
        "mae_log10_heldout": float(np.mean(np.abs(err_log10))),
        "rmse_log10_heldout": float(np.sqrt(np.mean(err_log10**2))),
        "n_heldout": int(hidden.sum()),
    }
