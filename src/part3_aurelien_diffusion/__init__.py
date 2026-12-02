"""Partie 3 (Aurélien) : diffusion masquée sur données corrompues (1D P(k) et 2D BloodMNIST)."""

from .diffusion_core import DiffusionSchedule, EMA, ddim_repaint_sample, sinusoidal_embedding
from .diffusion_images import (
    ImageDenoiser2D,
    ImageDiffusionConfig,
    TrainedDiffusion2DBundle,
    benchmark_image_diffusion,
    load_image_diffusion_bundle,
    reconstruct_bloodmnist_split,
    reconstruct_bloodmnist_with_diffusion,
    sample_self_supervised_mask,
    train_image_diffusion,
)
from .diffusion_tabular import (
    TabularDenoiser1D,
    TabularDiffusionConfig,
    TrainedDiffusion1DBundle,
    holdout_error_on_observed,
    load_tabular_diffusion_bundle,
    reconstruct_pk_with_diffusion,
    train_tabular_diffusion,
)

__all__ = [
    "DiffusionSchedule",
    "EMA",
    "ddim_repaint_sample",
    "sinusoidal_embedding",
    "TabularDiffusionConfig",
    "TabularDenoiser1D",
    "TrainedDiffusion1DBundle",
    "train_tabular_diffusion",
    "load_tabular_diffusion_bundle",
    "reconstruct_pk_with_diffusion",
    "holdout_error_on_observed",
    "ImageDiffusionConfig",
    "ImageDenoiser2D",
    "TrainedDiffusion2DBundle",
    "sample_self_supervised_mask",
    "train_image_diffusion",
    "load_image_diffusion_bundle",
    "reconstruct_bloodmnist_split",
    "reconstruct_bloodmnist_with_diffusion",
    "benchmark_image_diffusion",
]
