#!/usr/bin/env python3
"""
TailDiff guided DDPM sampler.

Implements test-time gradient guidance for a pretrained DDPM model by steering
sample trajectories toward a real reference dataset in differentiable PnL space.

Guidance uses the 55 differentiable Stk + Trans projections from
``StkPortProjection`` by default. Differentiable mean-reversion and
trend-following projections can be enabled through CLI options.

Key features:
- checkpoint path is a CLI input (--checkpoint-path)
- warm-start guidance by percentage of timeline (--guidance-start-pct)
- selectable in-sample or out-of-sample reference data (in-sample by default)
- MR/TF thresholds are calibrated on the first 100 in-sample paths
"""

import os
import sys
import time
import json
import random
import argparse
import math
from os.path import join

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataset import Dataset_IS, Dataset_OOS
from losses.pnl_projection import SoftMRTFProjection, StkPortProjection
from losses.tail_crps import tail_crps_loss_left
from utils.config import load_config


TAIL_PROBABILITY = 0.05
TAU_Q_TILDE = 20.0
TAU_T_TILDE = 20.0
MIN_TAIL_EFFECTIVE_COUNT = 8.0
STRATEGY_THRESHOLD_REFERENCE_SIZE = 100


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        device = timesteps.device
        half_dim = self.dim // 2
        emb_factor = np.log(10000.0) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb_factor)
        emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, kernel_size=3, padding=1):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.act = nn.SiLU()
        self.shortcut = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = self.norm1(h)
        h = h + self.time_mlp(t_emb).unsqueeze(-1)
        h = self.act(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = self.act(h)
        return h + self.shortcut(x)


class Downsample1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class DiffusionUNet(nn.Module):
    def __init__(self, in_channels: int, base_channels: int, time_dim: int) -> None:
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.inc = nn.Conv1d(in_channels, base_channels, 3, padding=1)
        self.down1 = Downsample1D(base_channels, base_channels * 2)
        self.block1 = ResidualBlock1D(base_channels * 2, base_channels * 2, time_dim)
        self.down2 = Downsample1D(base_channels * 2, base_channels * 4)
        self.block2 = ResidualBlock1D(base_channels * 4, base_channels * 4, time_dim)
        self.bot1 = ResidualBlock1D(base_channels * 4, base_channels * 4, time_dim)
        self.up1 = Upsample1D(base_channels * 4, base_channels * 2)
        self.block3 = ResidualBlock1D(base_channels * 4, base_channels * 2, time_dim)
        self.up2 = Upsample1D(base_channels * 2, base_channels)
        self.block4 = ResidualBlock1D(base_channels * 2, base_channels, time_dim)
        self.outc = nn.Conv1d(base_channels, in_channels, 1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(self.time_embed(timesteps))
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x2 = self.block1(x2, t_emb)
        x3 = self.down2(x2)
        x3 = self.block2(x3, t_emb)
        x3 = self.bot1(x3, t_emb)
        x = self.up1(x3)
        if x.shape[-1] != x2.shape[-1]:
            x = F.interpolate(x, size=x2.shape[-1], mode="linear", align_corners=False)
        x = torch.cat([x, x2], dim=1)
        x = self.block3(x, t_emb)
        x = self.up2(x)
        if x.shape[-1] != x1.shape[-1]:
            x = F.interpolate(x, size=x1.shape[-1], mode="linear", align_corners=False)
        x = torch.cat([x, x1], dim=1)
        x = self.block4(x, t_emb)
        return self.outc(x)


def make_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


class StandardNormalizer:
    def __init__(self, mean, std, device: torch.device):
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=device)
        self.std = torch.where(self.std <= 1e-6, torch.full_like(self.std, 1e-6), self.std)

    def _reshape(self, s, x):
        shape = [1] * x.ndim
        shape[1 if x.ndim >= 3 else 0] = -1
        return s.view(*shape)

    def normalize(self, x):
        return (x - self._reshape(self.mean.to(x.device), x)) / self._reshape(self.std.to(x.device), x)

    def denormalize(self, x):
        return x * self._reshape(self.std.to(x.device), x) + self._reshape(self.mean.to(x.device), x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def guidance_batch_plan(
    n_samples: int,
    batch_size: int,
) -> list[tuple[int, int]]:
    """Return ``(generated, reported)`` sizes using a short final batch."""
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    generated = min(n_samples, batch_size)
    remaining = n_samples
    plan = []
    while remaining > 0:
        reported = min(generated, remaining)
        plan.append((reported, reported))
        remaining -= reported
    return plan


def should_apply_guidance(
    step: int,
    timesteps: int,
    guidance_scale: float,
    guidance_start_pct: float,
    guidance_every: int = 1,
) -> bool:
    """Apply guidance on the selected stride and low-noise window, including t=0."""
    start_window_active = (
        step / float(max(timesteps - 1, 1)) <= float(guidance_start_pct)
    )
    return (
        guidance_scale > 0
        and step % guidance_every == 0
        and start_window_active
    )


def load_real_reference_dataset(opt, device: torch.device) -> torch.Tensor:
    data_path = join(opt.data_root, "gan_data", opt.data_name)
    dataset_class = Dataset_IS if opt.real_batch_split == "is" else Dataset_OOS
    dataset = dataset_class(opt.tickers, data_path, opt.len)

    arr = np.array([d.detach().numpy() for d in dataset.samples])
    if arr.shape[0] == 0:
        raise ValueError("Real reference dataset is empty.")

    return torch.tensor(arr, dtype=torch.float32, device=device)



def precompute_real_reference(
    x0_real_raw: torch.Tensor,
    projector: StkPortProjection,
    mrtf_projector: SoftMRTFProjection = None,
    tail_prob: float = TAIL_PROBABILITY,
    only_stk: bool = False,
    only_trans: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        pnl_real = projector(x0_real_raw)
        n_assets = x0_real_raw.shape[1]
        if only_stk:
            pnl_real = pnl_real[:, :n_assets]
        elif only_trans:
            pnl_real = pnl_real[:, n_assets:]
        if mrtf_projector is not None:
            pnl_real = torch.cat(
                [pnl_real, mrtf_projector(x0_real_raw)], dim=1
            )
        tail_thresholds = torch.quantile(
            pnl_real, tail_prob, dim=0
        ).detach()
    return pnl_real.detach(), tail_thresholds


def compute_tailcrps_guidance_loss(
    x0_pred_raw: torch.Tensor,
    projector: StkPortProjection,
    pnl_real_ref: torch.Tensor,
    mrtf_projector: SoftMRTFProjection = None,
    tail_prob: float = TAIL_PROBABILITY,
    only_stk: bool = False,
    only_trans: bool = False,
    grad_checkpoint: bool = False,
):
    pnl_pred = projector(x0_pred_raw)
    n_assets = x0_pred_raw.shape[1]
    if only_stk:
        pnl_pred = pnl_pred[:, :n_assets]
    elif only_trans:
        pnl_pred = pnl_pred[:, n_assets:]
    if mrtf_projector is not None:
        pnl_pred = torch.cat(
            [pnl_pred, mrtf_projector(x0_pred_raw)], dim=1
        )

    # The loss expects [J, B] / [J, R]; local tensors are [B, J] / [R, J].
    loss, diag = tail_crps_loss_left(
        z=pnl_pred.transpose(0, 1),
        y=pnl_real_ref.transpose(0, 1),
        alpha=tail_prob,
        tau_q_tilde=TAU_Q_TILDE,
        tau_t_tilde=TAU_T_TILDE,
        min_tail_eff=MIN_TAIL_EFFECTIVE_COUNT,
        grad_checkpoint=grad_checkpoint,
    )
    return loss, diag


def compute_guidance_update(
    grad: torch.Tensor,
    guidance_scale: float,
    posterior_variance: torch.Tensor,
    unguided_drift: torch.Tensor = None,
):
    """Return the unpreconditioned guidance mean shift and diagnostics."""
    if not isinstance(grad, torch.Tensor) or grad.ndim < 2 or grad.shape[0] == 0:
        raise ValueError("grad must be a non-empty batched floating-point tensor")
    if not grad.is_floating_point():
        raise ValueError("grad must use a floating-point dtype")
    if not math.isfinite(float(guidance_scale)) or guidance_scale < 0:
        raise ValueError("guidance_scale must be finite and non-negative")
    if not torch.isfinite(grad).all():
        raise ValueError("grad must contain only finite values")

    # Diagnostics avoid ``x.square().mean()`` because it can overflow even when
    # ``x`` is finite. Max-abs scaling keeps RMS calculations bounded.
    def _stable_row_stats(values: torch.Tensor):
        if not values.is_floating_point():
            raise ValueError("unguided_drift must use a floating-point dtype")
        flat = values.reshape(values.shape[0], -1)
        work_dtype = (
            torch.float32
            if values.dtype in (torch.float16, torch.bfloat16)
            else values.dtype
        )
        work = flat.to(work_dtype)
        max_abs = work.abs().amax(dim=1)
        safe_max = torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))
        scaled = work / safe_max.unsqueeze(-1)
        scaled_norm = torch.linalg.vector_norm(scaled, ord=2, dim=1)
        scaled_rms = scaled_norm / math.sqrt(flat.shape[1])
        rms = max_abs * scaled_rms  # scaled_rms <= 1, so this cannot overflow

        # Saturate the norm diagnostic without first forming an overflowing
        # max_abs * scaled_norm product.
        dtype_max = torch.as_tensor(
            torch.finfo(values.dtype).max, device=values.device, dtype=work_dtype
        )
        norm = max_abs * torch.minimum(scaled_norm, dtype_max / safe_max)
        return norm.to(values.dtype), rms

    def _report_work(value: torch.Tensor) -> torch.Tensor:
        """Convert a stable working statistic to model dtype without inf."""
        report_max = torch.as_tensor(
            torch.finfo(grad.dtype).max, device=value.device, dtype=value.dtype
        )
        return value.clamp_min(0).clamp_max(report_max).to(grad.dtype)

    grad_norm, _ = _stable_row_stats(grad)

    variance = torch.as_tensor(posterior_variance, device=grad.device, dtype=grad.dtype)
    if variance.ndim == 0:
        variance = variance.expand(grad.shape[0])
    elif variance.numel() == 1:
        # Treat a singleton tensor like a scalar (useful when a scheduler
        # returns shape ``[1]`` for a shared posterior variance).
        variance = variance.reshape(()).expand(grad.shape[0])
    if variance.numel() != grad.shape[0]:
        raise ValueError(
            "posterior_variance must be scalar or contain one value per sample; "
            f"got shape {tuple(variance.shape)} for batch {grad.shape[0]}"
        )
    variance = variance.reshape(grad.shape[0], *([1] * (grad.ndim - 1)))
    if not torch.isfinite(variance).all() or (variance < 0).any():
        raise ValueError("posterior_variance must be finite and non-negative")

    update = float(guidance_scale) * grad
    if not torch.isfinite(update).all():
        raise ValueError("guidance update overflowed to a non-finite value")
    update_norm, update_rms_work = _stable_row_stats(update)
    update_rms = _report_work(update_rms_work)
    # Posterior variance is used only to report the unguided noise scale; it
    # does not precondition the canonical guidance update.
    noise_rms_work = variance.reshape(variance.shape[0], -1)[:, 0].to(
        update_rms_work.dtype
    ).sqrt()

    if unguided_drift is None:
        drift_rms_work = torch.zeros_like(noise_rms_work)
    else:
        if unguided_drift.shape != grad.shape:
            raise ValueError(
                f"unguided_drift must have shape {tuple(grad.shape)}, "
                f"got {tuple(unguided_drift.shape)}"
            )
        if unguided_drift.device != grad.device:
            raise ValueError("unguided_drift must be on the same device as grad")
        if not torch.isfinite(unguided_drift).all():
            raise ValueError("unguided_drift must contain only finite values")
        _, drift_rms_work = _stable_row_stats(unguided_drift.detach())
    transition_rms_work = torch.hypot(drift_rms_work, noise_rms_work)
    if not torch.isfinite(transition_rms_work).all():
        raise ValueError("unguided transition scale is non-finite")

    noise_rms = _report_work(noise_rms_work)
    drift_rms = _report_work(drift_rms_work)
    transition_rms = _report_work(transition_rms_work)
    # Ratios are formed in the stable dtype as well.  This avoids an overflow
    # merely while preparing diagnostics for a valid finite update.
    update_noise_ratio_work = torch.zeros_like(update_rms_work)
    noise_nonzero = noise_rms_work > 0
    update_noise_ratio_work[noise_nonzero] = (
        update_rms_work[noise_nonzero] / noise_rms_work[noise_nonzero]
    )
    update_transition_ratio_work = torch.zeros_like(update_rms_work)
    transition_nonzero = transition_rms_work > 0
    update_transition_ratio_work[transition_nonzero] = (
        update_rms_work[transition_nonzero] / transition_rms_work[transition_nonzero]
    )
    update_noise_ratio = _report_work(update_noise_ratio_work)
    update_transition_ratio = _report_work(update_transition_ratio_work)

    diagnostics = {
        "grad_norm": grad_norm.detach(),
        "update_norm": update_norm.detach(),
        "update_rms": update_rms.detach(),
        "noise_rms": noise_rms.detach(),
        "drift_rms": drift_rms.detach(),
        "transition_rms": transition_rms.detach(),
        "update_noise_ratio": update_noise_ratio.detach(),
        "update_transition_ratio": update_transition_ratio.detach(),
    }
    return update, diagnostics


def build_parser() -> argparse.ArgumentParser:
    """Build the sampler CLI without loading data or a checkpoint."""
    parser = argparse.ArgumentParser("TailDiff guided sampler for DDPM")
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument(
        "--batch-size", dest="guidance_batch_size", type=int, default=1000,
        help="Generated paths per guidance loss (paper default: min(N, 1000)).",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument(
        "--guidance-scale", type=float, required=True,
        help="Scale applied to the guidance gradient.",
    )
    parser.add_argument(
        "--guidance-start-pct", type=float, required=True,
        help="Fraction of the low-noise reverse timeline in which guidance is active.",
    )
    parser.add_argument(
        "--guidance-every", type=int, default=1,
        help="Apply guidance every N reverse steps (default: 1).",
    )
    parser.add_argument(
        "--guidance-log-every",
        type=int,
        default=10,
        help="Print guidance diagnostics every N denoising steps (0 disables).",
    )

    parser.add_argument(
        "--include-mr", action="store_true",
        help="Add differentiable mean-reversion projections.",
    )
    parser.add_argument(
        "--include-tf", action="store_true",
        help="Add differentiable trend-following projections.",
    )
    parser.add_argument(
        "--smooth-temp", type=float, default=10.0,
        help="Sigmoid temperature for the optional soft MR/TF trading signals.",
    )
    parser.add_argument(
        "--real-batch-split", choices=("is", "oos"), default="is",
        help="Reference data used by guidance (default: in-sample).",
    )
    projection_group = parser.add_mutually_exclusive_group()
    projection_group.add_argument(
        "--only-stk", action="store_true",
        help="Use individual-stock projections, excluding static portfolios.",
    )
    projection_group.add_argument(
        "--only-trans", action="store_true",
        help="Use static-portfolio projections, excluding individual stocks.",
    )
    parser.add_argument(
        "--tail-prob", type=float, default=TAIL_PROBABILITY,
        help="Left-tail probability used by guidance (default: 0.05).",
    )

    parser.add_argument("--grad-checkpoint-loss", action="store_true",
                        help="Recompute the per-column guidance loss in the backward pass "
                             "instead of retaining all columns. Mathematically identical; "
                             "useful with a large reference batch.")
    parser.add_argument("--diag-csv", type=str, default="",
                        help="Optional path to write per-step guidance diagnostics.")
    parser.add_argument("--timing-json", type=str, default="",
                        help="Optional path to write sampling wall time and peak GPU memory.")
    # Data args — no defaults so config.yaml values are used unless explicitly overridden on CLI
    parser.add_argument("--data-name", type=str, help="Name of the dataset")
    parser.add_argument("--tickers", nargs="+", help="List of tickers")
    parser.add_argument("--len", type=int, help="Number of in-sample reference paths")

    parser.add_argument("--config", type=str, default="config.yaml")
    return parser


def main() -> None:
    parser = build_parser()
    _, unknown = parser.parse_known_args()
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    opt = load_config(model="diffusion", parser=parser)

    if not math.isfinite(float(opt.guidance_start_pct)) or not 0.0 <= opt.guidance_start_pct <= 1.0:
        raise ValueError("guidance_start_pct must lie in [0, 1]")
    if not math.isfinite(float(opt.guidance_scale)) or opt.guidance_scale < 0:
        raise ValueError("guidance_scale must be non-negative")
    if opt.n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    if opt.guidance_batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if opt.guidance_log_every < 0:
        raise ValueError("guidance_log_every must be non-negative")
    if opt.guidance_every < 1:
        raise ValueError("guidance_every must be a positive integer")
    if not math.isfinite(float(opt.tail_prob)) or not 0.0 < opt.tail_prob < 1.0:
        raise ValueError("tail_prob must lie strictly between 0 and 1")
    if not math.isfinite(float(opt.smooth_temp)) or opt.smooth_temp <= 0:
        raise ValueError("smooth_temp must be finite and positive")

    if opt.normalizer != "standard" or opt.beta_schedule != "linear":
        raise ValueError("TailDiff sampling requires standard normalization and a linear beta schedule")

    set_seed(opt.seed)
    device = torch.device("cpu" if opt.cpu or not torch.cuda.is_available() else "cuda")

    ckpt = torch.load(opt.checkpoint_path, map_location=device, weights_only=False)

    model = DiffusionUNet(
        in_channels=opt.n_rows,
        base_channels=opt.hidden_dim,
        time_dim=opt.time_dim,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    mean = ckpt.get("mean")
    std = ckpt.get("std")
    if mean is None or std is None:
        raise ValueError("Checkpoint missing mean/std; required for denormalization-guidance.")
    normalizer = StandardNormalizer(mean, std, device)

    timesteps = opt.timesteps
    betas = make_beta_schedule(timesteps).to(device)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)
    posterior_var = betas * (1 - alpha_bar_prev) / (1 - alpha_bar)

    projector = StkPortProjection(
        n_assets=opt.n_rows,
        n_trans=opt.n_trans,
        cap=opt.Cap,
        static_way=opt.static_way,
        insample=True,
        data_root=opt.data_root,
    ).to(device)

    mrtf_projector = None
    if opt.include_mr or opt.include_tf:
        # Calibrate strategy thresholds on the first 100 in-sample paths.
        from data.gen_thresholds import gen_thresholds

        percentile_l = list(opt.thresholds_pct[0])
        threshold_reference_size = min(
            int(opt.len), STRATEGY_THRESHOLD_REFERENCE_SIZE
        )
        st_mr = lt_mr = st_tf = lt_tf = None
        if opt.include_mr:
            thresholds_mr = gen_thresholds(
                opt.data_name,
                opt.tickers,
                "MR",
                percentile_l,
                threshold_reference_size,
                opt.WH,
            )
            lt_mr = thresholds_mr[:, -2].astype(np.float32)
            st_mr = thresholds_mr[:, -1].astype(np.float32)
        if opt.include_tf:
            thresholds_tf = gen_thresholds(
                opt.data_name,
                opt.tickers,
                "TF",
                percentile_l,
                threshold_reference_size,
                opt.WH,
            )
            st_tf = thresholds_tf[:, 0].astype(np.float32)
            lt_tf = thresholds_tf[:, 1].astype(np.float32)

        mrtf_projector = SoftMRTFProjection(
            n_assets=opt.n_rows,
            wh=opt.WH,
            cap=opt.Cap,
            lr=opt.ratios[0],
            sr=opt.ratios[1],
            st_mr=st_mr,
            lt_mr=lt_mr,
            st_tf=st_tf,
            lt_tf=lt_tf,
            smooth_temp=opt.smooth_temp,
            include_mr=opt.include_mr,
            include_tf=opt.include_tf,
        ).to(device)
        print(
            f"MR/TF guidance: include_mr={opt.include_mr}, "
            f"include_tf={opt.include_tf}, smooth_temp={opt.smooth_temp}, "
            f"projections={mrtf_projector.projection_names}"
        )

    x0_real_raw = load_real_reference_dataset(opt, device)
    pnl_real_ref, real_tail_thresholds = precompute_real_reference(
        x0_real_raw=x0_real_raw,
        projector=projector,
        mrtf_projector=mrtf_projector,
        tail_prob=opt.tail_prob,
        only_stk=opt.only_stk,
        only_trans=opt.only_trans,
    )
    print(f"Real reference: {x0_real_raw.shape[0]} samples, {pnl_real_ref.shape[1]} projection columns.")
    print("Guidance method: TailDiff")

    diag_rows = [] if opt.diag_csv else None

    all_samples = []
    guidance_batch_size = min(opt.guidance_batch_size, opt.n_samples)
    batch_plan = guidance_batch_plan(
        opt.n_samples,
        guidance_batch_size,
    )

    # Wall time and peak memory are measured over the sampling loop only, so the
    # figure excludes checkpoint load and reference precomputation and matches the
    # per-step cost of Eq. (runtime_cost). reset_peak_memory_stats discards the
    # allocation high-water mark left by the reference precompute above.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    sampling_t0 = time.perf_counter()
    for batch_idx, (bs, reported_bs) in enumerate(batch_plan, start=1):
        x = torch.randn(bs, opt.n_rows, opt.n_cols, device=device)

        for step in reversed(range(timesteps)):
            t = torch.full((bs,), step, dtype=torch.long, device=device)

            x_in = x.detach().requires_grad_(True)
            eps = model(x_in, t)

            beta_t = betas[t].view(-1, 1, 1)
            sqrt_one_minus = torch.sqrt(1 - alpha_bar[t]).view(-1, 1, 1)
            sqrt_recip_alpha_t = (1.0 / torch.sqrt(1.0 - beta_t))
            model_mean = sqrt_recip_alpha_t * (x_in - beta_t / sqrt_one_minus * eps)

            start_window_active = ((step / float(timesteps - 1)) <= float(opt.guidance_start_pct))
            apply_guidance = should_apply_guidance(
                step=step,
                timesteps=timesteps,
                guidance_scale=opt.guidance_scale,
                guidance_start_pct=opt.guidance_start_pct,
                guidance_every=opt.guidance_every,
            )

            guidance_loss_val = None
            mean_grad_norm_val = None
            update_diag = None

            if apply_guidance:
                sqrt_ab = torch.sqrt(alpha_bar[t]).view(-1, 1, 1)
                x0_pred_norm = (x_in - sqrt_one_minus * eps) / sqrt_ab
                x0_pred_raw = normalizer.denormalize(x0_pred_norm)

                loss_g, diag_g = compute_tailcrps_guidance_loss(
                    x0_pred_raw=x0_pred_raw,
                    projector=projector,
                    pnl_real_ref=pnl_real_ref,
                    mrtf_projector=mrtf_projector,
                    tail_prob=opt.tail_prob,
                    only_stk=opt.only_stk,
                    only_trans=opt.only_trans,
                    grad_checkpoint=opt.grad_checkpoint_loss,
                )
                grad = torch.autograd.grad(loss_g, x_in, retain_graph=False, create_graph=False)[0]
                gnorm = torch.linalg.vector_norm(grad.reshape(grad.shape[0], -1), ord=2, dim=1)
                guidance_loss_val = float(loss_g.detach().item())
                mean_grad_norm_val = float(gnorm.mean().detach().item())
                update, update_diag = compute_guidance_update(
                    grad=grad,
                    guidance_scale=opt.guidance_scale,
                    posterior_variance=posterior_var[t],
                    unguided_drift=model_mean - x_in,
                )
                model_mean = model_mean - update

                if diag_rows is not None and diag_g is not None:
                    diag_rows.append({
                        "batch": batch_idx,
                        "step": step,
                        "loss": guidance_loss_val,
                        "grad_norm": mean_grad_norm_val,
                        "anchor_mean": float(diag_g["anchor"].mean()),
                        "anchor_absmean": float(diag_g["anchor"].abs().mean()),
                        "vhat_mean": float(diag_g["vhat"].mean()),
                        "v_ref_mean": float(real_tail_thresholds.mean()),
                        "n_eff_mean": float(diag_g["n_eff"].mean()),
                        "n_eff_min": float(diag_g["n_eff"].min()),
                        "ess_w_median": float(diag_g["ess_w"].median()),
                        "ess_w_min": float(diag_g["ess_w"].min()),
                        "max_w_max": float(diag_g["max_w"].max()),
                        "ift_derivative_mass_min": float(diag_g["ift_derivative_mass"].min()),
                        "quantile_sigmoid_clamp_rate": float(
                            diag_g["quantile_sigmoid_clamp_rate"].mean()
                        ),
                        "tail_sigmoid_clamp_rate": float(
                            diag_g["tail_sigmoid_clamp_rate"].mean()
                        ),
                        "tail_skipped_frac": float(diag_g["tail_skipped_frac"]),
                        "skipped_frac": float(diag_g["skipped_frac"]),
                        "update_norm_mean": float(update_diag["update_norm"].mean()),
                        "update_norm_max": float(update_diag["update_norm"].max()),
                        "update_transition_ratio_mean": float(update_diag["update_transition_ratio"].mean()),
                        "update_transition_ratio_max": float(update_diag["update_transition_ratio"].max()),
                    })

            should_log = (
                opt.guidance_log_every > 0
                and start_window_active
                and (step % opt.guidance_log_every == 0 or step == 0)
            )
            if should_log:
                loss_str = "N/A" if guidance_loss_val is None else f"{guidance_loss_val:.6f}"
                grad_str = "N/A" if mean_grad_norm_val is None else f"{mean_grad_norm_val:.6f}"
                print(
                    f"[diag] batch={batch_idx} step={step:04d}/{timesteps - 1:04d} "
                    f"gate_active={apply_guidance} guidance_loss={loss_str} mean_grad_norm={grad_str}"
                    + (
                        ""
                        if update_diag is None
                        else f" update_norm={float(update_diag['update_norm'].mean()):.6f}"
                    )
                )

            if step > 0:
                noise = torch.randn_like(x)
                var_t = posterior_var[t].view(-1, 1, 1)
                x = model_mean.detach() + torch.sqrt(var_t) * noise
            else:
                x = model_mean.detach()

        x_raw = normalizer.denormalize(x).cpu().numpy()
        all_samples.append(x_raw[:reported_bs])

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    sampling_seconds = time.perf_counter() - sampling_t0
    peak_mem_bytes = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )
    peak_reserved_bytes = (
        torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    )
    print(
        f"Sampling wall time: {sampling_seconds:.1f}s "
        f"({sampling_seconds / 60.0:.2f} min) | "
        f"peak allocated: {peak_mem_bytes / 2**30:.2f} GiB | "
        f"peak reserved: {peak_reserved_bytes / 2**30:.2f} GiB"
    )

    out = np.concatenate(all_samples, axis=0)
    os.makedirs(os.path.dirname(opt.out) or ".", exist_ok=True)
    np.save(opt.out, out)
    print(f"Saved guided samples: {out.shape} -> {opt.out}")

    if opt.timing_json:
        timing_payload = {
            "argv": sys.argv,
            "checkpoint_path": os.path.abspath(opt.checkpoint_path),
            "output_path": os.path.abspath(opt.out),
            "config_path": os.path.abspath(opt.config),
            "objective": "tail_law_crps",
            "data_name": opt.data_name,
            "tickers": list(opt.tickers),
            "series_length": int(opt.len),
            "tail_probability": float(opt.tail_prob),
            "n_trans": int(opt.n_trans),
            "capital": float(opt.Cap),
            "static_portfolio_mode": opt.static_way,
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
            ),
            "n_samples": int(opt.n_samples),
            "batch_size": int(guidance_batch_size),
            "timesteps": int(timesteps),
            "guidance_scale": float(opt.guidance_scale),
            "guidance_start_pct": float(opt.guidance_start_pct),
            "guidance_every": int(opt.guidance_every),
            "gradient_checkpointing": bool(opt.grad_checkpoint_loss),
            "guides_terminal_step": True,
            "projection_set": "_".join(
                name
                for name, enabled in (
                    ("stk", not opt.only_trans),
                    ("trans", not opt.only_stk),
                    ("mr", opt.include_mr),
                    ("tf", opt.include_tf),
                )
                if enabled
            ),
            "include_mr": bool(opt.include_mr),
            "include_tf": bool(opt.include_tf),
            "only_stk": bool(opt.only_stk),
            "only_trans": bool(opt.only_trans),
            "strategy_threshold_reference_size": (
                min(int(opt.len), STRATEGY_THRESHOLD_REFERENCE_SIZE)
                if opt.include_mr or opt.include_tf
                else None
            ),
            "smoothing_scale": "generated_mad",
            "projection_reduction": "sum",
            "tau_q_tilde": TAU_Q_TILDE,
            "tau_t_tilde": TAU_T_TILDE,
            "min_tail_eff": MIN_TAIL_EFFECTIVE_COUNT,
            "reference_split": opt.real_batch_split,
            "final_batch_policy": "short",
            "reference_size": int(pnl_real_ref.shape[0]),
            "reference_columns": int(pnl_real_ref.shape[1]),
            "seed": int(opt.seed),
            "sampling_seconds": float(sampling_seconds),
            "sampling_minutes": float(sampling_seconds / 60.0),
            "peak_allocated_bytes": int(peak_mem_bytes),
            "peak_allocated_gib": float(peak_mem_bytes / 2**30),
            "peak_reserved_bytes": int(peak_reserved_bytes),
            "peak_reserved_gib": float(peak_reserved_bytes / 2**30),
        }
        os.makedirs(os.path.dirname(opt.timing_json) or ".", exist_ok=True)
        with open(opt.timing_json, "w") as fh:
            json.dump(timing_payload, fh, indent=2)
        print(f"Saved timing: {opt.timing_json}")

    if diag_rows:
        import csv
        os.makedirs(os.path.dirname(opt.diag_csv) or ".", exist_ok=True)
        with open(opt.diag_csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(diag_rows[0].keys()))
            writer.writeheader()
            writer.writerows(diag_rows)
        print(f"Saved guidance diagnostics: {len(diag_rows)} rows -> {opt.diag_csv}")


if __name__ == "__main__":
    main()
