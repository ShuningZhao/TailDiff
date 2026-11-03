"""DDPM backbone and training for TailDiff."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import json
import math
import random
import time
from os.path import join

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data.dataset import Dataset_IS, Dataset_OOS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        device = timesteps.device
        half_dim = self.dim // 2
        emb_factor = math.log(10000) / max(half_dim - 1, 1)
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
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = self.norm1(h)
        t_emb_proj = self.time_mlp(t_emb).unsqueeze(-1)
        h = h + t_emb_proj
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
             x = F.interpolate(x, size=x2.shape[-1], mode='linear', align_corners=False)
        x = torch.cat([x, x2], dim=1)
        x = self.block3(x, t_emb)
        
        x = self.up2(x)
        if x.shape[-1] != x1.shape[-1]:
             x = F.interpolate(x, size=x1.shape[-1], mode='linear', align_corners=False)
        x = torch.cat([x, x1], dim=1)
        x = self.block4(x, t_emb)
        
        return self.outc(x)


def make_beta_schedule(schedule: str, timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    if schedule == "linear":
        betas = torch.linspace(beta_start, beta_end, timesteps)
    elif schedule == "cosine":
        steps = torch.arange(timesteps + 1, dtype=torch.float32)
        alphas_cumprod = torch.cos(((steps / timesteps) + 0.008) / 1.008 * math.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = betas.clamp(0.0001, 0.9999)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")
    return betas


class GaussianDiffusion:
    def __init__(self, timesteps: int, schedule: str, device: torch.device) -> None:
        self.timesteps = timesteps
        self.device = device
        betas = make_beta_schedule(schedule, timesteps).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer = lambda name, val: setattr(self, name, val)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1 - alphas_cumprod))
        self.register_buffer("posterior_variance", betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            self.sqrt_alphas_cumprod[t].unsqueeze(1).unsqueeze(2) * x0
            + self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(1).unsqueeze(2) * noise
        )

    def p_losses(self, model: nn.Module, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise)
        predicted = model(x_noisy, t)
        return F.mse_loss(predicted, noise)

    @torch.no_grad()
    def p_sample(self, model: nn.Module, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        betas_t = self.betas[t].unsqueeze(1).unsqueeze(2)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(1).unsqueeze(2)
        sqrt_recip_alphas = (1.0 / torch.sqrt(1.0 - betas_t)).to(x.device)
        model_mean = sqrt_recip_alphas * (x - betas_t / sqrt_one_minus * model(x, t))
        posterior_var = self.posterior_variance[t].unsqueeze(1).unsqueeze(2)
        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().unsqueeze(1).unsqueeze(2)
        return model_mean + nonzero_mask * torch.sqrt(posterior_var) * noise

    @torch.no_grad()
    def sample(self, model: nn.Module, batch_size: int, data_shape: tuple) -> torch.Tensor:
        model.eval()
        x = torch.randn(batch_size, *data_shape, device=self.device)
        for step in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), step, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, t)
        return x


class StandardNormalizer:
    def __init__(self, mean, std, device: torch.device) -> None:
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=device)
        self.std = torch.where(self.std <= 1e-6, torch.full_like(self.std, 1e-6), self.std)

    def _reshape_stats(self, stats: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if stats.ndim == 0 or batch.ndim == 0:
            return stats
        # Channels are dim 1 for batched tensors (B, C, T) and dim 0 otherwise.
        channel_dim = 1 if batch.ndim >= 3 else 0
        shape = [1] * batch.ndim
        shape[channel_dim] = -1
        return stats.view(*shape)

    def normalize(self, batch: torch.Tensor) -> torch.Tensor:
        mean = self._reshape_stats(self.mean.to(batch.device), batch)
        std = self._reshape_stats(self.std.to(batch.device), batch)
        return (batch - mean) / std

    def denormalize(self, batch: torch.Tensor) -> torch.Tensor:
        mean = self._reshape_stats(self.mean.to(batch.device), batch)
        std = self._reshape_stats(self.std.to(batch.device), batch)
        return batch * std + mean


class MinMaxNormalizer:
    def __init__(self, min_val, max_val, device: torch.device) -> None:
        self.min_val = torch.as_tensor(min_val, dtype=torch.float32, device=device)
        self.max_val = torch.as_tensor(max_val, dtype=torch.float32, device=device)
        self.scale = self.max_val - self.min_val
        self.scale = torch.where(self.scale == 0, torch.ones_like(self.scale), self.scale)

    def _reshape_stats(self, stats: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if stats.ndim == 0 or batch.ndim == 0:
            return stats
        # Channels are dim 1 for batched tensors (B, C, T) and dim 0 otherwise.
        channel_dim = 1 if batch.ndim >= 3 else 0
        shape = [1] * batch.ndim
        shape[channel_dim] = -1
        return stats.view(*shape)

    def normalize(self, batch: torch.Tensor) -> torch.Tensor:
        min_val = self._reshape_stats(self.min_val.to(batch.device), batch)
        scale = self._reshape_stats(self.scale.to(batch.device), batch)
        return 2 * (batch - min_val) / scale - 1

    def denormalize(self, batch: torch.Tensor) -> torch.Tensor:
        min_val = self._reshape_stats(self.min_val.to(batch.device), batch)
        scale = self._reshape_stats(self.scale.to(batch.device), batch)
        return (batch + 1) / 2 * scale + min_val


def compute_dataset_stats(dataset: Dataset_IS) -> tuple:
    total = None
    total_sq = None
    count = None
    for sample in dataset.samples:
        tensor = sample.float()
        sample_total = tensor.sum(dim=1)
        sample_total_sq = (tensor ** 2).sum(dim=1)
        sample_count = torch.full_like(sample_total, tensor.size(1), dtype=torch.float32)
        if total is None:
            total = sample_total
            total_sq = sample_total_sq
            count = sample_count
        else:
            total = total + sample_total
            total_sq = total_sq + sample_total_sq
            count = count + sample_count
    if total is None or total_sq is None or count is None:
        raise ValueError("Dataset is empty; cannot compute mean/std statistics.")
    mean = total / count
    var = torch.clamp(total_sq / count - mean ** 2, min=1e-6)
    std = torch.sqrt(var)
    return mean, std


def compute_dataset_minmax(dataset: Dataset_IS) -> tuple:
    min_val = None
    max_val = None
    for sample in dataset.samples:
        tensor = sample.float()
        sample_min = tensor.min(dim=1).values
        sample_max = tensor.max(dim=1).values
        if min_val is None:
            min_val = sample_min
            max_val = sample_max
        else:
            min_val = torch.minimum(min_val, sample_min)
            max_val = torch.maximum(max_val, sample_max)
    if min_val is None or max_val is None:
        raise ValueError("Dataset is empty; cannot compute min/max statistics.")
    return min_val, max_val


class DiffusionTrainer:
    def __init__(self, opt: argparse.Namespace) -> None:
        self.opt = opt
        self.device = torch.device(
            "cuda",
            opt.local_rank if opt.distributed and torch.cuda.is_available() else 0,
        ) if torch.cuda.is_available() and not opt.cpu else torch.device("cpu")

        data_path = join(opt.data_root, "gan_data", opt.data_name)
        if not os.path.isdir(data_path):
            raise FileNotFoundError(f"Data path not found: {data_path}")

        dataset = Dataset_IS(opt.tickers, data_path, opt.len)
        self.data_shape = (opt.n_rows, opt.n_cols)

        # Compute stats for both normalizers
        self.mean, self.std = compute_dataset_stats(dataset)
        self.min_val, self.max_val = compute_dataset_minmax(dataset)
        
        if opt.normalizer == "standard":
            self.normalizer = StandardNormalizer(self.mean, self.std, self.device)
        elif opt.normalizer == "minmax":
            self.normalizer = MinMaxNormalizer(self.min_val, self.max_val, self.device)
        else:
            raise ValueError(f"Unknown normalizer: {opt.normalizer}")

        self.sampler = None
        if opt.distributed:
            self.sampler = DistributedSampler(
                dataset,
                num_replicas=opt.world_size,
                rank=opt.rank,
                shuffle=True,
                drop_last=True,
            )

        self.loader = DataLoader(
            dataset,
            batch_size=opt.batch_size,
            shuffle=self.sampler is None,
            drop_last=True,
            num_workers=opt.num_workers,
            pin_memory=self.device.type == "cuda",
            sampler=self.sampler,
        )

        test_dataset = Dataset_OOS(opt.tickers, data_path, opt.len)
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=opt.batch_size,
            shuffle=False,
            num_workers=opt.num_workers,
            pin_memory=self.device.type == "cuda",
        )

        base_model = DiffusionUNet(
            in_channels=self.data_shape[0],
            base_channels=opt.hidden_dim,
            time_dim=opt.time_dim,
        ).to(self.device)

        if opt.distributed:
            self.model = DDP(base_model, device_ids=[self.device.index] if self.device.type == "cuda" else None)
        else:
            self.model = base_model

        self.diffusion = GaussianDiffusion(opt.timesteps, opt.beta_schedule, self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=opt.lr)
        self.grad_clip = opt.grad_clip
        self.gen_data_path = join(opt.output_root, f"Gens/{opt.version}")
        self.model_path = join(opt.output_root, f"Models/{opt.version}")
        os.makedirs(self.gen_data_path, exist_ok=True)
        os.makedirs(self.model_path, exist_ok=True)
        self.config_path = join(self.model_path, "config.json")
        self.is_main_process = (not opt.distributed) or opt.rank == 0
        if self.is_main_process:
            self._save_config()

    def _save_config(self) -> None:
        cfg = vars(self.opt).copy()
        mean = self.mean.tolist() if torch.is_tensor(self.mean) else self.mean
        std = self.std.tolist() if torch.is_tensor(self.std) else self.std
        min_val = self.min_val.tolist() if torch.is_tensor(self.min_val) else self.min_val
        max_val = self.max_val.tolist() if torch.is_tensor(self.max_val) else self.max_val
        cfg.update({
            "mean": mean,
            "std": std,
            "min_val": min_val,
            "max_val": max_val
        })
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        count = 0
        for batch in self.test_loader:
            batch = batch.float().to(self.device)
            batch = self.normalizer.normalize(batch)
            t = torch.randint(0, self.diffusion.timesteps, (batch.size(0),), device=self.device)
            loss = self.diffusion.p_losses(self.model, batch, t)
            total_loss += loss.item()
            count += 1
        self.model.train()
        return total_loss / count if count > 0 else 0.0

    def train(self) -> None:
        global_step = 0
        start = time.time()
        for epoch in range(1, self.opt.n_epochs + 1):
            if self.sampler is not None:
                self.sampler.set_epoch(epoch)
            epoch_loss = 0.0
            for batch in self.loader:
                batch = batch.float().to(self.device)
                batch = self.normalizer.normalize(batch)
                t = torch.randint(0, self.diffusion.timesteps, (batch.size(0),), device=self.device)
                loss = self.diffusion.p_losses(self.model, batch, t)
                self.optimizer.zero_grad()
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                epoch_loss += loss.item()
                global_step += 1
            avg_loss = epoch_loss / len(self.loader)
            if self.is_main_process and epoch % self.opt.log_interval == 0:
                elapsed = time.time() - start
                val_loss = self.validate()
                print(f"[Epoch {epoch}/{self.opt.n_epochs}] loss={avg_loss:.6f} val_loss={val_loss:.6f} elapsed={elapsed/60:.2f}m")
            if self.is_main_process and epoch >= self.opt.save_start and epoch % self.opt.checkpoint_interval == 0:
                self._save_checkpoint(epoch)
            if self.is_main_process and epoch >= self.opt.save_start and epoch % self.opt.sample_interval == 0:
                self.sample_and_save(epoch)
        if self.is_main_process:
            self._save_checkpoint(self.opt.n_epochs)

    def _save_checkpoint(self, epoch: int) -> None:
        model_state = self.model.module.state_dict() if hasattr(self.model, "module") else self.model.state_dict()
        ckpt = {
            "model_state": model_state,
            "optimizer_state": self.optimizer.state_dict(),
            "epoch": epoch,
            "mean": self.mean,
            "std": self.std,
            "min_val": self.min_val,
            "max_val": self.max_val
        }
        path = join(self.model_path, f"diffusion_id{self.opt.model_id}_epoch_{epoch}.pt")
        torch.save(ckpt, path)

    def sample_and_save(self, epoch: int) -> None:
        if not self.is_main_process:
            return
        eval_model = self.unwrap_model()
        samples = []
        remaining = self.opt.sample_size
        batch = min(self.opt.batch_size, remaining)
        while remaining > 0:
            current_bs = min(batch, remaining)
            gen = self.diffusion.sample(eval_model, current_bs, self.data_shape)
            samples.append(gen.cpu())
            remaining -= current_bs
        stacked = torch.cat(samples, dim=0)
        stacked = self.normalizer.denormalize(stacked).cpu().numpy()
        file_name = f"Fake_id{self.opt.model_id}_E{epoch}.npy"
        np.save(join(self.gen_data_path, file_name), stacked)
        print(f"Saved samples to {file_name}")

    def unwrap_model(self) -> nn.Module:
        return self.model.module if hasattr(self.model, "module") else self.model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the TailDiff DDPM backbone")

    # Data Configuration
    data_group = parser.add_argument_group("Data Configuration")
    data_group.add_argument("--data_root", type=str, default="./artifacts", help="Root directory for data")
    data_group.add_argument("--data_name", type=str, default="1_Gauss+1_AR50+1_AR-12+1_GARCH-T5+1_GARCH-T10", help="Name of the dataset folder")
    data_group.add_argument("--len", type=int, default=50000, help="Input data size (number of samples)")
    data_group.add_argument("--n_rows", type=int, default=5, help="Number of rows (assets) in the data")
    data_group.add_argument("--n_cols", type=int, default=100, help="Number of columns (time steps) in the data")
    data_group.add_argument("--tickers", nargs="+", default=["Gauss", "AR50", "AR-12", "GARCH-T5", "GARCH-T10"], help="List of ticker names")
    data_group.add_argument("--normalizer", type=str, default="standard", choices=["standard", "minmax"], help="Data normalization method")

    # Model Configuration
    model_group = parser.add_argument_group("Model Configuration")
    model_group.add_argument("--hidden_dim", type=int, default=64, help="Hidden dimension size for the UNet")
    model_group.add_argument("--num_layers", type=int, default=4, help="Number of layers in the UNet")
    model_group.add_argument("--time_dim", type=int, default=256, help="Dimension of time embeddings")
    model_group.add_argument("--timesteps", type=int, default=1000, help="Number of diffusion timesteps")
    model_group.add_argument("--beta_schedule", type=str, default="linear", choices=["linear", "cosine"], help="Beta schedule type")

    # Training Configuration
    train_group = parser.add_argument_group("Training Configuration")
    train_group.add_argument("--n_epochs", type=int, default=4000, help="Number of training epochs")
    train_group.add_argument("--batch_size", type=int, default=256, help="Batch size for training")
    train_group.add_argument("--lr", type=float, default=0.00001, help="Learning rate")
    train_group.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping value")
    train_group.add_argument("--seed", type=int, default=7, help="Random seed")
    train_group.add_argument("--num_workers", type=int, default=4, help="Number of data loading workers")
    train_group.add_argument("--cpu", action="store_true", help="Force CPU usage")
    train_group.add_argument("--dry_run", action="store_true", help="Run a quick shape check without datasets")

    # Output & Logging
    log_group = parser.add_argument_group("Output & Logging")
    log_group.add_argument("--output_root", type=str, default="./artifacts", help="Root directory for outputs")
    log_group.add_argument("--version", type=str, default="DiffusionTest", help="Version string for the experiment")
    log_group.add_argument("--model_id", type=int, default=0, help="ID of the model (For run identification)")
    log_group.add_argument("--save_start", type=int, default=1000, help="Epoch to start saving model and samples")
    log_group.add_argument("--sample_interval", type=int, default=1, help="Interval (in epochs) to sample and save generated data")
    log_group.add_argument("--checkpoint_interval", type=int, default=100, help="Interval (in epochs) to save model checkpoints")
    log_group.add_argument("--log_interval", type=int, default=10, help="Interval (in epochs) to log training progress in the console.")
    log_group.add_argument("--sample_size", type=int, default=1000, help="Number of samples to generate during sampling")

    # Distributed Training
    dist_group = parser.add_argument_group("Distributed Training")
    dist_group.add_argument("--distributed", action="store_true", help="Enable DistributedDataParallel training")
    dist_group.add_argument("--local_rank", type=int, default=-1, help="Local rank passed by torchrun")
    dist_group.add_argument("--dist_backend", type=str, default="nccl", help="Distributed backend")
    dist_group.add_argument("--dist_url", type=str, default="env://", help="Distributed init URL")

    return parser


def dry_run(opt: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not opt.cpu else "cpu")
    data_shape = (opt.n_rows, opt.n_cols)
    model = DiffusionUNet(
        in_channels=opt.n_rows,
        base_channels=opt.hidden_dim,
        time_dim=opt.time_dim,
    ).to(device)
    diffusion = GaussianDiffusion(opt.timesteps, opt.beta_schedule, device)
    dummy = torch.randn(opt.batch_size, *data_shape, device=device)
    t = torch.randint(0, diffusion.timesteps, (opt.batch_size,), device=device)
    loss = diffusion.p_losses(model, dummy, t)
    loss.backward()
    samples = diffusion.sample(model, min(8, opt.batch_size), data_shape)
    print(f"Dry run complete: loss={loss.item():.6f}, sample_shape={samples.shape}")


if __name__ == "__main__":
    from utils.config import load_config
    parser = build_parser()
    opt = load_config(model='diffusion', parser=parser)
    set_seed(opt.seed)
    if opt.distributed:
        if opt.local_rank == -1:
            opt.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(opt.local_rank)
        dist.init_process_group(backend=opt.dist_backend, init_method=opt.dist_url)
        opt.rank = dist.get_rank()
        opt.world_size = dist.get_world_size()
    else:
        opt.rank = 0
        opt.world_size = 1
    if opt.dry_run:
        dry_run(opt)
    else:
        trainer = DiffusionTrainer(opt)
        trainer.train()
    if opt.distributed:
        dist.destroy_process_group()
