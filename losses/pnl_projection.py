"""Differentiable PnL projections used by TailDiff guidance."""

import os
from os.path import join
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class StkPortProjection(nn.Module):
    """Map raw return paths to individual-stock and static-portfolio PnL.

    The selected static-portfolio transition matrix is
    loaded once and registered as a module buffer.
    """

    PROJECTION_NAMES: List[str] = [
        "Stk-1", "Stk-2", "Stk-3", "Stk-4", "Stk-5"
    ] + [f"Trans-{i + 1}" for i in range(50)]

    def __init__(
        self,
        n_assets: int = 5,
        n_trans: int = 50,
        cap: float = 10.0,
        static_way: str = "LShort",
        insample: bool = True,
        data_root: str = None,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.n_trans = n_trans
        self.cap = cap
        self.projection_names = [f"Stk-{i + 1}" for i in range(n_assets)] + [
            f"Trans-{i + 1}" for i in range(n_trans)
        ]

        if data_root is None:
            from utils.config import load_config as _load_config

            data_root = _load_config().data_root

        if "LShort" in static_way:
            trans_version = f"LShort_Stk{n_assets}"
        elif "Long" in static_way:
            trans_version = f"Long_Stk{n_assets}"
        else:
            raise ValueError(
                f"Unknown static_way={static_way!r}. Expected 'LShort' or 'Long'."
            )

        matrix_name = "TransMat_IS.npy" if insample else "TransMat_OOS.npy"
        mat_path = join(
            data_root,
            "Static_Port_Transform",
            trans_version,
            matrix_name,
        )
        if not os.path.isfile(mat_path):
            raise FileNotFoundError(
                f"Static portfolio transition matrix not found at:\n  {mat_path}\n"
                "Check data_root / static_way / n_assets in your config."
            )

        trans_np = np.load(mat_path)
        trans_t = torch.tensor(trans_np[:, :n_trans], dtype=torch.float32)
        self.register_buffer("trans_mat", trans_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``[B, n_assets + n_trans]`` differentiable PnL values."""
        batch_size, n_assets, _ = x.shape
        if n_assets != self.n_assets:
            raise ValueError(
                f"expected {self.n_assets} assets, got input shape {tuple(x.shape)}"
            )

        price0 = torch.ones(
            batch_size, n_assets, 1, device=x.device, dtype=x.dtype
        )
        prices = torch.cumsum(torch.cat([price0, x], dim=2), dim=2)
        pnl_stk = self.cap * (prices[:, :, -1] - prices[:, :, 0])

        port_prices = torch.einsum("bdt,dk->bkt", prices, self.trans_mat)
        pnl_port = self.cap * (port_prices[:, :, -1] - port_prices[:, :, 0])
        return torch.cat([pnl_stk, pnl_port], dim=1)


class SoftMRTFProjection(nn.Module):
    """Differentiable MR and TF PnL projections used by guided sampling.

    Hard trading signals are replaced by sigmoid positions, while the
    PnL bookkeeping follows ``utils.transform.MeanRev`` and ``TrendFollow``.
    """

    def __init__(
        self,
        n_assets: int,
        wh: int,
        cap: float,
        lr: float,
        sr: float,
        st_mr=None,
        lt_mr=None,
        st_tf=None,
        lt_tf=None,
        smooth_temp: float = 10.0,
        include_mr: bool = True,
        include_tf: bool = True,
    ) -> None:
        super().__init__()
        if not include_mr and not include_tf:
            raise ValueError("at least one of include_mr/include_tf must be enabled")
        if wh <= 0:
            raise ValueError("wh must be a positive integer")

        self.n_assets = n_assets
        self.wh = wh
        self.cap = cap
        self.lr = lr
        self.sr = sr
        self.smooth_temp = smooth_temp
        self.include_mr = include_mr
        self.include_tf = include_tf

        if include_mr:
            if st_mr is None or lt_mr is None:
                raise ValueError("st_mr and lt_mr are required when include_mr=True")
            self.register_buffer(
                "st_mr", torch.as_tensor(st_mr, dtype=torch.float32).view(1, n_assets, 1)
            )
            self.register_buffer(
                "lt_mr", torch.as_tensor(lt_mr, dtype=torch.float32).view(1, n_assets, 1)
            )

        if include_tf:
            if st_tf is None or lt_tf is None:
                raise ValueError("st_tf and lt_tf are required when include_tf=True")
            self.register_buffer(
                "st_tf", torch.as_tensor(st_tf, dtype=torch.float32).view(1, n_assets, 1)
            )
            self.register_buffer(
                "lt_tf", torch.as_tensor(lt_tf, dtype=torch.float32).view(1, n_assets, 1)
            )

    @property
    def projection_names(self) -> List[str]:
        names = []
        if self.include_mr:
            names.extend(f"MR-{index + 1}" for index in range(self.n_assets))
        if self.include_tf:
            names.extend(f"TF-{index + 1}" for index in range(self.n_assets))
        return names

    @staticmethod
    def _inc2price(x: torch.Tensor) -> torch.Tensor:
        price0 = torch.ones(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
        return torch.cumsum(torch.cat([price0, x], dim=2), dim=2)

    @staticmethod
    def _movingaverage(values: torch.Tensor, wh: int) -> torch.Tensor:
        moving_average = F.avg_pool1d(values.float(), kernel_size=wh, stride=1)
        output = values.clone()
        output[:, :, wh - 1:] = moving_average
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.n_assets:
            raise ValueError(
                f"expected [B, {self.n_assets}, T], got input shape {tuple(x.shape)}"
            )
        if self.include_tf and x.shape[2] + 1 < 2 * self.wh:
            raise ValueError("TF projection requires path length + 1 >= 2 * wh")

        prices = self._inc2price(x)
        price_diff = prices[:, :, 1:] - prices[:, :, :-1]
        pnl_parts = []

        if self.include_mr:
            initial_mean = prices[:, :, : self.wh + 1].mean(dim=2, keepdim=True)
            z_score = (prices - initial_mean) / 0.01
            short_position = -self.cap * self.sr * torch.sigmoid(
                self.smooth_temp * (z_score - self.st_mr)
            )
            long_position = self.cap * self.lr * torch.sigmoid(
                self.smooth_temp * (self.lt_mr - z_score)
            )
            pnl_parts.append(
                ((short_position + long_position)[:, :, :-1] * price_diff).sum(dim=2)
            )

        if self.include_tf:
            fast_mean = self._movingaverage(prices, self.wh)
            slow_mean = self._movingaverage(prices, 2 * self.wh)
            z_score = (fast_mean - slow_mean) / 0.01
            long_position = self.cap * self.lr * torch.sigmoid(
                self.smooth_temp * (z_score - self.lt_tf)
            )
            short_position = -self.cap * self.sr * torch.sigmoid(
                self.smooth_temp * (self.st_tf - z_score)
            )
            pnl_parts.append(
                ((long_position + short_position)[:, :, :-1] * price_diff).sum(dim=2)
            )

        return torch.cat(pnl_parts, dim=1)
