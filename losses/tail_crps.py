"""Differentiable left-tail distributional scoring loss for TailDiff.

The report is a soft alpha-quantile of the generated projections, and the
reported law is their soft left-tail truncation. Reference projections are
fixed observations. The implementation sums the projection losses.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.utils.checkpoint

_SIG_CLAMP = 30.0  # sigmoid argument clamp, avoids saturation NaNs in float32


# ---------------------------------------------------------------------------
# Soft statistics
# ---------------------------------------------------------------------------

def adaptive_scale(z: torch.Tensor, floor: float = 1e-8) -> torch.Tensor:
    """Robust per-row scale (1.4826 * MAD), always detached.

    Makes the smoothing parameters ``tau_tilde`` dimensionless: the effective
    inverse scale used inside the sigmoids is ``tau_tilde / s``.  Without this,
    a fixed tau silently means different things across projections whose PnL
    units differ by orders of magnitude.

    Args:
        z: ``[..., B]``
    Returns:
        ``[...]`` detached scale.
    """
    if z.dim() < 1 or z.shape[-1] == 0:
        raise ValueError("z must have a non-empty sample dimension")
    if not torch.isfinite(z).all():
        raise ValueError("z must contain only finite values")
    if not math.isfinite(float(floor)) or floor <= 0:
        raise ValueError("floor must be finite and positive")
    # Accumulate robust statistics in at least float32.  In fp16 the
    # production floor (1e-8) rounds to zero, which would make the effective
    # sigmoid inverse scale infinite and can erase the quantile Jacobian.
    stats_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    z_stats = z.to(stats_dtype)
    med = z_stats.median(dim=-1, keepdim=True).values
    s = 1.4826 * (z_stats - med).abs().median(dim=-1).values
    return s.clamp_min(float(floor)).detach()


def _soft_cdf(v: torch.Tensor, z: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Smoothed empirical CDF ``(1/B) sum_m sigma(tau (v - z_m))``.

    Args:
        v:   ``[...]``     evaluation point per row
        z:   ``[..., B]``  samples
        tau: ``[...]``     inverse smoothing scale per row
    Returns:
        ``[...]``
    """
    arg = tau.unsqueeze(-1) * (v.unsqueeze(-1) - z)
    return torch.sigmoid(arg.clamp(-_SIG_CLAMP, _SIG_CLAMP)).mean(-1)


def soft_quantile(
    z: torch.Tensor,
    alpha: float,
    tau_tilde: float = 20.0,
    n_iter: int = 30,
    margin: float = 12.0,
    scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable alpha-quantile of each row of ``z``.

    The *value* is the root of the smoothed CDF, found by bisection with no
    gradient.  The *gradient* comes from the implicit function theorem applied
    to ``Ftilde(vhat) = alpha``:

        d vhat / d z_m  =  sigma'(tau (vhat - z_m)) / sum_l sigma'(tau (vhat - z_l))

    These weights are non-negative and sum to one, so ``vhat`` is exactly
    translation-equivariant to first order; with the adaptive scale it is also
    scale-equivariant.  The value/gradient split is realised with a
    straight-through construction, so autograd sees the correct Jacobian while
    the forward value stays the accurate bisection root.

    Args:
        z:         ``[J, B]`` samples (gradient flows through this)
        alpha:     tail level in (0, 1)
        tau_tilde: dimensionless smoothing (higher = closer to hard quantile)
        n_iter:    bisection iterations; 30 shrinks the bracket by 2^-30
        margin:    bracket padding in units of 1/tau
        scale:     optional ``[J]`` override for the adaptive scale.  Supplying a
                   scale computed elsewhere (or frozen across reverse steps)
                   makes the reported Jacobian *exact* rather than
                   first-order: the internal MAD is a function of ``z``, and it
                   is deliberately detached, so finite differences that let the
                   scale move will not match the IFT weights on the few
                   coordinates that define the median/MAD.
    Returns:
        ``(vhat [J], w [J, B], s [J])`` -- quantile, IFT weights, adaptive scale.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0,1), got {alpha}")
    if not math.isfinite(float(tau_tilde)) or tau_tilde <= 0:
        raise ValueError("tau_tilde must be finite and positive")
    if not isinstance(n_iter, int) or n_iter <= 0:
        raise ValueError("n_iter must be a positive integer")
    if not math.isfinite(float(margin)) or margin <= 0:
        raise ValueError("margin must be finite and positive")
    if z.dim() < 2 or z.shape[-1] == 0:
        raise ValueError("z must be at least 2-D with a non-empty sample dimension")
    if not torch.isfinite(z).all():
        raise ValueError("z must contain only finite values")

    stats_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    z_stats = z.to(stats_dtype)
    if scale is None:
        s = adaptive_scale(z)
    else:
        s = torch.as_tensor(scale, device=z.device, dtype=stats_dtype)
        expected = z.shape[:-1]
        if s.shape != expected:
            raise ValueError(f"scale must have shape {expected}, got {tuple(s.shape)}")
        if not torch.isfinite(s).all() or (s <= 0).any():
            raise ValueError("scale must contain only finite positive values")
        s = s.detach()
    tau = tau_tilde / s                         # [J]

    with torch.no_grad():
        pad = margin * s / tau_tilde            # = margin / tau
        lo = z_stats.min(-1).values - pad
        hi = z_stats.max(-1).values + pad
        for _ in range(n_iter):
            # Halving before addition avoids an intermediate overflow when a
            # very wide finite bracket has endpoints of the same sign.
            mid = 0.5 * lo + 0.5 * hi
            F = _soft_cdf(mid, z_stats, tau)
            below = F < alpha
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        root = 0.5 * (lo + hi)                  # [J]
    if not torch.isfinite(root).all():
        raise ValueError("soft quantile bracket produced a non-finite root")

    sg = torch.sigmoid(
        (tau.unsqueeze(-1) * (root.unsqueeze(-1) - z_stats)).clamp(-_SIG_CLAMP, _SIG_CLAMP)
    )
    raw_w = sg * (1.0 - sg)                                      # sigma'
    weight_mass = raw_w.sum(-1, keepdim=True)
    # A fully saturated sigmoid has no usable implicit-function derivative.
    # Return zero weights rather than manufacturing a huge value from 0/0.
    valid_mass = torch.isfinite(weight_mass) & (weight_mass > torch.finfo(stats_dtype).tiny)
    w = torch.where(
        valid_mass,
        raw_w / weight_mass.clamp_min(torch.finfo(stats_dtype).tiny),
        torch.zeros_like(raw_w),
    ).detach()  # [J, B]

    st = (w * z_stats).sum(-1)                  # carries the IFT gradient
    vhat = root + st - st.detach()              # value = root, grad = w
    return vhat, w, s


def weighted_pairwise_abs(z: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
    """``sum_{m,l} pi_m pi_l |z_m - z_l|`` per row in ``O(B log B)``.

    Uses the sorted-prefix-sum identity
    ``sum_{m,l} p_m p_l |z_m - z_l| = 2 sum_m p_m [ z_m C_{m-1} - S_{m-1} ]``
    where ``C`` and ``S`` are exclusive cumulative sums of ``p`` and ``p*z``
    over the sorted order.

    Args:
        z:  ``[J, B]``
        pi: ``[J, B]`` non-negative weights (need not sum to 1)
    Returns:
        ``[J]``
    """
    zs, idx = torch.sort(z, dim=-1)
    ps = torch.gather(pi, -1, idx)
    cp = torch.cumsum(ps, -1)                   # inclusive C_m
    cz = torch.cumsum(ps * zs, -1)              # inclusive S_m
    excl_p = cp - ps                            # exclusive C_{m-1}
    excl_z = cz - ps * zs                       # exclusive S_{m-1}
    return 2.0 * (ps * (zs * excl_p - excl_z)).sum(-1)


# ---------------------------------------------------------------------------
# Tail-law CRPS loss
# ---------------------------------------------------------------------------

def tail_crps_loss_left(
    z: torch.Tensor,
    y: torch.Tensor,
    alpha: float,
    tau_q_tilde: float = 20.0,
    tau_t_tilde: float = 20.0,
    min_tail_eff: float = 8.0,
    grad_checkpoint: bool = False,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Left-tail TL–CRPS guidance loss, FLWW Theorem 31 form.

    Score, per reference observation ``y_i``::

        A(t)     = CRPS(G, t) - 2 t
        S(y_i)   = 1{y_i <= v} A(y_i) + (1{y_i > v} - (1 - alpha)) A(v)

    Args:
        z:            ``[J, B]`` generated projected values; gradient flows here.
        y:            ``[J, R]`` reference projected values; treated as constants.
        alpha:        left-tail level.
        tau_q_tilde:  dimensionless quantile smoothing.
        tau_t_tilde:  dimensionless truncation smoothing.
        min_tail_eff: guard floor on the effective tail count ``n_eff``; a
                      projection whose tail is too sparse contributes zero.
    Returns:
        ``(loss, diagnostics)``.  ``loss`` is a scalar on the autograd graph
        even when every projection is skipped by the guard.
    """
    if z.dim() != 2 or y.dim() != 2:
        raise ValueError(f"z and y must be 2-D [J,B]/[J,R], got {tuple(z.shape)}/{tuple(y.shape)}")
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"projection count mismatch: z has {z.shape[0]}, y has {y.shape[0]}")
    if z.shape[1] == 0 or y.shape[1] == 0:
        raise ValueError("z and y must have non-empty sample dimensions")
    if not z.is_floating_point() or not y.is_floating_point():
        raise ValueError("z and y must use a floating-point dtype")
    if not torch.isfinite(z).all() or not torch.isfinite(y).all():
        raise ValueError("z and y must contain only finite values")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0,1), got {alpha}")
    for name, value in (("tau_q_tilde", tau_q_tilde), ("tau_t_tilde", tau_t_tilde)):
        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name, value in (("min_tail_eff", min_tail_eff),):
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")

    J, B = z.shape
    vhat, w, s = soft_quantile(z, alpha, tau_q_tilde)
    # Reconstruct the unnormalised straight-through derivative used by the
    # implicit quantile Jacobian for diagnostics.
    z_stats = z.to(s.dtype)
    quantile_arg = (tau_q_tilde / s).unsqueeze(-1) * (
        vhat.detach().unsqueeze(-1) - z_stats
    )
    quantile_sigmoid = torch.sigmoid(
        quantile_arg.clamp(-_SIG_CLAMP, _SIG_CLAMP)
    )
    ift_derivative_mass = (
        quantile_sigmoid * (1.0 - quantile_sigmoid)
    ).sum(-1)
    quantile_sigmoid_clamp_rate = (
        quantile_arg.detach().abs() > _SIG_CLAMP
    ).to(z.dtype).mean(-1)

    tau_t = (tau_t_tilde / s).unsqueeze(-1)                  # [J,1]
    arg = tau_t * (vhat.unsqueeze(-1) - z)
    u = torch.sigmoid(arg.clamp(-_SIG_CLAMP, _SIG_CLAMP))   # [J,B]
    tail_sigmoid_clamp_rate = (
        arg.detach().abs() > _SIG_CLAMP
    ).to(z.dtype).mean(-1)
    n_eff = u.sum(-1)                                        # [J]
    pi = u / n_eff.clamp_min(1e-12).unsqueeze(-1)

    weight_sq_sum = (w ** 2).sum(-1)
    ess_w = torch.where(
        weight_sq_sum > 0,
        1.0 / weight_sq_sum.clamp_min(torch.finfo(weight_sq_sum.dtype).tiny),
        torch.zeros_like(weight_sq_sum),
    )
    max_w = w.max(-1).values

    tail_guard = max(float(min_tail_eff), 0.5 * alpha * B)
    tail_active = n_eff >= tail_guard                        # [J] bool
    active = tail_active

    pair = weighted_pairwise_abs(z, pi)                      # [J]
    half_disp = 0.5 * pair

    # -- A(vhat): the anchor evaluation point -------------------------------
    A_v = (pi * (z - vhat.unsqueeze(-1)).abs()).sum(-1) - half_disp - 2.0 * vhat

    # -- A(y_i) on tail reference points only -------------------------------
    # Non-tail entries are multiplied by 1{y_i <= v} = 0, so they contribute
    # neither value nor gradient. Restricting to the ~alpha*R tail columns keeps
    # the cross term at O(alpha*R*B) instead of materialising [J,R,B].
    v_hard = vhat.detach()                                   # [J]
    tail_mask = y <= v_hard.unsqueeze(-1)                    # [J,R] bool
    frac_above = (~tail_mask).to(z.dtype).mean(-1)            # [J]
    c_anchor = frac_above - (1.0 - alpha)                     # [J]

    def _tail_term(pi_j, z_j, hd_j, y_tail):
        # [n_j, B] cross term: the dominant allocation in this loop.
        cross = (pi_j.unsqueeze(0) * (z_j.unsqueeze(0) - y_tail.unsqueeze(-1)).abs()).sum(-1)
        return (cross - hd_j - 2.0 * y_tail).sum()

    tail_terms = []
    for j in range(J):
        idx = tail_mask[j].nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            tail_terms.append(z.new_zeros(()))
            continue
        y_tail = y[j, idx].detach()                          # [n_j]
        if grad_checkpoint:
            # Recompute the [n_j, B] cross term in the backward pass rather than
            # retaining one per projection, reducing peak memory use.
            tail_terms.append(torch.utils.checkpoint.checkpoint(
                _tail_term, pi[j], z[j], half_disp[j], y_tail, use_reentrant=False))
        else:
            tail_terms.append(_tail_term(pi[j], z[j], half_disp[j], y_tail))

    R = y.shape[-1]
    per_proj = torch.stack(tail_terms) / R                   # mean over all R
    per_proj = per_proj + c_anchor * A_v

    zero = torch.zeros_like(per_proj)
    per_proj = torch.where(active, per_proj, zero)
    loss = per_proj.sum()
    # Keep the graph alive even if every projection is guarded off.
    loss = loss + 0.0 * z.sum()

    with torch.no_grad():
        diag = {
            "vhat": v_hard,
            "anchor": c_anchor,
            "n_eff": n_eff.detach(),
            "ess_w": ess_w.detach(),
            "max_w": max_w.detach(),
            "ift_derivative_mass": ift_derivative_mass.detach(),
            "smoothing_scale": s.detach(),
            "quantile_sigmoid_clamp_rate": quantile_sigmoid_clamp_rate.detach(),
            "tail_sigmoid_clamp_rate": tail_sigmoid_clamp_rate.detach(),
            "tail_skipped_frac": (~tail_active).to(z.dtype).mean(),
            "skipped_frac": (~active).to(z.dtype).mean(),
            "tail_count": tail_mask.sum(-1),
        }
    return loss, diag
