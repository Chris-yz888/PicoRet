# Copyright (c) 2026
# Adaptive Residual Geometry research extension for Multinex.
# Multinex itself remains subject to the repository's non-commercial license.

"""Residual-coordinate operators used by the ARG Multinex variants.

The central update is

    y_hat = phi_lambda^{-1}(phi_lambda(y) + delta),

where ``lambda`` can be fixed, globally learned, predicted per image, predicted
locally, or selected from a discrete set.  The generalized power coordinate is
implemented so that phi_lambda(0) = 0 and the endpoint lambda=1 is the ordinary
linear/additive residual coordinate.

This module intentionally has no dependency on BasicSR utilities so it can also
be reused by the standalone oracle-analysis scripts.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _inverse_sigmoid(value: float, eps: float = 1e-6) -> float:
    value = min(max(float(value), eps), 1.0 - eps)
    return math.log(value / (1.0 - value))


def _as_lambda_tensor(lambda_value: Tensor | float, reference: Tensor) -> Tensor:
    if torch.is_tensor(lambda_value):
        return lambda_value.to(device=reference.device, dtype=reference.dtype)
    return reference.new_tensor(float(lambda_value))


def generalized_power_transform(
    x: Tensor,
    lambda_value: Tensor | float,
    eps: float = 1e-3,
    lambda_zero_tol: float = 1e-3,
) -> Tensor:
    """Apply a numerically stable generalized power coordinate.

    We use

        phi_lambda(x) = ((x+eps)^lambda - eps^lambda) / lambda,

    with the continuous endpoint

        phi_0(x) = log((x+eps)/eps).

    The shifted form makes ``phi_lambda(0)=0`` for every lambda and yields
    ``phi_1(x)=x`` exactly up to floating-point precision.

    Args:
        x: Image-like tensor.  ARG assumes non-negative intensities.
        lambda_value: Scalar or broadcastable tensor in the intended range
            [0, 1].
        eps: Positive intensity offset.
        lambda_zero_tol: Values with absolute magnitude below this threshold
            use the analytic logarithmic endpoint.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}.")

    lam = _as_lambda_tensor(lambda_value, x)
    x_safe = torch.clamp_min(x, 0.0)
    log_eps = math.log(eps)
    log_ratio = torch.log((x_safe + eps) / eps)

    near_zero = lam.abs() <= lambda_zero_tol
    lam_safe = torch.where(near_zero, torch.ones_like(lam), lam)
    eps_pow = torch.exp(lam_safe * log_eps)
    regular = eps_pow * torch.expm1(lam_safe * log_ratio) / lam_safe

    # A second-order expansion around lambda=0 avoids cancellation while still
    # retaining a useful derivative with respect to a learned lambda.  A hard
    # log branch would make the geometry parameter locally unidentifiable once
    # it entered the numerical endpoint interval.
    series = (
        log_ratio
        + lam * (log_eps * log_ratio + 0.5 * log_ratio.square())
        + lam.square()
        * (
            0.5 * (log_eps**2) * log_ratio
            + 0.5 * log_eps * log_ratio.square()
            + log_ratio.pow(3) / 6.0
        )
    )
    return torch.where(near_zero, series, regular)


def generalized_power_inverse(
    z: Tensor,
    lambda_value: Tensor | float,
    eps: float = 1e-3,
    lambda_zero_tol: float = 1e-3,
    min_base: float = 1e-8,
    max_log_value: float = 20.0,
    straight_through_clamp: bool = True,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Invert :func:`generalized_power_transform` safely.

    For lambda > 0 the inverse requires

        eps^lambda + lambda * z > 0.

    Early in training an unconstrained residual can violate this condition.
    The forward pass therefore clamps the inverse base and exposes both the
    violation magnitude and rate so a training loss can penalize it.  With
    ``straight_through_clamp=True`` the clamp uses an identity backward pass.

    Returns:
        A tuple ``(x, diagnostics)``.  ``diagnostics`` contains
        ``domain_violation``, ``domain_violation_rate`` and ``inverse_base``.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}.")
    if min_base <= 0:
        raise ValueError(f"min_base must be positive, got {min_base}.")

    lam = _as_lambda_tensor(lambda_value, z)
    near_zero = lam.abs() <= lambda_zero_tol
    exact_zero = lam.abs() <= torch.finfo(z.dtype).eps

    log_eps = math.log(eps)
    # The true Box--Cox inverse-domain base is well-defined at lambda=0
    # (where it equals one), so diagnostics remain meaningful for a spatial
    # lambda field instead of being silently disabled in the endpoint band.
    actual_eps_pow = torch.exp(lam * log_eps)
    actual_base = actual_eps_pow + lam * z
    violation = F.relu(min_base - actual_base)

    # Regular expression for coordinates outside the series interval and as a
    # safe fallback if an extreme near-zero coordinate violates the domain.
    lam_safe = torch.where(exact_zero, torch.ones_like(lam), lam)
    eps_pow = torch.exp(lam_safe * log_eps)
    scaled = lam_safe * z / eps_pow
    min_scaled = min_base / eps_pow - 1.0
    scaled_clamped = torch.maximum(scaled, min_scaled)
    if straight_through_clamp:
        scaled_safe = scaled + (scaled_clamped - scaled).detach()
    else:
        scaled_safe = scaled_clamped
    regular_log = log_eps + torch.log1p(scaled_safe) / lam_safe

    # Second-order inverse expansion around lambda=0.  In addition to being
    # stable, unlike an exact torch.where(log-branch) it preserves gradients
    # with respect to lambda for learned continuous geometry fields.
    series_log = (
        log_eps
        + z
        + lam * (-log_eps * z - 0.5 * z.square())
        + lam.square()
        * (
            0.5 * (log_eps**2) * z
            + log_eps * z.square()
            + z.pow(3) / 3.0
        )
    )
    use_series = near_zero & (actual_base >= min_base)
    output_log = torch.where(use_series, series_log, regular_log)
    output_log = torch.clamp(output_log, -max_log_value, max_log_value)
    x = torch.exp(output_log) - eps

    diagnostics = {
        "domain_violation": violation,
        "domain_violation_rate": (actual_base < min_base).to(actual_base.dtype),
        "inverse_base": actual_base,
    }
    return x, diagnostics


def apply_residual_in_geometry(
    image: Tensor,
    residual: Tensor,
    lambda_value: Tensor | float,
    *,
    eps: float = 1e-3,
    lambda_zero_tol: float = 1e-3,
    min_base: float = 1e-8,
    max_log_value: float = 20.0,
    straight_through_clamp: bool = True,
    exact_additive_at_one: bool = True,
    additive_tol: float = 1e-8,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Apply a residual update in a fixed or spatially varying coordinate."""
    lam = _as_lambda_tensor(lambda_value, image)

    # This exact path is important for baseline compatibility and unit tests.
    if exact_additive_at_one and lam.numel() == 1 and abs(float(lam.detach().cpu()) - 1.0) <= additive_tol:
        zeros = torch.zeros_like(image)
        return image + residual, {
            "domain_violation": zeros,
            "domain_violation_rate": zeros,
            "inverse_base": torch.ones_like(image),
        }

    coordinate = generalized_power_transform(
        image,
        lam,
        eps=eps,
        lambda_zero_tol=lambda_zero_tol,
    )
    output, diagnostics = generalized_power_inverse(
        coordinate + residual,
        lam,
        eps=eps,
        lambda_zero_tol=lambda_zero_tol,
        min_base=min_base,
        max_log_value=max_log_value,
        straight_through_clamp=straight_through_clamp,
    )
    diagnostics["coordinate_input"] = coordinate
    return output, diagnostics


class _ContinuousGeometryHead(nn.Module):
    """Tiny head for per-image or local continuous geometry prediction."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        pool_factor: int,
        init_normalized: float,
        per_image: bool,
    ) -> None:
        super().__init__()
        hidden_channels = max(2, int(hidden_channels))
        self.pool_factor = max(1, int(pool_factor))
        self.per_image = bool(per_image)
        self.proj = nn.Conv2d(in_channels, hidden_channels, 1, bias=True)
        self.depthwise = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            3,
            padding=1,
            groups=hidden_channels,
            bias=True,
        )
        self.out = nn.Conv2d(hidden_channels, out_channels, 1, bias=True)
        self.act = nn.SiLU(inplace=True)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, _inverse_sigmoid(init_normalized))

    def forward(self, features: Tensor) -> Tensor:
        if self.per_image:
            features = F.adaptive_avg_pool2d(features, 1)
        elif self.pool_factor > 1:
            h, w = features.shape[-2:]
            out_h = max(1, math.ceil(h / self.pool_factor))
            out_w = max(1, math.ceil(w / self.pool_factor))
            features = F.adaptive_avg_pool2d(features, (out_h, out_w))
        x = self.act(self.proj(features))
        x = self.act(self.depthwise(x))
        return self.out(x)


class _DiscreteGeometryHead(nn.Module):
    """Tiny head that predicts logits over a finite coordinate set."""

    def __init__(
        self,
        in_channels: int,
        num_choices: int,
        hidden_channels: int,
        pool_factor: int,
        choices: Sequence[float],
        init_lambda: float,
        per_image: bool,
    ) -> None:
        super().__init__()
        hidden_channels = max(2, int(hidden_channels))
        self.pool_factor = max(1, int(pool_factor))
        self.per_image = bool(per_image)
        self.proj = nn.Conv2d(in_channels, hidden_channels, 1, bias=True)
        self.depthwise = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            3,
            padding=1,
            groups=hidden_channels,
            bias=True,
        )
        self.out = nn.Conv2d(hidden_channels, num_choices, 1, bias=True)
        self.act = nn.SiLU(inplace=True)
        nn.init.zeros_(self.out.weight)
        choice_tensor = torch.tensor([float(v) for v in choices])
        # Smoothly favor the closest initial expert without fully saturating.
        distances = (choice_tensor - float(init_lambda)).abs()
        biases = -4.0 * distances / max(float(distances.max()), 1e-6)
        with torch.no_grad():
            self.out.bias.copy_(biases)

    def forward(self, features: Tensor) -> Tensor:
        if self.per_image:
            features = F.adaptive_avg_pool2d(features, 1)
        elif self.pool_factor > 1:
            h, w = features.shape[-2:]
            out_h = max(1, math.ceil(h / self.pool_factor))
            out_w = max(1, math.ceil(w / self.pool_factor))
            features = F.adaptive_avg_pool2d(features, (out_h, out_w))
        x = self.act(self.proj(features))
        x = self.act(self.depthwise(x))
        return self.out(x)


class ResidualGeometryLayer(nn.Module):
    """Coordinate-selection layer for adaptive residual updates.

    Supported modes:

    ``fixed``
        A user-specified scalar lambda.
    ``learned_global``
        One learned scalar shared by every sample and position.
    ``predicted_image``
        One scalar predicted per input image.
    ``predicted_local``
        A low-resolution geometry field predicted from Multinex features and
        bilinearly upsampled to image resolution.
    ``discrete_image`` / ``discrete_local``
        Soft or straight-through-hard routing over ``lambda_choices``.  Each
        expert applies the *same residual* in a different coordinate, so this
        is a controlled Add/Mul/three-way baseline rather than a bank of neural
        experts.
    """

    CONTINUOUS_MODES = {"fixed", "learned_global", "predicted_image", "predicted_local"}
    DISCRETE_MODES = {"discrete_image", "discrete_local"}

    def __init__(
        self,
        feature_channels: int,
        mode: str = "predicted_local",
        lambda_value: float = 1.0,
        lambda_min: float = 0.0,
        lambda_max: float = 1.0,
        lambda_init: float = 0.95,
        lambda_choices: Sequence[float] = (0.0, 1.0),
        geometry_channels: int = 1,
        hidden_channels: int = 8,
        pool_factor: int = 8,
        temperature: float = 1.0,
        hard_routing: bool = False,
        detach_features: bool = False,
        eps: float = 1e-3,
        lambda_zero_tol: float = 1e-3,
        inverse_min_base: float = 1e-8,
        max_log_value: float = 20.0,
        straight_through_clamp: bool = True,
        exact_additive_at_one: bool = True,
        output_clamp: bool = False,
        output_min: float = 0.0,
        output_max: float = 1.0,
    ) -> None:
        super().__init__()
        mode = str(mode).lower()
        if mode not in self.CONTINUOUS_MODES | self.DISCRETE_MODES:
            raise ValueError(f"Unsupported geometry mode: {mode}.")
        if not lambda_min < lambda_max:
            raise ValueError("lambda_min must be smaller than lambda_max.")
        if geometry_channels not in (1, 3):
            raise ValueError("geometry_channels must be 1 or 3.")
        if mode in self.DISCRETE_MODES and geometry_channels != 1:
            raise ValueError("Discrete routing currently requires geometry_channels=1.")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")

        self.mode = mode
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.lambda_value = float(lambda_value)
        self.lambda_init = float(lambda_init)
        self.geometry_channels = int(geometry_channels)
        self.temperature = float(temperature)
        self.hard_routing = bool(hard_routing)
        self.detach_features = bool(detach_features)
        self.eps = float(eps)
        self.lambda_zero_tol = float(lambda_zero_tol)
        self.inverse_min_base = float(inverse_min_base)
        self.max_log_value = float(max_log_value)
        self.straight_through_clamp = bool(straight_through_clamp)
        self.exact_additive_at_one = bool(exact_additive_at_one)
        self.output_clamp = bool(output_clamp)
        self.output_min = float(output_min)
        self.output_max = float(output_max)

        self.register_buffer(
            "lambda_choices",
            torch.tensor([float(v) for v in lambda_choices], dtype=torch.float32),
            persistent=True,
        )
        if mode in self.DISCRETE_MODES and self.lambda_choices.numel() < 2:
            raise ValueError("Discrete routing requires at least two lambda choices.")

        init_normalized = (
            (self.lambda_init - self.lambda_min)
            / (self.lambda_max - self.lambda_min)
        )
        init_normalized = min(max(init_normalized, 1e-5), 1.0 - 1e-5)

        self.raw_global_lambda: Optional[nn.Parameter]
        self.geometry_head: Optional[nn.Module]
        self.raw_global_lambda = None
        self.geometry_head = None

        if mode == "learned_global":
            raw = torch.full(
                (1, self.geometry_channels, 1, 1),
                _inverse_sigmoid(init_normalized),
            )
            self.raw_global_lambda = nn.Parameter(raw)
        elif mode in {"predicted_image", "predicted_local"}:
            self.geometry_head = _ContinuousGeometryHead(
                in_channels=feature_channels,
                out_channels=self.geometry_channels,
                hidden_channels=hidden_channels,
                pool_factor=pool_factor,
                init_normalized=init_normalized,
                per_image=(mode == "predicted_image"),
            )
        elif mode in self.DISCRETE_MODES:
            self.geometry_head = _DiscreteGeometryHead(
                in_channels=feature_channels,
                num_choices=int(self.lambda_choices.numel()),
                hidden_channels=hidden_channels,
                pool_factor=pool_factor,
                choices=self.lambda_choices.tolist(),
                init_lambda=self.lambda_init,
                per_image=(mode == "discrete_image"),
            )

    def _continuous_lambda(
        self, image: Tensor, features: Tensor
    ) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        logits: Optional[Tensor] = None
        if self.mode == "fixed":
            native_lam = image.new_tensor(self.lambda_value).view(1, 1, 1, 1)
        elif self.mode == "learned_global":
            assert self.raw_global_lambda is not None
            logits = self.raw_global_lambda.to(dtype=image.dtype)
            native_lam = torch.sigmoid(logits)
            native_lam = self.lambda_min + (self.lambda_max - self.lambda_min) * native_lam
        else:
            assert self.geometry_head is not None
            logits = self.geometry_head(features)
            native_lam = torch.sigmoid(logits)
            native_lam = self.lambda_min + (self.lambda_max - self.lambda_min) * native_lam

        lam = native_lam
        if self.mode == "predicted_local" and lam.shape[-2:] != image.shape[-2:]:
            lam = F.interpolate(lam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return lam, logits, native_lam

    def _routing_weights(
        self, image: Tensor, features: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        assert self.geometry_head is not None
        logits = self.geometry_head(features)

        if self.hard_routing:
            if self.training:
                native_weights = F.gumbel_softmax(
                    logits, tau=self.temperature, hard=True, dim=1
                )
            else:
                index = logits.argmax(dim=1, keepdim=True)
                native_weights = torch.zeros_like(logits).scatter_(1, index, 1.0)
        else:
            native_weights = torch.softmax(logits / self.temperature, dim=1)

        weights = native_weights
        if self.mode == "discrete_local" and weights.shape[-2:] != image.shape[-2:]:
            interpolation = "nearest" if self.hard_routing else "bilinear"
            if interpolation == "nearest":
                weights = F.interpolate(weights, size=image.shape[-2:], mode=interpolation)
            else:
                weights = F.interpolate(
                    weights, size=image.shape[-2:], mode=interpolation, align_corners=False
                )
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return weights, logits, native_weights

    def forward(self, image: Tensor, residual: Tensor, features: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        if self.detach_features:
            features = features.detach()

        if self.mode in self.CONTINUOUS_MODES:
            lam, logits, native_lam = self._continuous_lambda(image, features)
            output, diagnostics = apply_residual_in_geometry(
                image,
                residual,
                lam,
                eps=self.eps,
                lambda_zero_tol=self.lambda_zero_tol,
                min_base=self.inverse_min_base,
                max_log_value=self.max_log_value,
                straight_through_clamp=self.straight_through_clamp,
                exact_additive_at_one=self.exact_additive_at_one,
            )
            aux: Dict[str, Tensor] = {
                "lambda_map": lam,
                "lambda_native": native_lam,
                "domain_violation": diagnostics["domain_violation"],
                "domain_violation_rate": diagnostics["domain_violation_rate"],
            }
            if logits is not None:
                aux["geometry_logits"] = logits
        else:
            weights, logits, native_weights = self._routing_weights(image, features)
            choices = self.lambda_choices.to(device=image.device, dtype=image.dtype)
            candidates = []
            violations = []
            violation_rates = []
            for choice in choices:
                candidate, diagnostics = apply_residual_in_geometry(
                    image,
                    residual,
                    choice,
                    eps=self.eps,
                    lambda_zero_tol=self.lambda_zero_tol,
                    min_base=self.inverse_min_base,
                    max_log_value=self.max_log_value,
                    straight_through_clamp=self.straight_through_clamp,
                    exact_additive_at_one=self.exact_additive_at_one,
                )
                candidates.append(candidate)
                violations.append(diagnostics["domain_violation"])
                violation_rates.append(diagnostics["domain_violation_rate"])

            candidate_stack = torch.stack(candidates, dim=1)  # B,K,C,H,W
            weight_stack = weights.unsqueeze(2)               # B,K,1,H,W
            output = (candidate_stack * weight_stack).sum(dim=1)
            choice_view = choices.view(1, -1, 1, 1)
            lam = (weights * choice_view).sum(dim=1, keepdim=True)
            native_lam = (native_weights * choice_view).sum(dim=1, keepdim=True)
            violation_stack = torch.stack(violations, dim=1)
            rate_stack = torch.stack(violation_rates, dim=1)
            aux = {
                "lambda_map": lam,
                "lambda_native": native_lam,
                "geometry_logits": logits,
                "geometry_weights": weights,
                "geometry_weights_native": native_weights,
                "domain_violation": (violation_stack * weight_stack).sum(dim=1),
                "domain_violation_rate": (rate_stack * weight_stack).sum(dim=1),
            }

        if self.output_clamp:
            output = output.clamp(self.output_min, self.output_max)
        aux["output"] = output
        aux["residual"] = residual
        return output, aux


__all__ = [
    "generalized_power_transform",
    "generalized_power_inverse",
    "apply_residual_in_geometry",
    "ResidualGeometryLayer",
]
