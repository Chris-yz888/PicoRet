# Copyright (c) 2026
# Adaptive Residual Geometry research extension for Multinex.
# The inherited Multinex code and weights remain under the repository license.

"""Adaptive Residual Geometry variants of Multinex and Multinex-Nano.

The original architectures are inherited without changing parameter names, so
an original Multinex checkpoint can initialize the trunk with ``strict=False``.
Only the final additive update is replaced by a configurable residual-coordinate
operator.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from .Multinex_arch import Multinex
from .MultinexNano_arch import MultinexNano
from .residual_geometry import ResidualGeometryLayer


class _AdaptiveResidualGeometryMixin:
    """Shared forward path for the two Multinex backbones."""

    def _init_residual_geometry(
        self,
        *,
        geometry_mode: str,
        geometry_lambda: float,
        geometry_lambda_min: float,
        geometry_lambda_max: float,
        geometry_lambda_init: float,
        geometry_lambda_choices: Sequence[float],
        geometry_channels: int,
        geometry_hidden_channels: int,
        geometry_pool_factor: int,
        geometry_temperature: float,
        geometry_hard_routing: bool,
        geometry_detach_features: bool,
        geometry_feature_source: str,
        geometry_eps: float,
        geometry_lambda_zero_tol: float,
        geometry_inverse_min_base: float,
        geometry_max_log_value: float,
        geometry_straight_through_clamp: bool,
        geometry_exact_additive_at_one: bool,
        geometry_output_clamp: bool,
        geometry_output_min: float,
        geometry_output_max: float,
    ) -> None:
        if not getattr(self, "retinex_residual", True):
            raise ValueError(
                "Adaptive Residual Geometry requires retinex_residual=true, "
                "because it replaces the final residual update rather than "
                "the Retinex delta predictor."
            )

        source = geometry_feature_source.lower().replace(" ", "")
        allowed = {
            "features",
            "features+input",
            "priors",
            "priors+input",
            "features+priors",
            "features+priors+input",
        }
        if source not in allowed:
            raise ValueError(
                f"Unsupported geometry_feature_source={geometry_feature_source!r}. "
                f"Choose one of {sorted(allowed)}."
            )
        self.geometry_feature_source = source

        feature_channels = 0
        if "features" in source:
            feature_channels += 2 * int(self.C)
        if "priors" in source:
            feature_channels += int(self.K_L + self.K_C)
        if "input" in source:
            feature_channels += 3

        self.geometry_layer = ResidualGeometryLayer(
            feature_channels=feature_channels,
            mode=geometry_mode,
            lambda_value=geometry_lambda,
            lambda_min=geometry_lambda_min,
            lambda_max=geometry_lambda_max,
            lambda_init=geometry_lambda_init,
            lambda_choices=geometry_lambda_choices,
            geometry_channels=geometry_channels,
            hidden_channels=geometry_hidden_channels,
            pool_factor=geometry_pool_factor,
            temperature=geometry_temperature,
            hard_routing=geometry_hard_routing,
            detach_features=geometry_detach_features,
            eps=geometry_eps,
            lambda_zero_tol=geometry_lambda_zero_tol,
            inverse_min_base=geometry_inverse_min_base,
            max_log_value=geometry_max_log_value,
            straight_through_clamp=geometry_straight_through_clamp,
            exact_additive_at_one=geometry_exact_additive_at_one,
            output_clamp=geometry_output_clamp,
            output_min=geometry_output_min,
            output_max=geometry_output_max,
        )

    def _forward_multinex_components(
        self, x: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return delta, branch features, heads and analytic prior stacks."""
        batch, _, height, width = x.shape

        l_stack = self.illum_extractor(x)
        if l_stack.shape[1] == 0:
            l_stack = x.new_zeros(batch, 1, height, width)
        c_stack = self.chroma_extractor(x)
        if c_stack.shape[1] == 0:
            c_stack = x.new_zeros(batch, 1, height, width)

        f_l = self.illum_stem(l_stack)
        f_c = self.chroma_stem(c_stack)

        # Full Multinex has pre blocks; Nano does not.  This keeps one shared
        # forward implementation without altering either original class.
        if hasattr(self, "illum_pre_seq"):
            f_l = self.illum_pre_seq(f_l)
        if hasattr(self, "chroma_pre_seq"):
            f_c = self.chroma_pre_seq(f_c)

        if self.use_illum_attn:
            l_att = self.illum_att(l_stack)
            l_mask = torch.sigmoid(self._att_project_to_C(l_att, self.illum_att_proj))
            f_l = f_l * l_mask
        f_l = self.illum_mid_seq(f_l)

        if self.use_chroma_attn:
            c_att = self.chroma_att(c_stack)
            c_mask = torch.sigmoid(self._att_project_to_C(c_att, self.chroma_att_proj))
            f_c = f_c * c_mask
        f_c = self.chroma_mid_seq(f_c)

        l_hat = self._apply_head_act(self.head_luma(f_l), self.luma_head_act)
        c_hat = self._apply_head_act(self.head_chroma(f_c), self.chroma_head_act)
        delta = c_hat * l_hat
        return delta, f_l, f_c, l_hat, c_hat, l_stack, c_stack

    def _geometry_features(
        self,
        x: Tensor,
        f_l: Tensor,
        f_c: Tensor,
        l_stack: Tensor,
        c_stack: Tensor,
    ) -> Tensor:
        parts = []
        source = self.geometry_feature_source
        if "features" in source:
            parts.extend([f_l, f_c])
        if "priors" in source:
            parts.extend([l_stack, c_stack])
        if "input" in source:
            parts.append(x)
        return torch.cat(parts, dim=1)

    def forward(self, x: Tensor, return_aux: bool = False):
        delta, f_l, f_c, l_hat, c_hat, l_stack, c_stack = self._forward_multinex_components(x)
        features = self._geometry_features(x, f_l, f_c, l_stack, c_stack)
        output, aux = self.geometry_layer(x, delta, features)

        if return_aux:
            aux.update(
                {
                    "output": output,
                    "delta": delta,
                    "luma_delta": l_hat,
                    "chroma_delta": c_hat,
                }
            )
            return aux
        return output

    def geometry_param_count(self) -> int:
        return sum(p.numel() for p in self.geometry_layer.parameters() if p.requires_grad)


class MultinexARG(_AdaptiveResidualGeometryMixin, Multinex):
    """Full Multinex with Adaptive Residual Geometry."""

    def __init__(
        self,
        geometry_mode: str = "predicted_local",
        geometry_lambda: float = 1.0,
        geometry_lambda_min: float = 0.0,
        geometry_lambda_max: float = 1.0,
        geometry_lambda_init: float = 0.95,
        geometry_lambda_choices: Sequence[float] = (0.0, 1.0),
        geometry_channels: int = 1,
        geometry_hidden_channels: int = 8,
        geometry_pool_factor: int = 8,
        geometry_temperature: float = 1.0,
        geometry_hard_routing: bool = False,
        geometry_detach_features: bool = False,
        geometry_feature_source: str = "features+input",
        geometry_eps: float = 1e-3,
        geometry_lambda_zero_tol: float = 1e-3,
        geometry_inverse_min_base: float = 1e-8,
        geometry_max_log_value: float = 20.0,
        geometry_straight_through_clamp: bool = True,
        geometry_exact_additive_at_one: bool = True,
        geometry_output_clamp: bool = False,
        geometry_output_min: float = 0.0,
        geometry_output_max: float = 1.0,
        **multinex_kwargs,
    ) -> None:
        Multinex.__init__(self, **multinex_kwargs)
        self._init_residual_geometry(
            geometry_mode=geometry_mode,
            geometry_lambda=geometry_lambda,
            geometry_lambda_min=geometry_lambda_min,
            geometry_lambda_max=geometry_lambda_max,
            geometry_lambda_init=geometry_lambda_init,
            geometry_lambda_choices=geometry_lambda_choices,
            geometry_channels=geometry_channels,
            geometry_hidden_channels=geometry_hidden_channels,
            geometry_pool_factor=geometry_pool_factor,
            geometry_temperature=geometry_temperature,
            geometry_hard_routing=geometry_hard_routing,
            geometry_detach_features=geometry_detach_features,
            geometry_feature_source=geometry_feature_source,
            geometry_eps=geometry_eps,
            geometry_lambda_zero_tol=geometry_lambda_zero_tol,
            geometry_inverse_min_base=geometry_inverse_min_base,
            geometry_max_log_value=geometry_max_log_value,
            geometry_straight_through_clamp=geometry_straight_through_clamp,
            geometry_exact_additive_at_one=geometry_exact_additive_at_one,
            geometry_output_clamp=geometry_output_clamp,
            geometry_output_min=geometry_output_min,
            geometry_output_max=geometry_output_max,
        )


class MultinexNanoARG(_AdaptiveResidualGeometryMixin, MultinexNano):
    """Multinex-Nano with Adaptive Residual Geometry."""

    def __init__(
        self,
        geometry_mode: str = "predicted_local",
        geometry_lambda: float = 1.0,
        geometry_lambda_min: float = 0.0,
        geometry_lambda_max: float = 1.0,
        geometry_lambda_init: float = 0.95,
        geometry_lambda_choices: Sequence[float] = (0.0, 1.0),
        geometry_channels: int = 1,
        geometry_hidden_channels: int = 4,
        geometry_pool_factor: int = 8,
        geometry_temperature: float = 1.0,
        geometry_hard_routing: bool = False,
        geometry_detach_features: bool = False,
        geometry_feature_source: str = "features+input",
        geometry_eps: float = 1e-3,
        geometry_lambda_zero_tol: float = 1e-3,
        geometry_inverse_min_base: float = 1e-8,
        geometry_max_log_value: float = 20.0,
        geometry_straight_through_clamp: bool = True,
        geometry_exact_additive_at_one: bool = True,
        geometry_output_clamp: bool = False,
        geometry_output_min: float = 0.0,
        geometry_output_max: float = 1.0,
        **multinex_kwargs,
    ) -> None:
        MultinexNano.__init__(self, **multinex_kwargs)
        self._init_residual_geometry(
            geometry_mode=geometry_mode,
            geometry_lambda=geometry_lambda,
            geometry_lambda_min=geometry_lambda_min,
            geometry_lambda_max=geometry_lambda_max,
            geometry_lambda_init=geometry_lambda_init,
            geometry_lambda_choices=geometry_lambda_choices,
            geometry_channels=geometry_channels,
            geometry_hidden_channels=geometry_hidden_channels,
            geometry_pool_factor=geometry_pool_factor,
            geometry_temperature=geometry_temperature,
            geometry_hard_routing=geometry_hard_routing,
            geometry_detach_features=geometry_detach_features,
            geometry_feature_source=geometry_feature_source,
            geometry_eps=geometry_eps,
            geometry_lambda_zero_tol=geometry_lambda_zero_tol,
            geometry_inverse_min_base=geometry_inverse_min_base,
            geometry_max_log_value=geometry_max_log_value,
            geometry_straight_through_clamp=geometry_straight_through_clamp,
            geometry_exact_additive_at_one=geometry_exact_additive_at_one,
            geometry_output_clamp=geometry_output_clamp,
            geometry_output_min=geometry_output_min,
            geometry_output_max=geometry_output_max,
        )


__all__ = ["MultinexARG", "MultinexNanoARG"]
