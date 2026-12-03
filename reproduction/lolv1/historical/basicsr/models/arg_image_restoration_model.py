# Copyright (c) 2026
# Adaptive Residual Geometry research extension for Multinex.

"""BasicSR training model with optional residual-geometry objectives."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from copy import deepcopy
from typing import Optional

import torch
from torch import Tensor
import torch.nn.functional as F

try:
    from torch.cuda.amp import autocast
except ImportError:  # pragma: no cover - compatibility with older PyTorch
    autocast = None

from basicsr.models.image_restoration_model import ImageCleanModel


def _geometry_total_variation(
    geometry: Tensor,
    image: Optional[Tensor] = None,
    edge_aware: bool = False,
    edge_scale: float = 10.0,
) -> Tensor:
    """TV regularizer, optionally weakened across image edges."""
    if geometry.shape[-2] <= 1 and geometry.shape[-1] <= 1:
        return geometry.new_zeros(())

    # Local geometry is intentionally predicted on a coarse grid.  Compute
    # edge-aware weights at the same native resolution; otherwise a full-size
    # input image cannot be broadcast against native geometry differences and
    # the regularizer would also depend on the arbitrary upsampling step.
    if edge_aware and image is not None and image.shape[-2:] != geometry.shape[-2:]:
        image = F.interpolate(
            image, size=geometry.shape[-2:], mode="bilinear", align_corners=False
        )

    loss = geometry.new_zeros(())
    terms = 0
    if geometry.shape[-1] > 1:
        dx = (geometry[..., :, 1:] - geometry[..., :, :-1]).abs()
        if edge_aware and image is not None:
            image_dx = (image[..., :, 1:] - image[..., :, :-1]).abs().mean(dim=1, keepdim=True)
            dx = dx * torch.exp(-edge_scale * image_dx)
        loss = loss + dx.mean()
        terms += 1
    if geometry.shape[-2] > 1:
        dy = (geometry[..., 1:, :] - geometry[..., :-1, :]).abs()
        if edge_aware and image is not None:
            image_dy = (image[..., 1:, :] - image[..., :-1, :]).abs().mean(dim=1, keepdim=True)
            dy = dy * torch.exp(-edge_scale * image_dy)
        loss = loss + dy.mean()
        terms += 1
    return loss / max(terms, 1)


class ARGImageCleanModel(ImageCleanModel):
    """ImageCleanModel extended with losses and diagnostics for ARG.

    The network is expected to support ``forward(x, return_aux=True)`` and to
    return a dictionary containing at least ``output`` and ``lambda_map``.

    Optional ``train.arg_loss`` keys:

    ``smoothness_weight``
        TV weight on the geometry field.
    ``edge_aware_smoothness`` / ``edge_scale``
        Preserve geometry transitions at strong input edges.
    ``oracle_weight`` / ``oracle_loss``
        Supervise a precomputed oracle map loaded by Dataset_PairedImageARG.
    ``domain_weight``
        Penalize invalid inverse-domain proposals.
    ``prior_weight`` / ``prior_lambda``
        Weakly keep geometry near a chosen coordinate.
    ``routing_entropy_weight``
        Minimize entropy for discrete routing when desired.
    ``routing_balance_weight``
        Discourage complete collapse to one discrete coordinate.
    """

    def __init__(self, opt):
        self.arg_loss_opt = deepcopy(opt.get("train", {}).get("arg_loss", {}))
        super().__init__(opt)

    def init_training_settings(self):
        super().init_training_settings()
        self.smoothness_weight = float(self.arg_loss_opt.get("smoothness_weight", 0.0))
        self.edge_aware_smoothness = bool(self.arg_loss_opt.get("edge_aware_smoothness", False))
        self.edge_scale = float(self.arg_loss_opt.get("edge_scale", 10.0))
        self.oracle_weight = float(self.arg_loss_opt.get("oracle_weight", 0.0))
        self.oracle_loss_type = str(self.arg_loss_opt.get("oracle_loss", "l1")).lower()
        self.domain_weight = float(self.arg_loss_opt.get("domain_weight", 0.0))
        self.prior_weight = float(self.arg_loss_opt.get("prior_weight", 0.0))
        self.prior_lambda = float(self.arg_loss_opt.get("prior_lambda", 1.0))
        self.routing_entropy_weight = float(self.arg_loss_opt.get("routing_entropy_weight", 0.0))
        self.routing_balance_weight = float(self.arg_loss_opt.get("routing_balance_weight", 0.0))
        self.grad_clip_norm = float(self.arg_loss_opt.get("grad_clip_norm", 0.01))

        if self.oracle_weight > 0 and self.mixing_flag:
            raise ValueError(
                "Oracle geometry supervision is incompatible with the original "
                "MixUp implementation because the precomputed oracle map would no "
                "longer match the mixed pair. Disable train.mixing_augs.mixup for "
                "oracle-guided runs."
            )

    def feed_train_data(self, data):
        super().feed_train_data(data)
        self.oracle_geometry = None
        if "oracle_geometry" in data:
            self.oracle_geometry = data["oracle_geometry"].to(self.device)

    def feed_data(self, data):
        super().feed_data(data)
        self.oracle_geometry = None
        if "oracle_geometry" in data:
            self.oracle_geometry = data["oracle_geometry"].to(self.device)

    def _oracle_loss(self, predicted: Tensor, oracle: Tensor) -> Tensor:
        if oracle.ndim == 3:
            oracle = oracle.unsqueeze(1)
        if oracle.shape[-2:] != predicted.shape[-2:]:
            oracle = F.interpolate(oracle, size=predicted.shape[-2:], mode="bilinear", align_corners=False)
        if oracle.shape[1] == 1 and predicted.shape[1] == 3:
            oracle = oracle.expand(-1, 3, -1, -1)

        valid = torch.isfinite(oracle) & (oracle >= 0.0)
        if not valid.any():
            return predicted.new_zeros(())
        if self.oracle_loss_type in {"smooth_l1", "huber"}:
            values = F.smooth_l1_loss(predicted, oracle, reduction="none")
        elif self.oracle_loss_type == "mse":
            values = F.mse_loss(predicted, oracle, reduction="none")
        elif self.oracle_loss_type == "l1":
            values = F.l1_loss(predicted, oracle, reduction="none")
        else:
            raise ValueError(f"Unsupported oracle_loss={self.oracle_loss_type!r}.")
        return values[valid].mean()

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()

        if self.use_amp:
            try:
                amp_context = torch.autocast(device_type=self.device.type, enabled=True)
            except (AttributeError, TypeError):  # pragma: no cover - older PyTorch
                if autocast is None:
                    raise RuntimeError("AMP was requested, but no autocast implementation is available.")
                amp_context = autocast(enabled=True)
        else:
            amp_context = nullcontext()

        with amp_context:
            aux = self.net_g(self.lq, return_aux=True)
            if not isinstance(aux, dict) or "output" not in aux or "lambda_map" not in aux:
                raise TypeError(
                    "ARGImageCleanModel requires an ARG network returning a dict "
                    "with 'output' and 'lambda_map' when return_aux=True."
                )

            self.output = aux["output"]
            self.geometry = aux["lambda_map"]
            self.geometry_native = aux.get("lambda_native", self.geometry)
            self.geometry_weights = aux.get("geometry_weights")
            self.geometry_weights_native = aux.get(
                "geometry_weights_native", self.geometry_weights
            )

            loss_dict = OrderedDict()
            l_reconstruction = self.cri_pix(self.output, self.gt)
            loss_dict["l_pix"] = l_reconstruction
            total_loss = l_reconstruction

            if self.smoothness_weight > 0:
                l_smooth = _geometry_total_variation(
                    self.geometry_native,
                    self.lq,
                    edge_aware=self.edge_aware_smoothness,
                    edge_scale=self.edge_scale,
                )
                loss_dict["l_geometry_smooth"] = l_smooth
                total_loss = total_loss + self.smoothness_weight * l_smooth

            if self.oracle_weight > 0:
                if self.oracle_geometry is None:
                    raise KeyError(
                        "train.arg_loss.oracle_weight > 0, but the batch does not "
                        "contain 'oracle_geometry'. Use Dataset_PairedImageARG and "
                        "set dataroot_geometry."
                    )
                l_oracle = self._oracle_loss(self.geometry, self.oracle_geometry)
                loss_dict["l_geometry_oracle"] = l_oracle
                total_loss = total_loss + self.oracle_weight * l_oracle

            if self.domain_weight > 0 and "domain_violation" in aux:
                l_domain = aux["domain_violation"].mean()
                loss_dict["l_geometry_domain"] = l_domain
                total_loss = total_loss + self.domain_weight * l_domain

            if self.prior_weight > 0:
                l_prior = (self.geometry - self.prior_lambda).square().mean()
                loss_dict["l_geometry_prior"] = l_prior
                total_loss = total_loss + self.prior_weight * l_prior

            if self.geometry_weights_native is not None:
                weights = self.geometry_weights_native.clamp_min(1e-8)
                if self.routing_entropy_weight > 0:
                    entropy = -(weights * weights.log()).sum(dim=1).mean()
                    loss_dict["l_routing_entropy"] = entropy
                    total_loss = total_loss + self.routing_entropy_weight * entropy
                if self.routing_balance_weight > 0:
                    usage = weights.mean(dim=(0, 2, 3))
                    target = torch.full_like(usage, 1.0 / usage.numel())
                    balance = (usage - target).square().mean()
                    loss_dict["l_routing_balance"] = balance
                    total_loss = total_loss + self.routing_balance_weight * balance

            loss_dict["l_total"] = total_loss

        self.amp_scaler.scale(total_loss).backward()
        self.amp_scaler.unscale_(self.optimizer_g)
        if self.opt["train"].get("use_grad_clip", False):
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
        self.amp_scaler.step(self.optimizer_g)
        self.amp_scaler.update()

        # Diagnostics are logged as tensors so distributed reduction remains valid.
        loss_dict["geometry_mean"] = self.geometry.detach().mean()
        loss_dict["geometry_std"] = self.geometry.detach().std(unbiased=False)
        loss_dict["geometry_min"] = self.geometry.detach().amin()
        loss_dict["geometry_max"] = self.geometry.detach().amax()
        loss_dict["geometry_native_std"] = self.geometry_native.detach().std(unbiased=False)
        if "domain_violation_rate" in aux:
            loss_dict["domain_violation_rate"] = aux["domain_violation_rate"].detach().mean()

        self.log_dict = self.reduce_loss_dict(loss_dict)
        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def nonpad_test(self, img=None):
        if img is None:
            img = self.lq
        network = self.net_g_ema if hasattr(self, "net_g_ema") else self.net_g
        network.eval()
        with torch.no_grad():
            aux = network(img, return_aux=True)
        self.output = aux["output"]
        self.geometry = aux["lambda_map"]
        self.geometry_native = aux.get("lambda_native", self.geometry)
        self.geometry_weights = aux.get("geometry_weights")
        self.geometry_weights_native = aux.get(
            "geometry_weights_native", self.geometry_weights
        )
        if not hasattr(self, "net_g_ema"):
            self.net_g.train()

    def pad_test(self, window_size):
        scale = self.opt.get("scale", 1)
        mod_pad_h, mod_pad_w = 0, 0
        _, _, height, width = self.lq.size()
        if height % window_size != 0:
            mod_pad_h = window_size - height % window_size
        if width % window_size != 0:
            mod_pad_w = window_size - width % window_size
        img = F.pad(self.lq, (0, mod_pad_w, 0, mod_pad_h), "reflect")
        self.nonpad_test(img)
        out_h, out_w = self.output.shape[-2:]
        self.output = self.output[..., : out_h - mod_pad_h * scale, : out_w - mod_pad_w * scale]
        self.geometry = self.geometry[..., :height, :width]
        if self.geometry_weights is not None:
            self.geometry_weights = self.geometry_weights[..., :height, :width]

    def get_current_visuals(self):
        visuals = super().get_current_visuals()
        if hasattr(self, "geometry"):
            visuals["geometry"] = self.geometry.detach().cpu()
        if getattr(self, "geometry_weights", None) is not None:
            visuals["geometry_weights"] = self.geometry_weights.detach().cpu()
        return visuals


__all__ = ["ARGImageCleanModel"]
