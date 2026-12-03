# Research extension. Original Multinex license/NOTICE remain applicable.
"""Small, independently testable operators for Multinex-Nano+.

No image-domain SVD, external denoiser, or learned noise labels are required.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .MultinexNano_arch import ChrominanceExtractor


def local_mean(x: Tensor, kernel: int = 3) -> Tensor:
    """Replicate boundaries. Unlike zero padding, constants remain constants."""
    if kernel < 1 or kernel % 2 != 1:
        raise ValueError("kernel must be a positive odd integer")
    if kernel == 1:
        return x
    p = kernel // 2
    return F.avg_pool2d(F.pad(x, (p, p, p, p), mode="replicate"), kernel, stride=1)


class BoundedScalar(nn.Module):
    """One scalar in (lower, upper), with explicit fixed/learned behavior."""
    def __init__(self, value: float, lower: float, upper: float, learnable: bool):
        super().__init__()
        if not lower < value < upper:
            raise ValueError(f"Expected {lower} < value={value} < {upper}")
        self.lower, self.upper, self.learnable = lower, upper, learnable
        if learnable:
            p = (value - lower) / (upper - lower)
            self.logit = nn.Parameter(torch.tensor(math.log(p / (1 - p))))
        else:
            self.register_buffer("fixed", torch.tensor(value))

    def forward(self) -> Tensor:
        if self.learnable:
            return self.lower + (self.upper - self.lower) * torch.sigmoid(self.logit)
        return self.fixed


class StableChrominanceExtractor(ChrominanceExtractor):
    """Shrink unreliable dark r/g and saturation priors without changing order.

    r=(R+tau/3)/(R+G+B+tau); s=(max-min)/(max+tau_s).
    tau is a regularization threshold, NOT an estimated/calibrated noise sigma.
    Setting stabilize_rg=False and stabilize_s=False allocates no new parameters.
    """
    def __init__(self, use_flags=None, eps=1e-6, stabilize_rg=True,
                 stabilize_s=True, tau_rg=0.003, tau_s=0.003,
                 learnable=True, tau_min=1e-6, tau_max=0.1):
        super().__init__(use_flags, eps)
        self.stabilize_rg = bool(stabilize_rg and self.use.get("chroma_rg", False))
        self.stabilize_s = bool(stabilize_s and self.use.get("hsv_s", False))
        if self.stabilize_rg:
            self.rg_threshold = BoundedScalar(tau_rg, tau_min, tau_max, learnable)
        if self.stabilize_s:
            self.s_threshold = BoundedScalar(tau_s, tau_min, tau_max, learnable)

    def forward(self, x: Tensor) -> Tensor:
        # Keep ratios in FP32 under autocast to avoid dark-value underflow.
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        if not self.stabilize_rg and not self.stabilize_s:
            return super().forward(work)
        r, g, b = work.split(1, dim=1)
        maps = []
        if self.use.get("yuv_uv", False):
            maps += [(work * self.yuv_U).sum(1, keepdim=True), (work * self.yuv_V).sum(1, keepdim=True)]
        if self.use.get("ycbcr_cbcr", False):
            maps += [(work * self.ycbcr_Cb).sum(1, keepdim=True), (work * self.ycbcr_Cr).sum(1, keepdim=True)]
        if self.use.get("opponent", False):
            maps += [(work * self.opp_O1).sum(1, keepdim=True), (work * self.opp_O2).sum(1, keepdim=True)]
        if self.use.get("chroma_rg", False):
            if self.stabilize_rg:
                tau = self.rg_threshold().to(work)
                den = (r + g + b + tau).clamp_min(self.eps)
                maps += [(r + tau / 3) / den, (g + tau / 3) / den]
            else:
                den = (r + g + b).clamp_min(self.eps)
                maps += [r / den, g / den]
        if self.use.get("hsv_s", False):
            mx, mn = work.amax(1, keepdim=True), work.amin(1, keepdim=True)
            den = (mx + self.s_threshold().to(work)).clamp_min(self.eps) if self.stabilize_s else mx.clamp_min(self.eps)
            maps.append((mx - mn) / den)
        return torch.cat(maps, dim=1) if maps else work.new_zeros(work.shape[0], 0, *work.shape[-2:])



class LowRankDepthwise(nn.Module):
    """Sum of r separable 7x1 -> 1x7 depthwise kernels, no middle bias/nonlinearity.

    Parameters: channels * (2 * kernel * rank + 1).
    Intermediate channel ordering is [channel0_rank0, channel0_rank1, ...].
    """
    def __init__(self, channels: int, rank: int = 2, kernel: int = 7):
        super().__init__()
        if not 1 <= rank <= kernel or kernel % 2 != 1:
            raise ValueError("1 <= rank <= odd kernel is required")
        self.channels, self.rank, self.kernel = channels, rank, kernel
        self.vertical = nn.Conv2d(channels, channels * rank, (kernel, 1),
                                  padding=(kernel // 2, 0), groups=channels, bias=False)
        self.horizontal = nn.Conv2d(channels * rank, channels * rank, (1, kernel),
                                    padding=(0, kernel // 2), groups=channels * rank,
                                    bias=False)
        self.bias = nn.Parameter(torch.zeros(channels))
        # Match approximately the effective dense-convolution initialization scale.
        with torch.no_grad():
            self.horizontal.weight.mul_(math.sqrt(3.0 / rank))

    def forward(self, x: Tensor) -> Tensor:
        z = self.horizontal(self.vertical(x))
        b, _, h, w = z.shape
        return z.reshape(b, self.channels, self.rank, h, w).sum(2) + self.bias[None, :, None, None]

    def dense_weight(self) -> Tensor:
        v = self.vertical.weight.reshape(self.channels, self.rank, self.kernel)
        h = self.horizontal.weight.reshape(self.channels, self.rank, self.kernel)
        return torch.einsum("cri,crj->cij", v, h).unsqueeze(1)

    @torch.no_grad()
    def load_dense(self, weight: Tensor, bias: Optional[Tensor] = None) -> dict:
        if tuple(weight.shape) != (self.channels, 1, self.kernel, self.kernel):
            raise ValueError(f"Dense kernel shape mismatch: {tuple(weight.shape)}")
        w = weight.detach().double().cpu()[:, 0]
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        root = s[:, :self.rank].clamp_min(0).sqrt()
        v = (u[:, :, :self.rank] * root[:, None]).transpose(1, 2)
        h = root[:, :, None] * vh[:, :self.rank]
        self.vertical.weight.copy_(v.reshape_as(self.vertical.weight))
        self.horizontal.weight.copy_(h.reshape_as(self.horizontal.weight))
        self.bias.copy_(torch.zeros_like(self.bias) if bias is None else bias)
        keep = s[:, :self.rank].square().sum(1) / s.square().sum(1).clamp_min(1e-30)
        return {"rank": self.rank, "mean_kernel_energy_retained": keep.mean().item(),
                "min_kernel_energy_retained": keep.min().item()}

    def to_dense(self) -> nn.Conv2d:
        conv = nn.Conv2d(self.channels, self.channels, self.kernel,
                         padding=self.kernel // 2, groups=self.channels, bias=True)
        conv = conv.to(device=self.bias.device, dtype=self.bias.dtype)
        with torch.no_grad():
            conv.weight.copy_(self.dense_weight())
            conv.bias.copy_(self.bias)
        return conv


class RepDepthwise(nn.Module):
    """Training-only linear 7x7 + 3x3 + 1x1 branches; exact dense export."""
    def __init__(self, channels: int, kernel: int = 7):
        super().__init__()
        if kernel != 7:
            raise ValueError("This implementation uses a 7x7 deployment kernel")
        self.main = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.small = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.point = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        nn.init.zeros_(self.small.weight)
        nn.init.zeros_(self.point.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.main(x) + self.small(x) + self.point(x)

    def to_dense(self) -> nn.Conv2d:
        conv = nn.Conv2d(self.main.in_channels, self.main.out_channels, 7,
                         padding=3, groups=self.main.groups).to(self.main.weight)
        with torch.no_grad():
            conv.weight.copy_(self.main.weight + F.pad(self.small.weight, (2, 2, 2, 2))
                              + F.pad(self.point.weight, (3, 3, 3, 3)))
            conv.bias.copy_(self.main.bias)
        return conv


class InputRepair(nn.Module):
    """40-parameter bounded residual repair, initialized to exact identity.

    kind='highpass' filters I - mean3(I), so constant images cannot be re-exposed.
    kind='free' uses I itself and is a same-parameter control, not the main model.
    There is no claim that its gate is a noise probability or its residual is noise.
    """
    def __init__(self, max_delta: float = 0.05, kind: str = "highpass"):
        super().__init__()
        if max_delta <= 0 or kind not in {"highpass", "free"}:
            raise ValueError("Invalid repair max_delta or kind")
        self.max_delta, self.kind = float(max_delta), kind
        self.depthwise = nn.Conv2d(3, 3, 3, padding=0, groups=3, bias=False)
        self.mix = nn.Conv2d(3, 3, 1, bias=False)
        self.gate = nn.Conv2d(3, 1, 1, bias=True)
        with torch.no_grad():
            self.depthwise.weight.zero_()
            self.depthwise.weight[:, 0, 1, 1] = 1
            self.mix.weight.zero_()
            self.gate.weight.zero_()
            self.gate.bias.fill_(-2.0)

    def forward(self, image: Tensor, bound_input: bool = True) -> dict:
        # Repair arithmetic is small; FP32 is intentional under AMP.
        with torch.autocast(device_type=image.device.type, enabled=False):
            x = image.float() if image.dtype in (torch.float16, torch.bfloat16) else image
            mean = local_mean(x)
            high = x - mean
            var = (local_mean(x.square()) - mean.square()).clamp_min(0)
            cues = torch.cat([x.mean(1, keepdim=True), high.abs().mean(1, keepdim=True),
                              var.mean(1, keepdim=True)], 1)
            gate = torch.sigmoid(self.gate(cues))
            signal = high if self.kind == "highpass" else x
            raw = self.mix(self.depthwise(F.pad(signal, (1, 1, 1, 1), mode="replicate")))
            proposal = self.max_delta * torch.tanh(gate * raw / self.max_delta)
            repaired = x + proposal
            if bound_input:
                repaired = repaired.clamp(0, 1)
            return {"image": repaired, "delta": repaired - x, "proposal": proposal,
                    "gate": gate, "highpass": high}


class CoarseIlluminationContext(nn.Module):
    """Predict a coarse gain, not another full-resolution restoration network."""
    def __init__(self, in_channels: int, hidden: int = 4, factor: int = 8):
        super().__init__()
        if hidden < 1 or factor < 1:
            raise ValueError("context hidden/factor must be positive")
        self.factor = factor
        self.net = nn.Sequential(nn.Conv2d(in_channels, hidden, 1), nn.ReLU(),
                                 nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                                 nn.ReLU(), nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, stack: Tensor) -> tuple[Tensor, Tensor]:
        h, w = stack.shape[-2:]
        pooled = F.adaptive_avg_pool2d(stack, (max(1, h // self.factor), max(1, w // self.factor)))
        native = torch.tanh(self.net(pooled))
        field = F.interpolate(native, size=(h, w), mode="bilinear", align_corners=False)
        return field, native
