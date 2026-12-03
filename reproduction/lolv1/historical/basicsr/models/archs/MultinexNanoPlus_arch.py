# Research extension of Multinex. Preserve the original LICENSE and NOTICE.
"""Ablation-first Nano upgrades and explicit repair of the residual base I.

Original MultinexNano_arch.py is deliberately unchanged.
"""
from __future__ import annotations

from copy import deepcopy
import warnings

import torch
from torch import Tensor, nn

from .MultinexNano_arch import MultinexNano
from .nano_plus_modules import (StableChrominanceExtractor, LowRankDepthwise,
    RepDepthwise, InputRepair, CoarseIlluminationContext)

NANO_ILLUM = dict(mean=False, rec709=True, vmax=True, lightness=True, ycgco=False, l2norm=True)
NANO_CHROMA = dict(yuv_uv=False, ycbcr_cbcr=True, opponent=False, chroma_rg=True, hsv_s=True)


class MultinexNanoPlus(MultinexNano):
    """Nano with independent budget, prior, exchange, output, and repair switches.

    prior_kernel: dense | rank1 | rank2 | rank7 | rep
    cross_mode: none | l2c | self_c | bidirectional
    fusion_mode: product | direct | hybrid
    repair_location: none | skip | priors | both | output

    'both': I_r=repair(I), priors=P(I_r), output=I_r+Delta(P(I_r)).
    'skip': priors=P(I), output=I_r+Delta(P(I)).
    'priors': priors=P(I_r), output=I+Delta(P(I_r)).
    'output': repair(I+Delta(P(I))); same 40 parameters, different location.

    No clipping of the final restoration during training. Input-domain repair
    is bounded to [0,1]. Intermediate outputs are returned only on request.
    """
    def __init__(self, base_channels=3, width_mult=1.0, target_params=None,
                 prior_kernel="dense", prior_eps=1e-6,
                 stable_rg=False, stable_s=False, tau_rg=0.003, tau_s=0.003,
                 learnable_thresholds=True, tau_min=1e-6, tau_max=0.1,
                 cross_mode="none", fusion_mode="product",
                 repair_location="none", repair_kind="highpass", repair_max_delta=0.05,
                 context_factor=0, context_hidden=4, **kwargs):
        if target_params is not None:
            raise ValueError("NanoPlus never silently shrinks width. Set target_params: null and measure actual parameters.")
        if prior_kernel not in {"dense", "rank1", "rank2", "rank7", "rep"}:
            raise ValueError(f"Unknown prior_kernel: {prior_kernel}")
        if cross_mode not in {"none", "l2c", "self_c", "bidirectional"}:
            raise ValueError(f"Unknown cross_mode: {cross_mode}")
        if fusion_mode not in {"product", "direct", "hybrid"}:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")
        if repair_location not in {"none", "skip", "priors", "both", "output"}:
            raise ValueError(f"Unknown repair_location: {repair_location}")
        if prior_eps <= 0:
            raise ValueError("prior_eps must be positive")
        defaults = dict(in_ch=3, out_ch=3, use_depthwise=True, per_illum_proj=False,
                        per_chroma_proj=False, reduction_ratio=3, act="ReLU",
                        illum_flags=NANO_ILLUM, chroma_flags=NANO_CHROMA,
                        luma_head_act=None, chroma_head_act=None,
                        retinex_residual=True, illum_mid=1, chroma_mid=1)
        defaults.update(kwargs)
        if defaults["in_ch"] != 3 or defaults["out_ch"] != 3:
            raise ValueError("NanoPlus currently supports RGB -> RGB only")
        actual_c = max(3, int(round(base_channels * width_mult)))
        if not 1 <= defaults["reduction_ratio"] <= actual_c:
            raise ValueError("reduction_ratio must produce at least one SE hidden channel")
        if repair_location in {"skip", "both"} and not defaults["retinex_residual"]:
            raise ValueError("Skip repair requires retinex_residual=True")
        super().__init__(base_channels=base_channels, width_mult=width_mult,
                         target_params=None, **defaults)
        self.prior_kernel = prior_kernel
        self.prior_eps = float(prior_eps)
        self.illum_extractor.eps = self.prior_eps
        self.chroma_extractor.eps = self.prior_eps
        if stable_rg or stable_s:
            self.chroma_extractor = StableChrominanceExtractor(
                defaults["chroma_flags"], prior_eps, stable_rg, stable_s,
                tau_rg, tau_s, learnable_thresholds, tau_min, tau_max)
        self.cross_mode, self.fusion_mode = cross_mode, fusion_mode
        self.repair_location = repair_location
        for name in ("illum_att", "chroma_att"):
            old = getattr(self, name)
            if prior_kernel.startswith("rank"):
                setattr(self, name, LowRankDepthwise(old.in_channels, int(prior_kernel[4:])))
            elif prior_kernel == "rep":
                module = RepDepthwise(old.in_channels)
                module.main.load_state_dict(old.state_dict())
                setattr(self, name, module)
        if cross_mode != "none":
            self.cross_proj = nn.Conv2d(self.C, self.C, 1)
            nn.init.zeros_(self.cross_proj.weight)
            nn.init.zeros_(self.cross_proj.bias)
        if cross_mode == "bidirectional":
            self.cross_back = nn.Conv2d(self.C, self.C, 1)
            nn.init.zeros_(self.cross_back.weight)
            nn.init.zeros_(self.cross_back.bias)
        if fusion_mode in {"direct", "hybrid"}:
            self.direct_head = nn.Conv2d(2 * self.C, 3, 1)
            nn.init.zeros_(self.direct_head.weight)
            nn.init.zeros_(self.direct_head.bias)
        if fusion_mode == "direct":
            # Not just disconnected parameters: remove unused product heads.
            self.head_luma = None
            self.head_chroma = None
        if repair_location != "none":
            self.input_repair = InputRepair(repair_max_delta, repair_kind)
        if context_factor:
            self.coarse_context = CoarseIlluminationContext(max(1, self.K_L), context_hidden, context_factor)

    def repair_image(self, image: Tensor, bound_input=True) -> dict:
        if not hasattr(self, "input_repair"):
            raise RuntimeError("This model has no repair module")
        return self.input_repair(image, bound_input=bound_input)

    def forward(self, x: Tensor, return_aux: bool = False, repair_override=None):
        if x.ndim != 4 or x.shape[1] != 3 or not x.is_floating_point():
            raise ValueError("Expected floating Bx3xHxW input, nominally [0,1]")
        loc = self.repair_location if repair_override is None else repair_override
        if loc not in {"none", "skip", "priors", "both", "output"}:
            raise ValueError(f"Unknown repair override {loc}")
        if loc != "none" and not hasattr(self, "input_repair"):
            raise ValueError("Cannot activate a repair module absent in this checkpoint")
        repaired = x
        repair_info = None
        if loc in {"skip", "priors", "both"}:
            repair_info = self.repair_image(x)
            repaired = repair_info["image"]
        prior_input = repaired if loc in {"priors", "both"} else x
        skip_input = repaired if loc in {"skip", "both"} else x
        L_stack = self.illum_extractor(prior_input)
        C_stack = self.chroma_extractor(prior_input)
        if L_stack.shape[1] == 0:
            L_stack = x.new_zeros(x.shape[0], 1, *x.shape[-2:])
        if C_stack.shape[1] == 0:
            C_stack = x.new_zeros(x.shape[0], 1, *x.shape[-2:])
        fL, fC = self.illum_stem(L_stack), self.chroma_stem(C_stack)
        if self.use_illum_attn:
            fL = fL * torch.sigmoid(self._att_project_to_C(self.illum_att(L_stack), self.illum_att_proj))
        if self.use_chroma_attn:
            fC = fC * torch.sigmoid(self._att_project_to_C(self.chroma_att(C_stack), self.chroma_att_proj))
        if self.cross_mode != "none":
            srcL, srcC = fL, fC
            fC = srcC + self.cross_proj(srcC if self.cross_mode == "self_c" else srcL)
            if self.cross_mode == "bidirectional":
                fL = srcL + self.cross_back(srcC)
        context_native = None
        if hasattr(self, "coarse_context"):
            context, context_native = self.coarse_context(L_stack)
            fL = fL * (1 + context)
        fL, fC = self.illum_mid_seq(fL), self.chroma_mid_seq(fC)
        if self.fusion_mode != "direct":
            dL = self._apply_head_act(self.head_luma(fL), self.luma_head_act)
            dC = self._apply_head_act(self.head_chroma(fC), self.chroma_head_act)
            product = dC * dL
        else:
            dL, dC = None, None
            product = torch.zeros_like(x)
        direct = self.direct_head(torch.cat((fL, fC), 1)) if hasattr(self, "direct_head") else None
        delta = product if direct is None else product + direct
        # Preserve original operation order for bitwise baseline compatibility.
        out = delta + skip_input if self.retinex_residual else delta
        output_before_repair = out
        if loc == "output":
            repair_info = self.repair_image(out, bound_input=False)
            out = repair_info["image"]
        if not return_aux:
            return out
        return dict(output=out, input=x, repaired_input=repaired, prior_input=prior_input,
                    skip_input=skip_input, product_delta=product,
                    direct_delta=torch.zeros_like(x) if direct is None else direct,
                    luma_delta=dL, chroma_delta=dC, features_luma=fL, features_chroma=fC,
                    output_before_repair=output_before_repair,
                    repair_delta=torch.zeros_like(x) if repair_info is None else repair_info["delta"],
                    repair_gate=x.new_zeros(x.shape[0], 1, *x.shape[-2:]) if repair_info is None else repair_info["gate"],
                    context_native=context_native)

    @torch.no_grad()
    def initialize_from_nano(self, state: dict, allow_partial_width=False) -> dict:
        """Load compatible original Nano weights; explicitly report SVD/shape skips.

        For a widened student, scratch training or distillation is recommended.
        No hidden tensor slicing/Net2Wider equivalence claim is made.
        """
        state = {k.removeprefix("module."): v for k, v in state.items()}
        own = self.state_dict()
        updates, report = {}, {"copied": [], "converted": {}, "shape_skipped": [], "source_unused": []}
        consumed = set()
        for name in ("illum_att", "chroma_att"):
            module = getattr(self, name)
            if f"{name}.weight" not in state:
                continue
            if isinstance(module, LowRankDepthwise):
                report["converted"][name] = module.load_dense(state[f"{name}.weight"], state.get(f"{name}.bias"))
                consumed.update({f"{name}.weight", f"{name}.bias"})
            elif isinstance(module, RepDepthwise):
                module.main.weight.copy_(state[f"{name}.weight"])
                module.main.bias.copy_(state[f"{name}.bias"])
                module.small.weight.zero_(); module.point.weight.zero_()
                report["converted"][name] = "exact zero-extra-branch reparameterization"
                consumed.update({f"{name}.weight", f"{name}.bias"})
        for k, v in state.items():
            if k in consumed:
                continue
            if k not in own:
                report["source_unused"].append(k)
            elif own[k].shape != v.shape:
                report["shape_skipped"].append(k)
            else:
                updates[k] = v
                report["copied"].append(k)
        if report["shape_skipped"] and not allow_partial_width:
            raise ValueError("Width/shape mismatch. Train widened variants from scratch, or explicitly set allow_partial_width=True. "
                             + str(report["shape_skipped"]))
        self.load_state_dict(updates, strict=False)
        report["new_keys_kept_at_initialization"] = sorted(set(own) - set(updates))
        return report

    def to_deploy(self, dense_lowrank=False):
        """Export reparameterized kernels. Dense lowrank export trades size for calls."""
        deployed = deepcopy(self).eval()
        for name in ("illum_att", "chroma_att"):
            m = getattr(deployed, name)
            if isinstance(m, RepDepthwise) or (dense_lowrank and isinstance(m, LowRankDepthwise)):
                setattr(deployed, name, m.to_dense())
        if self.prior_kernel == "rep" or dense_lowrank:
            deployed.prior_kernel = "dense"
        return deployed
