# Research extension of Multinex. Preserve the original LICENSE and NOTICE.
"""No-handcrafted-prior ablation for Multinex-NanoPlus.

Both branches consume the input RGB tensor directly.  All downstream D3
choices remain available, so this isolates the value of the nine analytic
illumination/chrominance maps without changing the released D3 class.
"""
from __future__ import annotations

from torch import Tensor, nn

from .MultinexNanoPlus_arch import MultinexNanoPlus
from .nano_plus_modules import CoarseIlluminationContext, LowRankDepthwise, RepDepthwise


class _RGBIdentity(nn.Module):
    def forward(self, image: Tensor) -> Tensor:
        return image


class MultinexNanoPlusNoPriorRGB(MultinexNanoPlus):
    """D3-compatible ablation that replaces both analytic stacks with RGB.

    This intentionally changes K_L/K_C from 4/5 to 3/3.  The resulting
    parameter count is reported rather than hidden by width compensation.
    """

    def __init__(self, context_factor=0, context_hidden=4, **kwargs):
        super().__init__(context_factor=context_factor,
                         context_hidden=context_hidden, **kwargs)

        self.illum_extractor = _RGBIdentity()
        self.chroma_extractor = _RGBIdentity()
        self.K_L = 3
        self.K_C = 3

        self.illum_stem = nn.Conv2d(3, self.C, 1, bias=True)
        self.chroma_stem = nn.Conv2d(3, self.C, 1, bias=True)
        self.illum_att = self._make_rgb_attention()
        self.chroma_att = self._make_rgb_attention()
        self.illum_att_proj = self._make_rgb_projection(self.per_illum_proj)
        self.chroma_att_proj = self._make_rgb_projection(self.per_chroma_proj)

        if context_factor:
            self.coarse_context = CoarseIlluminationContext(
                3, context_hidden, context_factor)

    def _make_rgb_attention(self) -> nn.Module:
        if self.prior_kernel.startswith("rank"):
            return LowRankDepthwise(3, int(self.prior_kernel[4:]))
        if self.prior_kernel == "rep":
            return RepDepthwise(3)
        return nn.Conv2d(3, 3, 7, padding=3, groups=3, bias=True)

    def _make_rgb_projection(self, per_channel: bool) -> nn.Module:
        if per_channel:
            return nn.ModuleList([
                nn.Conv2d(1, self.C, 1, bias=True) for _ in range(3)
            ])
        return nn.Conv2d(3, self.C, 1, bias=True)
