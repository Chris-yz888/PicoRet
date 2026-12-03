"""Losses shared by BasicSR and the standalone Nano+ runner.

Repair supervision is optional. Real LOL normal-light targets do not supervise
clean-low intermediates. Synthetic repair targets are labeled synthetic proxies.
"""
from __future__ import annotations
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as F
from basicsr.models.archs.nano_plus_modules import local_mean


def synthetic_low_pair(gt, opts):
    """Image-domain synthetic regularizer, NOT a calibrated RAW sensor model."""
    b = gt.shape[0]
    emin, emax = opts.get("exposure_range", [0.05, 0.6])
    if not 0 < emin <= emax <= 1:
        raise ValueError("Expected 0 < exposure_min <= exposure_max <= 1")
    exposure = torch.empty(b, 1, 1, 1, device=gt.device).uniform_(emin, emax)
    clean = gt.detach().clamp(0, 1) * exposure
    read_max, shot_max = float(opts.get("read_std_max", .02)), float(opts.get("shot_variance_max", .002))
    if min(read_max, shot_max) < 0:
        raise ValueError("Noise scales cannot be negative")
    read = torch.rand_like(exposure) * read_max
    shot = torch.rand_like(exposure) * shot_max
    noise = torch.randn_like(clean) * (read.square() + shot * clean).clamp_min(0).sqrt()
    return (clean + noise).clamp(0, 1), clean


def multiscale_distillation(student, teacher, scales):
    total = student.new_zeros(())
    if not scales:
        raise ValueError("Distillation scales cannot be empty")
    for scale in scales:
        if int(scale) < 1:
            raise ValueError("Distillation scales must be positive integers")
        size = (max(1, student.shape[-2]//int(scale)), max(1, student.shape[-1]//int(scale)))
        s = F.adaptive_avg_pool2d(student, size)
        t = F.adaptive_avg_pool2d(teacher, size)
        total = total + F.l1_loss(s, t)
    return total / len(scales)


class NanoObjective(nn.Module):
    def __init__(self, reconstruction: nn.Module, opts=None):
        super().__init__()
        self.reconstruction = reconstruction
        self.opts = dict(opts or {})
        for k in ("distill_weight", "repair_supervision_weight", "repair_lowfreq_weight", "repair_size_weight"):
            if float(self.opts.get(k, 0)) < 0:
                raise ValueError(f"{k} must be nonnegative")

    def forward(self, model, aux, gt, teacher_output=None, clean_lq=None):
        logs = OrderedDict()
        loss = self.reconstruction(aux["output"], gt)
        logs["l_reconstruction"] = loss
        components = getattr(self.reconstruction, "last_components", None)
        if components:
            logs.update(components)
        dw = float(self.opts.get("distill_weight", 0))
        if dw:
            if teacher_output is None:
                raise ValueError("distill_weight > 0 requires a frozen teacher checkpoint")
            kd = multiscale_distillation(aux["output"], teacher_output.detach(), self.opts.get("distill_scales", [2, 4, 8]))
            logs["l_distill"] = kd
            loss = loss + dw * kd
        rw = float(self.opts.get("repair_supervision_weight", 0))
        if rw:
            bare = model.module if hasattr(model, "module") else model
            if not hasattr(bare, "input_repair"):
                raise ValueError("Repair supervision requested without a repair module")
            source = self.opts.get("repair_supervision", "synthetic")
            if source == "synthetic":
                syn_opts = dict(self.opts.get("synthetic", {}))
                if bare.repair_location == "output":
                    syn_opts["exposure_range"] = [1.0, 1.0]
                noisy, clean = synthetic_low_pair(gt, syn_opts)
                # Calling the same trainable repair module. DDP gradients are
                # collected with the full graph; recommended standalone is single device.
                repaired = bare.repair_image(noisy)["image"]
            elif source == "paired_clean_low":
                if clean_lq is None:
                    raise ValueError("paired_clean_low requires actual same-exposure clean_lq, NOT normal-light gt")
                if bare.repair_location == "output":
                    raise ValueError("Input clean_lq cannot supervise an output-domain repair branch")
                repaired, clean = aux["repaired_input"], clean_lq
            else:
                raise ValueError(f"Unknown repair_supervision: {source}")
            repair_loss = F.l1_loss(repaired, clean)
            logs["l_repair_supervised"] = repair_loss
            loss = loss + rw * repair_loss
        lw = float(self.opts.get("repair_lowfreq_weight", 0))
        sw = float(self.opts.get("repair_size_weight", 0))
        if lw:
            l_low = local_mean(aux["repair_delta"], 9).abs().mean()
            logs["l_repair_lowfreq"] = l_low
            loss = loss + lw * l_low
        if sw:
            l_size = aux["repair_delta"].abs().mean()
            logs["l_repair_size"] = l_size
            loss = loss + sw * l_size
        logs["l_total"] = loss
        return loss, logs
