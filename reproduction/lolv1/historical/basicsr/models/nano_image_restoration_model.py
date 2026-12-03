"""BasicSR adapter: real losses, output distillation and optional input repair.

Original ImageCleanModel is unchanged. EMA parameters are averaged and all
buffers (including BatchNorm running statistics and counters) are synchronized.
"""
from __future__ import annotations
from copy import deepcopy
from collections import OrderedDict
import os

import torch
import yaml

from basicsr.models.image_restoration_model import ImageCleanModel
from basicsr.models.archs import define_network
from basicsr.models import losses as loss_module
from basicsr.models.nano_objective import NanoObjective


def load_weights(path, key="params"):
    # Inference checkpoints created by this extension are weights_only compatible.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if key in checkpoint:
        state = checkpoint[key]
    elif "params" in checkpoint:
        state = checkpoint["params"]
    elif all(torch.is_tensor(v) for v in checkpoint.values()):
        state = checkpoint
    else:
        raise KeyError(f"Could not find {key!r} or params in {path}")
    return {k.removeprefix("module."): v for k,v in state.items()}


def build_teacher(opts, device):
    if not opts:
        return None
    if not opts.get("weights") or not os.path.isfile(opts["weights"]):
        raise FileNotFoundError("Teacher needs an existing checkpoint in train.teacher.weights")
    if "network_g" in opts:
        net_opt = deepcopy(opts["network_g"])
    else:
        with open(opts["config"], encoding="utf-8") as f:
            net_opt = yaml.safe_load(f)["network_g"]
    teacher = define_network(deepcopy(net_opt)).to(device)
    teacher.load_state_dict(load_weights(opts["weights"], opts.get("param_key", "params")), strict=True)
    return teacher.eval().requires_grad_(False)


class NanoImageCleanModel(ImageCleanModel):
    def __init__(self, opt):
        self.nano_loss_options = deepcopy(opt.get("train", {}).get("nano_loss", {}))
        self.network_options = deepcopy(opt["network_g"])
        self.freeze_trunk = bool(opt.get("train", {}).get("freeze_trunk", False))
        super().__init__(deepcopy(opt))

    def init_training_settings(self):
        self.net_g.train()
        train = self.opt["train"]
        bare = self.get_bare_model(self.net_g)
        if self.freeze_trunk:
            for name, p in bare.named_parameters():
                p.requires_grad_(name.startswith("input_repair."))
            if not any(p.requires_grad for p in bare.parameters()):
                raise ValueError("freeze_trunk requires an input_repair module")
            bare.eval()  # freeze all BN buffers as well
            bare.input_repair.train()
        self.ema_decay = float(train.get("ema_decay", 0))
        if not 0 <= self.ema_decay < 1:
            raise ValueError("ema_decay must lie in [0,1)")
        if self.ema_decay:
            self.net_g_ema = deepcopy(bare).to(self.device).eval().requires_grad_(False)
            pth = self.opt.get("path", {}).get("pretrain_network_g")
            if pth:
                payload = torch.load(pth, map_location="cpu", weights_only=True)
                if "params_ema" in payload:
                    self.net_g_ema.load_state_dict(payload["params_ema"], strict=True)
        loss_opt = deepcopy(train["pixel_opt"])
        loss_type = loss_opt.pop("type")
        self.cri_pix = getattr(loss_module, loss_type)(**loss_opt).to(self.device)
        self.objective = NanoObjective(self.cri_pix, self.nano_loss_options).to(self.device)
        self.teacher = build_teacher(train.get("teacher"), self.device)
        if self.nano_loss_options.get("distill_weight", 0) and self.teacher is None:
            raise ValueError("Distillation enabled but no teacher is configured")
        self.grad_clip_norm = float(train.get("grad_clip_norm", 0.01))
        self.setup_optimizers()
        self.setup_schedulers()

    @torch.no_grad()
    def model_ema(self, decay=.999):
        source = self.get_bare_model(self.net_g)
        src_params, src_buffers = dict(source.named_parameters()), dict(source.named_buffers())
        for name, p in self.net_g_ema.named_parameters():
            p.mul_(decay).add_(src_params[name], alpha=1-decay)
        # Explicit policy: copy current buffers. No averaging integer BN counters.
        for name, b in self.net_g_ema.named_buffers():
            b.copy_(src_buffers[name])

    def feed_train_data(self, data):
        if "clean_lq" in data and self.mixing_flag:
            raise ValueError("Disable MixUp when using paired clean_lq repair supervision")
        super().feed_train_data(data)
        self.clean_lq = data["clean_lq"].to(self.device) if "clean_lq" in data else None

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad(set_to_none=True)
        if self.freeze_trunk:
            self.get_bare_model(self.net_g).eval()
            self.get_bare_model(self.net_g).input_repair.train()
        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            if hasattr(self.get_bare_model(self.net_g), "repair_location"):
                aux = self.net_g(self.lq, return_aux=True)
            else:
                # Full Multinex teacher training uses the same runner, without fake losses.
                output = self.net_g(self.lq)
                aux = dict(output=output, product_delta=output-self.lq,
                           direct_delta=torch.zeros_like(output), repair_delta=torch.zeros_like(output),
                           repair_gate=torch.zeros_like(output[:, :1]))
            self.output = aux["output"]
            teacher_output = None
            if self.teacher is not None:
                with torch.no_grad():
                    teacher_output = self.teacher(self.lq)
            loss, logs = self.objective(self.net_g, aux, self.gt, teacher_output, self.clean_lq)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at iteration {current_iter}")
        self.amp_scaler.scale(loss).backward()
        self.amp_scaler.unscale_(self.optimizer_g)
        finite_gradients = all(p.grad is None or torch.isfinite(p.grad).all()
                               for p in self.net_g.parameters())
        if not finite_gradients and not self.use_amp:
            raise FloatingPointError(f"Non-finite gradient at iteration {current_iter}")
        if finite_gradients and self.opt["train"].get("use_grad_clip", True):
            norm = torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
            logs["grad_norm_before_clip"] = norm
        # With AMP, unscale_ has recorded overflow; GradScaler skips the unsafe
        # step and reduces its scale. Do not contaminate EMA on a skipped step.
        self.amp_scaler.step(self.optimizer_g)
        self.amp_scaler.update()
        logs["optimizer_step_skipped"] = loss.new_tensor(0.0 if finite_gradients else 1.0)
        logs["repair_abs_mean"] = aux["repair_delta"].detach().abs().mean()
        logs["repair_gate_mean"] = aux["repair_gate"].detach().mean()
        logs["enhancement_product_abs"] = aux["product_delta"].detach().abs().mean()
        logs["enhancement_direct_abs"] = aux["direct_delta"].detach().abs().mean()
        self.log_dict = self.reduce_loss_dict(OrderedDict((k, v.detach()) for k,v in logs.items()))
        if self.ema_decay and finite_gradients:
            self.model_ema(self.ema_decay)

    @torch.no_grad()
    def nonpad_test(self, img=None):
        if img is None: img = self.lq
        net = self.net_g_ema if hasattr(self, "net_g_ema") else self.net_g
        was_training = net.training
        net.eval()
        self.output = net(img)
        if was_training and not self.freeze_trunk:
            net.train()

    def pad_test(self, window_size):
        # Nano is fully convolutional and accepts odd/tiny dimensions directly.
        self.nonpad_test()
