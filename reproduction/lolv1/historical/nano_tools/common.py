from __future__ import annotations
from copy import deepcopy
import csv
import json
import math
import random
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import yaml
from Enhancement.utils import calculate_ssim as official_enhancement_ssim
from skimage.color import rgb2lab, deltaE_ciede2000

from basicsr.models.archs import define_network
from basicsr.models.nano_image_restoration_model import load_weights


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def choose_device(name="auto"):
    if name == "auto": name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def make_network(config):
    return define_network(deepcopy(config["network_g"] if "network_g" in config else config))


def checkpoint_network(path, device, config_path=None, param_key="params_ema"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if config_path:
        netopt = load_config(config_path)["network_g"]
    elif "network_g" in payload:
        netopt = payload["network_g"]
    else:
        raise ValueError("Checkpoint lacks network_g metadata; supply --opt")
    net = make_network(netopt)
    actual_key = param_key if param_key in payload else "params"
    state = load_weights(path, actual_key)
    net.load_state_dict(state, strict=True)
    return net.to(device).eval(), netopt, actual_key


def to_numpy(x):
    if x.ndim == 4:
        if x.shape[0] != 1: raise ValueError("Expected one image")
        x = x[0]
    return x.detach().float().cpu().permute(1, 2, 0).numpy()


def save_png(path, x, bit_depth=8):
    arr = to_numpy(x) if torch.is_tensor(x) else x
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 3 and arr.shape[-1] == 1: arr = arr[..., 0]
    scale = 65535 if bit_depth == 16 else 255
    encoded = np.rint(np.clip(arr, 0, 1) * scale).astype(np.uint16 if bit_depth == 16 else np.uint8)
    if encoded.ndim == 3: encoded = cv2.cvtColor(encoded, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), encoded): raise OSError(path)


def box_np(arr, k=3):
    return cv2.blur(arr, (k,k), borderType=cv2.BORDER_REPLICATE)


def metrics(pred, gt, lq=None):
    """RGB float [0,1], no GT-mean correction. PSNR numerical ceiling=120 dB."""
    p, g = np.clip(to_numpy(pred), 0, 1), to_numpy(gt)
    d = p.astype(np.float64)-g.astype(np.float64)
    mse = float(np.mean(d*d))
    result = {"psnr": -10*math.log10(max(mse, 1e-12)), "mse": mse,
              "mae": float(np.mean(np.abs(d))),
              "delta_e00": float(deltaE_ciede2000(rgb2lab(p), rgb2lab(g)).mean())}
    # Reuse the actual repository's Enhancement evaluator: 11x11 Gaussian,
    # sigma=1.5, valid support, per-RGB-channel mean. Tiny diagnostics return None.
    result["ssim"] = float(official_enhancement_ssim(p, g, border=0, gtmean=False)) if min(p.shape[:2]) >= 11 else None
    lum = g.mean(-1)
    var = np.maximum(box_np(lum*lum) - box_np(lum)**2, 0)
    high_error = d - box_np(d)
    flat = (var < 1e-4)
    if lq is not None:
        q = to_numpy(lq)
        flat &= q.mean(-1) < .1
        edges = [0, .02, .05, .1, .2, .5, 1.000001]
        brightness = q.mean(-1)
        for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            mask = (brightness >= lo) & (brightness < hi)
            result[f"bin{i}_count"] = int(mask.sum())
            result[f"bin{i}_mse"] = float((d[mask]**2).mean()) if mask.any() else None
    result["dark_flat_hf_mse"] = float((high_error[flat]**2).mean()) if flat.any() else None
    result["dark_flat_pixels"] = int(flat.sum())
    return result


def average_rows(rows):
    out = {}
    keys = sorted({k for row in rows for k,v in row.items() if isinstance(v, (int,float))})
    for k in keys:
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int,float)) and math.isfinite(r[k])]
        if vals: out[k] = float(np.mean(vals))
    return out


def write_csv(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        path.write_text("",encoding="utf-8");return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def write_json(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def atomic_torch_save(data, path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(data,tmp);tmp.replace(path)


def count_model(net, size=(256,256), device=None):
    """Only Conv2d/Linear MACs. Memory traffic/pointwise/pools are NOT counted."""
    total=[0];handles=[]
    def hook(m,args,out):
        if isinstance(m,torch.nn.Conv2d):
            total[0] += out.numel()*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1]
        elif isinstance(m,torch.nn.Linear): total[0] += out.numel()*m.in_features
    for m in net.modules():
        if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear)): handles.append(m.register_forward_hook(hook))
    was=net.training;net.eval()
    device=device or next(net.parameters()).device
    with torch.no_grad(): net(torch.zeros(1,3,*size,device=device))
    for h in handles: h.remove()
    net.train(was)
    return {"params":sum(p.numel() for p in net.parameters()),
            "conv_linear_macs":int(total[0]),"height":size[0],"width":size[1]}


def image_bootstrap(values, seed=100, repeats=2000):
    a=np.asarray(values,dtype=float)
    if not len(a): return None
    rng=np.random.default_rng(seed)
    samples=rng.choice(a,size=(repeats,len(a)),replace=True).mean(1)
    return [float(v) for v in np.quantile(samples,[.025,.975])]
