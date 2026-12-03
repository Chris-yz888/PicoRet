"""Disk paired RGB dataset with optional same-exposure clean-low target.

CSV manifests use columns id,lq,gt and optionally clean_lq,group. Paths are relative
respectively to dataroot_lq, dataroot_gt, dataroot_clean_lq. Never uses a normal-light
GT as the input-repair target. Supports deterministic (epoch,index) sampling.
"""
from __future__ import annotations
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}


def image_index(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    found = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            key = p.relative_to(root).with_suffix("").as_posix()
            if key in found:
                raise ValueError(f"Ambiguous paired-image key {key!r} in {root}")
            found[key] = p
    if not found:
        raise ValueError(f"No supported images in {root}")
    return found


def read_rgb(path) -> torch.Tensor:
    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.moveaxis(arr, 0, -1)
    else:
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise OSError(f"Failed to read {path}")
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, 2)
        elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB if arr.shape[-1] == 4 else cv2.COLOR_BGR2RGB)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 RGB in {path}, got {arr.shape}")
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    elif arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / 65535.0
    elif np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
    else:
        raise ValueError(f"Unsupported dtype {arr.dtype} in {path}")
    if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
        raise ValueError(f"Input images must be finite [0,1]; invalid file {path}")
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class Dataset_PairedImageNano(Dataset):
    def __init__(self, opt):
        self.opt = dict(opt)
        if opt.get("scale", 1) != 1 or opt.get("mean") is not None or opt.get("std") is not None:
            raise ValueError("Nano dataset requires scale=1 and unnormalized [0,1] RGB")
        if opt.get("io_backend", {}).get("type", "disk") != "disk":
            raise ValueError("Use disk images or CSV manifests for Dataset_PairedImageNano")
        self.lq_root, self.gt_root = Path(opt["dataroot_lq"]), Path(opt["dataroot_gt"])
        self.clean_root = Path(opt["dataroot_clean_lq"]) if opt.get("dataroot_clean_lq") else None
        manifest = opt.get("manifest")
        if manifest:
            if not Path(manifest).is_file():
                raise FileNotFoundError(f"Missing split manifest: {manifest}. Run nano_tools/make_splits.py first.")
            with open(manifest, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.paths = []
            for row in rows:
                item = dict(id=row.get("id") or Path(row["lq"]).with_suffix("").as_posix(),
                            lq=self.lq_root / row["lq"], gt=self.gt_root / row["gt"])
                if row.get("clean_lq"):
                    if self.clean_root is None:
                        raise ValueError("clean_lq column requires dataroot_clean_lq")
                    item["clean_lq"] = self.clean_root / row["clean_lq"]
                self.paths.append(item)
        else:
            lq, gt = image_index(self.lq_root), image_index(self.gt_root)
            clean = image_index(self.clean_root) if self.clean_root else None
            self.paths = []
            for key, path in lq.items():
                if key not in gt or (clean is not None and key not in clean):
                    raise FileNotFoundError(f"Missing corresponding gt/clean_lq for {key}")
                item = dict(id=key, lq=path, gt=gt[key])
                if clean is not None:
                    item["clean_lq"] = clean[key]
                self.paths.append(item)
        if not self.paths:
            raise ValueError("Empty paired dataset")
        for item in self.paths:
            key = Path(item["id"])
            if key.is_absolute() or ".." in key.parts:
                raise ValueError("Dataset ids must be safe relative paths")
        ids = [p["id"] for p in self.paths]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate ids in dataset manifest")
        for item in self.paths:
            for k in ("lq", "gt", "clean_lq"):
                if k in item and not item[k].is_file():
                    raise FileNotFoundError(item[k])
        flags = {"clean_lq" in p for p in self.paths}
        if len(flags) > 1:
            raise ValueError("clean_lq supervision must be present for all or none of the pairs")
        self.training = opt.get("phase", "train") == "train"
        self.crop = int(opt.get("gt_size", 256))
        self.augment = bool(opt.get("geometric_augs", True))
        self.seed = int(opt.get("seed", 100))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # Standalone runner supplies epoch for exact transform replay on resume.
        if isinstance(index, (tuple, list)):
            epoch, index = index
            rng = random.Random(self.seed + 1000003 * int(epoch) + 9176 * int(index))
        else:
            rng = random
        item = self.paths[index]
        images = {k: read_rgb(item[k]) for k in ("lq", "gt", "clean_lq") if k in item}
        if len({tuple(x.shape) for x in images.values()}) != 1:
            raise ValueError(f"Pair spatial mismatch in {item['id']}")
        if self.training:
            h, w = images["lq"].shape[-2:]
            ph, pw = max(0, self.crop-h), max(0, self.crop-w)
            if ph or pw:
                # Constant-safe padding handles one-pixel dimensions too.
                images = {k: F.pad(v, (0, pw, 0, ph), mode="replicate") for k,v in images.items()}
            h, w = images["lq"].shape[-2:]
            top, left = rng.randint(0, h-self.crop), rng.randint(0, w-self.crop)
            images = {k: v[:, top:top+self.crop, left:left+self.crop] for k,v in images.items()}
            if self.augment:
                flipx, flipy, transpose = rng.random() < .5, rng.random() < .5, rng.random() < .5
                for k, v in images.items():
                    if flipx: v = v.flip(-1)
                    if flipy: v = v.flip(-2)
                    if transpose: v = v.transpose(-1,-2)
                    images[k] = v.contiguous()
        images.update(id=item["id"], lq_path=str(item["lq"]), gt_path=str(item["gt"]))
        return images
