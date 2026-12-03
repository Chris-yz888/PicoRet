"""Compare paired enhancement outputs with PSNR, SSIM, DeltaE00 and LPIPS."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw
import torch

from .common import metrics


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).to(device)


def image_index(directory: Path) -> dict[str, Path]:
    return {path.stem: path for path in sorted(directory.glob("*.png"))}


def make_grid(ids, inputs, predictions, targets, output):
    columns = [("Input", inputs), *predictions.items(), ("GT", targets)]
    width, label_height = 320, 24
    rows = []
    for image_id in ids:
        panels = []
        for label, files in columns:
            image = Image.open(files[image_id]).convert("RGB")
            height = round(image.height * width / image.width)
            image = image.resize((width, height), Image.Resampling.LANCZOS)
            panel = Image.new("RGB", (width, height + label_height), "white")
            panel.paste(image, (0, label_height))
            ImageDraw.Draw(panel).text((5, 5), label, fill="black")
            panels.append(panel)
        row_height = max(panel.height for panel in panels)
        row = Image.new("RGB", (width * len(panels), row_height + label_height), "white")
        ImageDraw.Draw(row).text((5, 5), f"{image_id}.png", fill="black")
        for index, panel in enumerate(panels):
            row.paste(panel, (index * width, label_height))
        rows.append(row)
    canvas = Image.new("RGB", (max(row.width for row in rows), sum(row.height for row in rows)), "white")
    top = 0
    for row in rows:
        canvas.paste(row, (0, top)); top += row.height
    canvas.save(output, quality=92)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--prediction", action="append", required=True,
                        help="NAME=/directory/with/pngs")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    inputs, targets = image_index(args.input), image_index(args.gt)
    predictions = {}
    for item in args.prediction:
        name, directory = item.split("=", 1)
        predictions[name] = image_index(Path(directory))
    ids = sorted(set(inputs) & set(targets))
    for name, files in predictions.items():
        missing = set(ids) - set(files)
        if missing:
            raise FileNotFoundError(f"{name} is missing {len(missing)} predictions")

    model = lpips.LPIPS(net="alex").to(device).eval()
    rows = []
    sums = {name: {key: 0.0 for key in ("psnr", "ssim", "delta_e00", "lpips_alex")}
            for name in ["Input", *predictions]}
    for image_id in ids:
        gt_np = read_rgb(targets[image_id]); gt = tensor(gt_np, device)
        candidates = {"Input": inputs[image_id], **{name: files[image_id] for name, files in predictions.items()}}
        row = {"id": image_id}
        for name, path in candidates.items():
            pred_np = read_rgb(path); pred = tensor(pred_np, device)
            values = metrics(pred, gt)
            with torch.no_grad():
                score = model(pred * 2 - 1, gt * 2 - 1).mean().item()
            values["lpips_alex"] = score
            for key in sums[name]:
                value = float(values[key]); sums[name][key] += value
                row[f"{name}_{key}"] = value
        rows.append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "per_image_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {name: {key: value / len(ids) for key, value in values.items()}
               for name, values in sums.items()}
    summary["images"] = len(ids)
    summary["lpips"] = "AlexNet, RGB mapped from [0,1] to [-1,1]; lower is better"
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    picks = [ids[round(i * (len(ids) - 1) / 5)] for i in range(6)]
    make_grid(picks, inputs, predictions, targets, args.out / "comparison_grid.jpg")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
