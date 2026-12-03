#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash scripts/reproduce_lolv1.sh {train|eval} {42|2027} DATASET_ROOT OUTPUT_DIR" >&2
}
if [[ $# != 4 ]]; then usage; exit 2; fi
mode=$1
seed=$2
dataset=$(realpath "$3")
output=$(realpath -m "$4")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
recipe="$repo/reproduction/lolv1"
python=${PYTHON:-python}
device=${DEVICE:-cuda:0}
case "$seed" in
  42) steps=100000; workers=8; threads=4; iteration=075000 ;;
  2027) steps=50000; workers=4; threads=2; iteration=050000 ;;
  *) usage; exit 2 ;;
esac
case "$mode" in train|eval) ;; *) usage; exit 2 ;; esac
mkdir -p "$(dirname "$output")"
mkdir "$output"
export PYTHONPATH="$recipe/historical${PYTHONPATH:+:$PYTHONPATH}"
test_input="$dataset/Test/input"
test_target="$dataset/Test/target"

evaluate() {
  local checkpoint=$1
  local destination=$2
  "$python" -m nano_tools.infer --checkpoint "$checkpoint" --lq "$test_input" \
    --gt "$test_target" --out "$destination/float" --device "$device"
  "$python" -m nano_tools.evaluate_real_models --input "$test_input" --gt "$test_target" \
    --prediction "PicoRet=$destination/float/enhanced" --out "$destination/png" --device "$device"
}

if [[ "$mode" == eval ]]; then
  evaluate "$repo/weights/reproduced/lolv1_seed${seed}_iter_${iteration}.pth" "$output"
  exit
fi

"$python" - "$recipe" "$dataset" "$seed" "$output" <<'PY'
from pathlib import Path
import sys

import yaml

recipe, dataset, seed, output = sys.argv[1:]
recipe = Path(recipe)
dataset = Path(dataset)
config = yaml.safe_load((recipe / "configs" / f"seed{seed}.yaml").read_text())
for split in ("train", "val"):
    config["datasets"][split].update(
        manifest=str(recipe / "splits" / f"{split}.csv"),
        dataroot_lq=str(dataset / "Train/input"),
        dataroot_gt=str(dataset / "Train/target"),
    )
config["final_test"].update(
    dataroot_lq=str(dataset / "Test/input"),
    dataroot_gt=str(dataset / "Test/target"),
)
Path(output, "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
"$python" -m nano_tools.train --opt "$output/config.yaml" --out "$output/training" \
  --device "$device" --workers "$workers" --threads "$threads" --steps "$steps"
evaluate "$output/training/best.pth" "$output"
if [[ "$seed" == 42 ]]; then
  evaluate "$output/training/iter_075000.pth" "$output/historical_75k"
fi
