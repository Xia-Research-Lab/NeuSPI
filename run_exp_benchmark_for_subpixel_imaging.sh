#!/bin/bash
set -euo pipefail

# Check if data path is provided
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <data_folder_name> [config.yml [scale ...]]"
    echo "Example: $0 20260109_174548 config.yml 2"
    exit 1
fi

DATA_PATH=$1
CONFIG_ARG=()
if [ "$#" -ge 2 ]; then
    CONFIG_ARG=(--config "$2")
fi

SCALES=("${@:3}")
if [ "${#SCALES[@]}" -eq 0 ]; then
    SCALES=(1 2 4)
fi
for scale in "${SCALES[@]}"; do
    case "$scale" in
        1|2|4) ;;
        *) echo "Unsupported scale '$scale'. Choose 1, 2, or 4." >&2; exit 2 ;;
    esac
done

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && command -v python.exe >/dev/null 2>&1; then
    PYTHON_BIN="python.exe"
fi

echo "=========================================================="
echo "Starting Reconstruction Benchmark for: $DATA_PATH"
echo "=========================================================="
export CUDA_VISIBLE_DEVICES=0
export TORCH_COMPILE_DISABLE=1
export KMP_DUPLICATE_LIB_OK=1

for scale in "${SCALES[@]}"; do
    echo -e "\n Running X${scale} NeuSPI..."
    "$PYTHON_BIN" reconstruction/test_exp_nstm_decoupled.py --data "$DATA_PATH" --scale "$scale" --subset 1.0 "${CONFIG_ARG[@]}"
done

echo -e "\n=========================================================="
echo "Benchmark Complete for $DATA_PATH"
echo "Results are stored in results/$DATA_PATH/"
echo "=========================================================="
