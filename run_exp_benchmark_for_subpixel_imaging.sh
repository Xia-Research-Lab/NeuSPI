#!/bin/bash
set -euo pipefail

# Check if data path is provided
if [ "$#" -lt 1 ]; then
    echo "Usage: ./run_reconstruction_benchmark.sh <data_folder_name> [config.yml]"
    echo "Example: ./run_reconstruction_benchmark.sh 20260109_174548 config.yml"
    exit 1
fi

DATA_PATH=$1
CONFIG_ARG=()
if [ "$#" -ge 2 ]; then
    CONFIG_ARG=(--config "$2")
fi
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

echo -e "\n Running Native NeuSPI..."
"$PYTHON_BIN" reconstruction/test_exp_nstm_decoupled.py --data "$DATA_PATH" --scale 1 --subset 1.0 "${CONFIG_ARG[@]}"

echo -e "\n Running X2 NeuSPI..."
"$PYTHON_BIN" reconstruction/test_exp_nstm_decoupled.py --data "$DATA_PATH" --scale 2 --subset 1.0 "${CONFIG_ARG[@]}"

echo -e "\n Running X4 NeuSPI..."
"$PYTHON_BIN" reconstruction/test_exp_nstm_decoupled.py --data "$DATA_PATH" --scale 4 --subset 1.0 "${CONFIG_ARG[@]}"

echo -e "\n=========================================================="
echo "Benchmark Complete for $DATA_PATH"
echo "Results are stored in results/$DATA_PATH/"
echo "=========================================================="
