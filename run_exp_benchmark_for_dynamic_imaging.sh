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

# # 1. TVAL3 Static
# echo -e "\n[1/5] Running TVAL3 Static..."
# "$PYTHON_BIN" reconstruction/test_exp_TVAL_static.py --data "$DATA_PATH" --subset 1.0 "${CONFIG_ARG[@]}"

# 2. TVAL3 Sliding Window (Sweeps 0.1 to 0.5)
echo -e "\n[2/5] Running TVAL3 Sliding Window Sweep..."
"$PYTHON_BIN" reconstruction/test_exp_TVAL_sliding.py --data "$DATA_PATH" --windows 0.1 0.2 0.3 --subset 1.0 "${CONFIG_ARG[@]}"

# 3. NSTM Standard
echo -e "\n[3/5] Running NSTM Standard..."
"$PYTHON_BIN" reconstruction/test_exp_nstm_standard.py --data "$DATA_PATH" --subset 1.0 "${CONFIG_ARG[@]}"

# 4. NSTM Decoupled
echo -e "\n[4/5] Running NSTM Decoupled..."
"$PYTHON_BIN" reconstruction/test_exp_nstm_decoupled.py --data "$DATA_PATH" --scale 1 --subset 1.0 "${CONFIG_ARG[@]}"


echo -e "\n=========================================================="
echo "Benchmark Complete for $DATA_PATH"
echo "Results are stored in results/$DATA_PATH/"
echo "=========================================================="
