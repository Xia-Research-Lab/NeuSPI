# NeuSPI: Neural Reconstruction for Dynamic Single-Pixel Imaging

NeuSPI is a PyTorch implementation for reconstructing dynamic scenes from single-pixel imaging measurements. The repository includes FISTA/TV baselines, a standard NSTM baseline, and NeuSPI, a motion-decoupled neural reconstruction model with separate background and camera-pose networks.

---

## News
* [2026.12] Preprint describing our work is now online: https://arxiv.org/abs/2612.18895.
* [2026.06] GitHub repository initialized.
* [2026.06] Code structure updated: experiment entrypoints live in `reconstruction/`, utilities live in `utils/`, and training parameters are managed through `config.yml`.

## Overview

NeuSPI reconstructs image sequences from structured illumination patterns and scalar measurements. The decoupled model estimates a static scene representation while learning a pose trajectory directly from measurements, enabling sensor-free stabilization and motion tracking.

![](./assets/overview.jpg)

Expected experiment layout:

```text
experiments/
  <experiment_name>/
    patterns_used.npy       # illumination patterns, shape (N, H, W)
    measurements.npy        # single-pixel measurements
    shifts.npy              # optional, for trajectory comparison plots
    log.csv                 # optional experiment log
```

The repository includes example experiment folders:

```text
experiments/64x64_RandomBinary_S4096_Dog
experiments/64x64_RandomBinary_S4096_Statue
experiments/32x32_RandomBinary_S10240_Neurons
```

## Demos

### Auto-Stabilized Single-Pixel Imaging

```bash
bash run_exp_benchmark_for_dynamic_imaging.sh 64x64_RandomBinary_S4096_Dog config.yml
```

| **FISTA-SW** | **NSTM** | **NeuSPI** |
|---|---|---|
| <img src="./assets/Demo1_FISTA_example.png" width="200"> | <img src="./assets/Demo1_NSTM_example.png" width="200"> | <img src="./assets/Demo1_NeuSPI_example.png" width="200"> |

### Sensor-Free Motion Tracking

```bash
bash run_exp_benchmark_for_dynamic_imaging.sh 64x64_RandomBinary_S4096_Statue config.yml
```

| **FISTA-SW** | **NSTM** | **NeuSPI** |
|---|---|---|
| <img src="./assets/Demo2_Dynamic_FISTA-SW.gif" width="200"> | <img src="./assets/Demo2_Dynamic_NSTM.gif" width="200"> | <img src="./assets/Demo2_Dynamic_NeuSPI.gif" width="200"> |

![](./assets/Demo2_Motion_tracking.png)

### Subpixel-Resolved Reconstruction

```bash
bash run_exp_benchmark_for_subpixel_imaging.sh 32x32_RandomBinary_S10240_Neurons config.yml
```

| **Native** | **X2** | **X4** |
|---|---|---|
| <img src="./assets/Demo3_X1.png" width="200"> | <img src="./assets/Demo3_X2.png" width="200"> | <img src="./assets/Demo3_X4.png" width="200"> |

## Installation

1. Clone the repository.

```bash
git clone <repo-url>
cd NeuSPI-release
```

2. Create and activate a Python environment.

```bash
conda create -n torchenv python=3.11 -y
conda activate torchenv
```

3. Install dependencies.

```bash
pip install torch numpy opencv-python pillow matplotlib tqdm pyyaml
```

If you use CUDA, install the PyTorch build that matches your CUDA driver from the official PyTorch instructions.

## Quick Start

Run the dynamic-imaging benchmark:

```bash
bash run_exp_benchmark_for_dynamic_imaging.sh <experiment_name> config.yml
```

This launcher runs:

```text
reconstruction/test_exp_TVAL_sliding.py
reconstruction/test_exp_nstm_standard.py
reconstruction/test_exp_nstm_decoupled.py
```

Run the subpixel-imaging benchmark:

```bash
bash run_exp_benchmark_for_subpixel_imaging.sh <experiment_name> config.yml
```

This launcher runs NeuSPI at native, 2x, and 4x reconstruction scales.

Run individual pipelines:

```bash
python reconstruction/test_exp_TVAL_static.py --data <experiment_name> --subset 1.0 --config config.yml
python reconstruction/test_exp_TVAL_sliding.py --data <experiment_name> --windows 0.1 0.2 0.3 --subset 1.0 --config config.yml
python reconstruction/test_exp_nstm_standard.py --data <experiment_name> --subset 1.0 --config config.yml
python reconstruction/test_exp_nstm_decoupled.py --data <experiment_name> --scale 1 --subset 1.0 --config config.yml
```

## Configuration

Training and reconstruction parameters are stored in `config.yml`.

Important fields include:

* `TRAINING_EPOCHS`: number of training iterations.
* `N_TIME_POINTS`: number of reconstructed temporal frames.
* `STD_NSTM_*`: standard NSTM architecture, learning rate, TV weight, and annealing settings.
* `DEC_*`: NeuSPI background/pose architecture, learning rates, pose mode, SIREN switch, TV weight, and annealing settings.
* `TVAL3_*`: FISTA/TV solver parameters.

Runtime arguments such as `--data`, `--subset`, `--scale`, and `--windows` are intentionally kept in the command line because they describe the current experiment run rather than model hyperparameters.

## Outputs

Outputs are written under:

```text
results/<experiment_name>/<method>/
```

Typical NeuSPI outputs include:

```text
weights.pth
exp_results_X1/
  first_frame.png
  reconstruction.gif
  frames/
  jitter_comparison.png          # when shifts.npy is available
  jitter_comparison.pdf          # when shifts.npy is available
  jitter_comparison_data.csv     # when shifts.npy is available
```

Visualize saved trajectory data without rerunning reconstruction:

```bash
python utils/trajectory_vis.py --data_path results/<experiment_name>/nstm_decoupled/exp_results_X1
```

## Repository Structure

```text
NeuSPI-release/
  assets/                                  # README figures and demos
  config.yml                              # default training/reconstruction parameters
  experiments/                            # example input data
  reconstruction/
    test_exp_*.py                         # experiment entrypoints
    spi_nstm_decoupled.py                 # NeuSPI reconstructor
    spi_nstm_standard.py                  # standard NSTM baseline
    tval3_static.py                       # static FISTA/TV baseline
    tval3_sliding.py                      # sliding-window FISTA/TV baseline
    networks/                             # neural network modules
  utils/
    config.py                             # YAML config loader and path setup
    real_data_preprocess.py               # measurement/pattern preprocessing
    trajectory_vis.py                     # trajectory plotting
    loss_ops.py                           # shared losses
  run_exp_benchmark_for_dynamic_imaging.sh
  run_exp_benchmark_for_subpixel_imaging.sh
  results/                                # generated outputs
```

## Notes

* The benchmark scripts set `TORCH_COMPILE_DISABLE=1` for Windows/CUDA stability. Remove or change this if you want to benchmark `torch.compile`.
* `PYTHON_BIN` can be set before running a script if your shell exposes Python under a nonstandard name.
* Large generated outputs are expected to stay in `results/`; only `.gitkeep` is tracked there by default.

## Citation

If this code supports your research, please cite our arXiv paper:

@misc{sun2026neuralsinglepixelimagingturning,
      title={Neural Single-Pixel Imaging Turning Motion into Information with Sub-Pixel Precision}, 
      author={Yunong Sun and Joonhyuk Seo and Fei Xia},
      year={2026},
      eprint={2612.18895},
      archivePrefix={arXiv},
      primaryClass={physics.optics},
      url={https://arxiv.org/abs/2612.18895}, 
}
