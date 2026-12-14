<div align="center">
<h1>Neural Single-Pixel Imaging Turning Motion into Information with Sub-Pixel
Precision</h1>

<div>
    <a href='https://coolsyn2000.github.io' target='_blank'>Yunong Sun<sup>1</sup></a>&emsp;
    <a href='https://scholar.google.com/citations?user=5k-6oVMAAAAJ&hl=en' target='_blank'>Joonhyuk Seo<sup>1</sup></a>&emsp;
    <a href='https://www.xia-lab.com/team' target='_blank'>Fei Xia<sup>1,2,*</sup></a>
</div>
<div>
    <sup>1</sup>University of California, Irvine, Nhu Department of Electrical Engineering and Computer Science, Irvine, California, United States<br>
    <sup>2</sup>University of California, Irvine, Beckman Laser Institute and Medical Clinic, Irvine, California, United States
</div>
<div>
    <sup>*</sup>Corresponding authors: <a href='mailto:fei.xia@uci.edu'>fei.xia@uci.edu</a>
</div>

---

</div>

<p align="center">
  <a href="https://arxiv.org/abs/2612.18895"><img src="https://img.shields.io/badge/arXiv-2612.18895-b31b1b?style=for-the-badge" alt="arXiv"></a>
  <a href="https://colab.research.google.com/github/Xia-Research-Lab/NeuSPI/blob/main/NeuSPI_colab_demo.ipynb"><img src="https://img.shields.io/badge/Colab-Demo-F9AB00?style=for-the-badge&logo=google-colab&logoColor=white" alt="Google Colab"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?style=for-the-badge&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch"></a>
</p>


---

## 🔥 News

* [2026.12] The [preprint](https://arxiv.org/abs/2612.18895) and [code](https://github.com/Xia-Research-Lab/NeuSPI) are now available.
* [2026.10] NeuSPI is accepted as an *Oral Presenation* on *SPIE Photonics West 2027*.

## 🗺️ Overview

* NeuSPI reconstructs image sequences from structured illumination patterns and scalar measurements with **implicit neural representations (INR)** and **differential forward model.**
* The NeuSPI framework can estimate static scene representations with motion trajectories directly from 1D intensity measurements, enabling **[auto-stabilization imaging](#Demo1)**, **[motion tracking](#Demo2)** and **[super-resolution imaging](#Demo3).**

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

The repository includes three example experimental datasets:

```text
experiments/64x64_RandomBinary_S4096_Dog
experiments/64x64_RandomBinary_S4096_Statue
experiments/32x32_RandomBinary_S10240_RgbNeurons
```
![](./assets/exp.jpg)

## 🎬 Demos

[Open the three demos in Google Colab](https://colab.research.google.com/github/Xia-Research-Lab/NeuSPI/blob/main/NeuSPI_colab_demo.ipynb) or [download the notebook](./NeuSPI_colab_demo.ipynb). **Use stronger GPU resources to improve the reconstruction speed if available (10/20 mins with T4/L4 GPU in Colab).** Run the notebook with a GPU to view Dog first-frame comparisons, Statue animations and NeuSPI motion tracking, and 1× and 2× RGB Neurons reconstructions.

<span id="Demo1"></span>
### 🫨 Auto-Stabilized Single-Pixel Imaging

```bash
bash run_exp_benchmark_for_dynamic_imaging.sh 64x64_RandomBinary_S4096_Dog config.yml
```

| **FISTA (SW)❌** | **NSTM❌** | **NeuSPI✅** |
|---|---|---|
| <img src="./assets/Demo1_FISTA.png" width="200"> | <img src="./assets/Demo1_NSTM.png" width="200"> | <img src="./assets/Demo1_NeuSPI.png" width="200"> |

<span id="Demo2"></span>
### 🎞️ Sensor-Free Dynamic Imaging & Motion Tracking

```bash
bash run_exp_benchmark_for_dynamic_imaging.sh 64x64_RandomBinary_S4096_Statue config.yml
```

| **FISTA (SW)❌** | **NSTM❌** | **NeuSPI✅** |
|---|---|---|
| <img src="./assets/Demo2_FISTA.gif" width="200"> | <img src="./assets/Demo2_NSTM.gif" width="200"> | <img src="./assets/Demo2_NeuSPI.gif" width="200"> |

![](./assets/Demo2_Trajectory.png)

<span id="Demo3"></span>
### 🔍 Subpixel-Resolved Reconstruction

```bash
bash run_exp_benchmark_for_subpixel_imaging.sh 32x32_RandomBinary_S10240_RgbNeurons config.yml
```

| **NeuSPI (Native❌)** | **NeuSPI (X2✅)** | **NeuSPI (X4✅)** |
|---|---|---|
| <img src="./assets/Demo3_NeuSPI_X1.gif" width="200"> | <img src="./assets/Demo3_NeuSPI_X2.gif" width="200"> | <img src="./assets/Demo3_NeuSPI_X4.gif" width="200"> |

## 🔧 Installation

1. Clone the repository.

```bash
git clone https://github.com/Xia-Research-Lab/NeuSPI.git
cd NeuSPI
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

## ⚡ Quick Start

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

This launcher runs NeuSPI at native, 2x, and 4x reconstruction scales by default. Append `2` after `config.yml` to run only the 2x reconstruction.

Run individual pipelines:

```bash
python reconstruction/test_exp_TVAL_static.py --data <experiment_name> --subset 1.0 --config config.yml
python reconstruction/test_exp_TVAL_sliding.py --data <experiment_name> --windows 0.1 0.2 0.3 --subset 1.0 --config config.yml
python reconstruction/test_exp_nstm_standard.py --data <experiment_name> --subset 1.0 --config config.yml
python reconstruction/test_exp_nstm_decoupled.py --data <experiment_name> --scale 1 --subset 1.0 --config config.yml
```

## ⚙️ Configuration

Training and reconstruction parameters are stored in `config.yml`.

Important fields include:

* `TRAINING_EPOCHS`: number of training iterations.
* `SEED` sets the shared random seed for all reconstruction methods. The default is `42`.
* `N_TIME_POINTS`: number of reconstructed temporal frames.
* `STD_NSTM_*`: standard NSTM architecture, learning rate, TV weight, and annealing settings.
* The `neuspi_nets` section groups `DEC_*` settings for the NeuSPI background and pose networks, learning rates, pose mode, SIREN, TV weight, and annealing.
* `TVAL3_*`: FISTA/TV solver parameters.

Runtime arguments such as `--data`, `--subset`, `--scale`, and `--windows` are intentionally kept in the command line because they describe the current experiment run rather than model hyperparameters.



## 🎓 Citations
If our code helps your research or work, please consider citing our paper.

```bibtex
@misc{sun2026neuralsinglepixelimagingturning,
      title={Neural Single-Pixel Imaging Turning Motion into Information with Sub-Pixel Precision},
      author={Yunong Sun and Joonhyuk Seo and Fei Xia},
      year={2026},
      eprint={2612.18895},
      archivePrefix={arXiv},
      primaryClass={physics.optics},
      url={https://arxiv.org/abs/2612.18895},
}
```
