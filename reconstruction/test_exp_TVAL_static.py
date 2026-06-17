import os
import sys
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
import argparse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.config import Config
from reconstruction import get_reconstructor
from utils.real_data_preprocess import preprocess_real_data

def main():
    # 1. Load experiment data
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Experiment data folder name (e.g., 20260109_101358)")
    parser.add_argument("--subset", type=float, default=1.0, help="Fraction of data to use for reconstruction (0.0 < subset <= 1.0)")
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file")
    args = parser.parse_args()

    exp_path = args.data
    data_path = os.path.join("experiments", exp_path)
    patterns_file = os.path.join(data_path, "patterns_used.npy")
    measurements_file = os.path.join(data_path, "measurements.npy")

    print(f"Loading patterns from {patterns_file}...")
    patterns = np.load(patterns_file)  # (N, H, W)
    print(f"Loading measurements from {measurements_file}...")
    measurements = np.load(measurements_file)  # (N, 2)

    N, H_lp, W_lp = patterns.shape
    print(f"Data loaded: {N} patterns, resolution {H_lp}x{W_lp}")

    # 2. Data preprocessing
    mats_network, meas_network, H, W, num_channels = preprocess_real_data(
        patterns, measurements, scale=1, normalize_for_nstm=False, subset_ratio=args.subset
    )

    N = mats_network.shape[0]
    # Simulated timestamps (Not used in static reconstruction, but the reconstructor interface might require it)
    ts = np.linspace(0, 1, N, dtype=np.float32)

    data_dict = {
        'type': 'dense',
        'patterns': mats_network,
        'meas': meas_network,
        'ts': ts,
        'img_shape': (H, W)
    }

    # 3. Configure reconstruction parameters
    cfg = Config(args.config)
    cfg.prepare_run(exp_path, "tval3_static", num_channels)
    cfg.create_directories()

    # 4. Initialize reconstructor and execute
    reconstructor = get_reconstructor(cfg, (H, W))
    print(f"Using reconstructor: {reconstructor.__class__.__name__}")

    # TVAL3 Static performs core calculations during the train stage
    reconstructor.train(data_dict)

    # Get reconstruction result (num_frames=1 for static reconstruction)
    results = reconstructor.reconstruct(num_frames=1)
    rec_frame = results['rec'][0]

    # 5. Save and display results
    exp_suffix = ""
    if args.subset < 1.0:
        exp_suffix = f"_subset_{args.subset}"

    results_dir = os.path.join(cfg.RECON_DIR, "exp_results" + exp_suffix)
    os.makedirs(results_dir, exist_ok=True)
    
    # Normalize to [0, 1] for saving
    rec_min, rec_max = rec_frame.min(), rec_frame.max()
    rec_norm = (rec_frame - rec_min) / (rec_max - rec_min + 1e-8)
    img_uint8 = (rec_norm * 255).astype(np.uint8)
    
    save_path = os.path.join(results_dir, "reconstruction.png")
    if img_uint8.ndim == 3 and img_uint8.shape[2] == 3:
         cv2.imwrite(save_path, cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR))
    else:
         cv2.imwrite(save_path, img_uint8)
    print(f"Reconstruction saved to: {save_path}")

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Experimental Measurement (Pos-Neg)")
    plt.plot(meas_network)
    plt.subplot(1, 2, 2)
    plt.title("Reconstructed Image")
    plt.imshow(rec_frame, cmap='gray')
    plt.axis('off')
    plt.savefig(os.path.join(results_dir, "visualization.png"))
    print("Visualization saved.")
    # plt.show() # Uncomment if in a GUI environment

if __name__ == "__main__":
    main()
