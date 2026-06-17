import os
import sys
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
import argparse
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.config import Config
from reconstruction import get_reconstructor
from utils.real_data_preprocess import preprocess_real_data

def main():
    # 1. Load experiment data
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Experiment data folder name (e.g., 20260109_174548)")
    parser.add_argument("--subset", type=float, default=1.0, help="Fraction of data to use for reconstruction (0.0 < subset <= 1.0)")
    parser.add_argument("--windows", type=float, nargs='+', default=[0.2, 0.25, 0.3],
                        help="List of sliding window size ratios to reconstruct (e.g., --windows 0.2 0.25 0.3)")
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
    # Construct timestamps
    ts = np.linspace(0, 1, N, dtype=np.float32)

    data_dict = {
        'type': 'dense',
        'patterns': mats_network,
        'meas': meas_network,
        'ts': ts,
        'img_shape': (H, W)
    }

    # 3. Iterate through window sizes specified via --windows argument
    window_sizes = args.windows
    print(f"Window sizes to reconstruct: {window_sizes}")
    
    for window_ratio in window_sizes:
        print(f"\n{'='*50}")
        print(f"Running Sliding Window TVAL3 with Ratio: {window_ratio:.2f}")
        print(f"{'='*50}")
        
        cfg = Config(args.config)
        cfg.prepare_run(
            exp_path,
            "tval3_sliding",
            num_channels,
            TVAL3_SAMPLE_RATIO=float(f"{window_ratio:.2f}"),
        )
        cfg.create_directories()

        # 4. Initialize reconstructor and execute
        reconstructor = get_reconstructor(cfg, (H, W))
        print(f"Using reconstructor: {reconstructor.__class__.__name__}")
        
        # TVAL3 Sliding doesn't need a heavy training phase like NSTM
        reconstructor.train(data_dict)

        # 5. Execute reconstruction (Generate multiple frames for GIF)
        num_rec_frames = cfg.N_TIME_POINTS
        print(f"Generating {num_rec_frames} reconstructed frames using sliding window...")
        results = reconstructor.reconstruct(num_frames=num_rec_frames)
        
        rec_frames = results['rec']

        # 6. Save results
        exp_suffix = ""
        if args.subset < 1.0:
            exp_suffix = f"_subset_{args.subset}"

        results_dir = os.path.join(cfg.RECON_DIR, "exp_results" + exp_suffix)
        os.makedirs(results_dir, exist_ok=True)
        
        # Normalize and convert to list of PIL images
        frames_dir = os.path.join(results_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        gif_frames = []
        print(f"Normalizing frames for Ratio {window_ratio:.2f} and preparing GIF...")
        for i in range(num_rec_frames):
            frame = rec_frames[i]
            # Min-Max normalization
            f_min, f_max = frame.min(), frame.max()
            f_norm = (frame - f_min) / (f_max - f_min + 1e-8)
            f_uint8 = (f_norm * 255).astype(np.uint8)
            gif_frames.append(Image.fromarray(f_uint8))

            # Save each frame individually
            if f_uint8.ndim == 3 and f_uint8.shape[2] == 3:
                cv2.imwrite(os.path.join(frames_dir, f"frame_{i:04d}.png"), cv2.cvtColor(f_uint8, cv2.COLOR_RGB2BGR))
            else:
                cv2.imwrite(os.path.join(frames_dir, f"frame_{i:04d}.png"), f_uint8)

            # Save first frame as preview
            if i == 0:
                if f_uint8.ndim == 3 and f_uint8.shape[2] == 3:
                     cv2.imwrite(os.path.join(results_dir, "first_frame.png"), cv2.cvtColor(f_uint8, cv2.COLOR_RGB2BGR))
                else:
                     cv2.imwrite(os.path.join(results_dir, "first_frame.png"), f_uint8)
        
        # Save as GIF
        gif_path = os.path.join(results_dir, "reconstruction.gif")
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=100,
            loop=0
        )
        
        print(f"Reconstruction for Ratio {window_ratio:.2f} complete. GIF saved to: {gif_path}")

if __name__ == "__main__":
    main()
