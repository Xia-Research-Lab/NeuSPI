import os
import sys
import numpy as np
import torch
import cv2
import argparse
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.config import Config
from reconstruction import get_reconstructor
from utils.real_data_preprocess import preprocess_real_data
from utils.trajectory_vis import plot_trajectory

def main():
    # 1. Load experiment data
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Experiment data folder name (e.g., 20260109_174548)")
    parser.add_argument("--scale", type=int, default=1, help="Super-resolution scale factor (e.g., 2 or 4)")
    parser.add_argument("--subset", type=float, default=1.0, help="Fraction of data to use for reconstruction (0.0 < subset <= 1.0)")
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file")

    args = parser.parse_args()

    torch.set_float32_matmul_precision('high')
    exp_path = args.data
    data_path = os.path.join("experiments", exp_path)
    patterns_file = os.path.join(data_path, "patterns_used.npy")
    measurements_file = os.path.join(data_path, "measurements.npy")

    print(f"Loading patterns from {patterns_file}...")
    patterns = np.load(patterns_file)  # (N, H, W)
    print(f"Loading measurements from {measurements_file}...")
    measurements = np.load(measurements_file)  # (N, 2)

    N, H_lp, W_lp = patterns.shape
    scale = args.scale
    print(f"Data loaded: {N} patterns at {H_lp}x{W_lp}")
    if scale > 1:
        print(f"Enabling {scale}x Super-Resolution Reconstruction")

    # 2. Data preprocessing
    mats_network, meas_network, H, W, num_channels = preprocess_real_data(
        patterns, measurements, scale=scale, normalize_for_nstm=True, subset_ratio=args.subset
    )

    # Construct timestamps (Essential because NSTM is a spatiotemporal model)
    N = mats_network.shape[0] # Update N based on subset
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
    cfg.prepare_run(exp_path, "nstm_decoupled", num_channels)
    cfg.create_directories()

    # 4. Initialize reconstructor and train
    reconstructor = get_reconstructor(cfg, (H, W))
    print(f"Using reconstructor: {reconstructor.__class__.__name__}")
    print(f"Training for {cfg.TRAINING_EPOCHS} epochs...")
    
    train_stats = reconstructor.train(data_dict)

    # 5. Execute reconstruction (Generate multiple frames for GIF)
    num_rec_frames = cfg.N_TIME_POINTS
    print(f"Generating {num_rec_frames} reconstructed frames for GIF...")
    results = reconstructor.reconstruct(num_frames=num_rec_frames)
    
    rec_frames = results['rec']

    # 6. Save results
    exp_suffix = f"_X{scale}"
    if cfg.DEC_USE_SIREN:
        exp_suffix += "_siren"
    if not cfg.DEC_USE_POSE:
        exp_suffix += "_disable_pos"
    if args.subset < 1.0:
        exp_suffix += f"_subset_{args.subset}"

    results_dir = os.path.join(cfg.RECON_DIR, "exp_results" + exp_suffix)
    os.makedirs(results_dir, exist_ok=True)

    # Save checkpoint (model and weights) to support HR reconstruction
    checkpoint_path = os.path.join(cfg.RECON_DIR, "weights.pth")
    print(f"Saving model weights and config to {checkpoint_path}...")
    torch.save({
        'model_state_dict': reconstructor.model.state_dict(),
        'cfg': cfg,
        'img_shape': (H, W),
        'loss_history': train_stats.get('loss', [])
    }, checkpoint_path)
    
    # Normalize and convert to list of PIL images
    frames_dir = os.path.join(results_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    gif_frames = []
    print("Normalizing frames and preparing GIF...")
    for i in range(num_rec_frames):
        frame = rec_frames[i]
        # Min-Max normalization to restore contrast
        f_min, f_max = frame.min(), frame.max()
        f_norm = (frame - f_min) / (f_max - f_min + 1e-8)
        f_uint8 = (f_norm * 255).astype(np.uint8)
        gif_frames.append(Image.fromarray(f_uint8))

        # Save each frame individually
        if f_uint8.ndim == 3 and f_uint8.shape[2] == 3:
            cv2.imwrite(os.path.join(frames_dir, f"frame_{i:04d}.png"), cv2.cvtColor(f_uint8, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(os.path.join(frames_dir, f"frame_{i:04d}.png"), f_uint8)

        # Also save the first frame as a preview
        if i == 0:
            if f_uint8.ndim == 3 and f_uint8.shape[2] == 3:
                 # SAVE AS BGR for cv2
                 cv2.imwrite(os.path.join(results_dir, "first_frame.png"), cv2.cvtColor(f_uint8, cv2.COLOR_RGB2BGR))
            else:
                 cv2.imwrite(os.path.join(results_dir, "first_frame.png"), f_uint8)
    
    # Save as GIF
    gif_path = os.path.join(results_dir, "reconstruction.gif")
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=100, # 100ms per frame
        loop=0
    )
    
    print(f"Reconstruction complete. GIF saved to: {gif_path}")

    # =========================================================================
    # Pose Comparison: Model predictions vs Ground Truth shifts
    # =========================================================================
    # shifts.npy contains MODEL-EQUIVALENT effective displacements:
    #   Column 0: effective_dy (pixels) — accounts for rotation-translation coupling
    #   Column 1: effective_dx (pixels) — accounts for rotation-translation coupling
    #   Column 2: theta (degrees)       — raw rotation angle
    #
    # The model's CameraPoseNet outputs a 2x3 affine matrix theta(t):
    #   theta = [[cos φ, -sin φ, tx], [sin φ, cos φ, ty]]
    # Converting to pixel displacement: dx_est = tx * (W * ratio / 2)
    # =========================================================================
    shifts_file = os.path.join(data_path, "shifts.npy")
    if os.path.exists(shifts_file) and cfg.DEC_USE_POSE:
        print(f"Detected {shifts_file}, generating jitter comparison plot...")
        real_shifts = np.load(shifts_file)  # [N, 3]: [effective_dy, effective_dx, theta_deg]

        # Slice real_shifts to match the subset data used
        if real_shifts.shape[0] > N:
             real_shifts = real_shifts[:N]

        # Get model predicted affine matrices for all training timestamps
        ts_torch = torch.from_numpy(ts).float().to(reconstructor.device).unsqueeze(1)
        with torch.no_grad():
            # Get camera poses from the model
            model_poses = reconstructor.model.pose(ts_torch).cpu().numpy()  # [N, 2, 3]

            # Extract translation components from affine matrix
            # theta[:, 0, 2] = tx (horizontal shift in normalized coords)
            # theta[:, 1, 2] = ty (vertical shift in normalized coords)
            est_tx = model_poses[:, 0, 2]
            est_ty = model_poses[:, 1, 2]

            # Extract rotation angle from the affine matrix
            # arctan2(sin θ, cos θ) = θ; negation gives -θ matching shifts.npy convention
            est_rot = -np.arctan2(model_poses[:, 1, 0], model_poses[:, 0, 0])
            est_rot_deg = np.degrees(est_rot)

            # Convert estimated translation from normalized coords to pixel displacement
            # In normalized [-1, 1] space: tx corresponds to tx * W_aug/2 pixels
            ratio = cfg.AUGMENTATION_RATIO
            est_dx = est_tx * (W * ratio / 2.0)
            est_dy = est_ty * (H * ratio / 2.0)

            # Zero-reference: subtract initial values so both curves start at 0
            est_dx = est_dx - est_dx[0]
            est_dy = est_dy - est_dy[0]
            est_rot_deg = est_rot_deg - est_rot_deg[0]

            # Ground truth effective displacements (already rotation-corrected)
            # shifts.npy stores model-equivalent values for direct comparison
            real_dx = (real_shifts[:, 1] - real_shifts[0, 1]) * scale
            real_dy = (real_shifts[:, 0] - real_shifts[0, 0]) * scale

            pixel_to_cm = 9.5 / 64.0
            real_dx_cm = real_dx * pixel_to_cm
            est_dx_cm = est_dx * pixel_to_cm
            real_dy_cm = real_dy * pixel_to_cm
            est_dy_cm = est_dy * pixel_to_cm

            has_rotation = real_shifts.shape[1] >= 3
            if has_rotation:
                real_rot = real_shifts[:, 2] - real_shifts[0, 2]
            
        # Save raw trajectory data used by the visualization
        trajectory_data = {
            'ts': ts,
            'real_dx': real_dx,
            'est_dx': est_dx,
            'real_dy': real_dy,
            'est_dy': est_dy,
            'l2_distance': np.sqrt((real_dx - est_dx)**2 + (real_dy - est_dy)**2),
            'pixel_to_cm': np.array(pixel_to_cm),
            'real_dx_cm': real_dx_cm,
            'est_dx_cm': est_dx_cm,
            'real_dy_cm': real_dy_cm,
            'est_dy_cm': est_dy_cm,
            'l2_distance_cm': np.sqrt((real_dx_cm - est_dx_cm)**2 + (real_dy_cm - est_dy_cm)**2),
            'model_poses': model_poses,
            'real_shifts': real_shifts,
        }
        if has_rotation:
            trajectory_data.update({
                'real_rot_deg': real_rot,
                'est_rot_deg': est_rot_deg,
            })

        trajectory_npz_path = os.path.join(results_dir, "jitter_comparison_data.npz")
        np.savez_compressed(trajectory_npz_path, **trajectory_data)

        csv_columns = [
            ('ts', ts),
            ('real_dx', real_dx),
            ('est_dx', est_dx),
            ('real_dy', real_dy),
            ('est_dy', est_dy),
            ('l2_distance', trajectory_data['l2_distance']),
            ('real_dx_cm', real_dx_cm),
            ('est_dx_cm', est_dx_cm),
            ('real_dy_cm', real_dy_cm),
            ('est_dy_cm', est_dy_cm),
            ('l2_distance_cm', trajectory_data['l2_distance_cm']),
        ]
        if has_rotation:
            real_rot_rad = np.radians(real_rot)
            est_rot_rad = np.radians(est_rot_deg)
            real_vec = np.stack([np.cos(real_rot_rad), np.sin(real_rot_rad)], axis=-1)
            est_vec = np.stack([np.cos(est_rot_rad), np.sin(est_rot_rad)], axis=-1)
            cos_sim = np.sum(real_vec * est_vec, axis=-1)
            mean_cosine_similarity = np.mean(cos_sim)
            trajectory_data['rotation_cosine_similarity'] = cos_sim
            np.savez_compressed(trajectory_npz_path, **trajectory_data)
            csv_columns.extend([
                ('real_rot_deg', real_rot),
                ('est_rot_deg', est_rot_deg),
                ('rotation_cosine_similarity', cos_sim),
            ])

        trajectory_csv_path = os.path.join(results_dir, "jitter_comparison_data.csv")
        csv_header = ",".join(name for name, _ in csv_columns)
        csv_data = np.column_stack([values for _, values in csv_columns])
        np.savetxt(trajectory_csv_path, csv_data, delimiter=",", header=csv_header, comments="")
        print(f"Jitter comparison raw data saved to: {trajectory_npz_path}")
        print(f"Jitter comparison CSV data saved to: {trajectory_csv_path}")

        comparison_plot_path = os.path.join(results_dir, "jitter_comparison.png")
        comparison_png_path, comparison_pdf_path = plot_trajectory(
            trajectory_data,
            comparison_plot_path,
            dpi=300,
            unit="cm",
            pixel_to_cm=pixel_to_cm,
        )
        print(f"Jitter comparison plot saved to: {comparison_png_path}")
        print(f"Jitter comparison PDF saved to: {comparison_pdf_path}")

if __name__ == "__main__":
    main()
