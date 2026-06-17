import numpy as np

def get_phi_and_y(patterns, measurements, channel_idx=None):
    """
    Helper function to process patterns and measurements for a specific channel or grayscale.
    """
    if patterns.dtype == bool:
        patterns = patterns.astype(np.float32)
    elif patterns.max() > 1.0:
        patterns = patterns.astype(np.float32) / 255.0
    
    N, H, W = patterns.shape

    Phi = (patterns.reshape(N, -1).astype(np.float32) * 2) - 1.0

    meas = np.array(measurements)
    
    if channel_idx is not None:
        pos_idx = channel_idx
        neg_idx = channel_idx + 3
        Y = (meas[:, pos_idx] - meas[:, neg_idx]).astype(np.float32)
    else:
        if meas.ndim == 1:
            Y = meas.astype(np.float32)
            Y = Y - Y.min() # Single pixel detector simple fix
        elif meas.shape[1] == 2:
            Y = (meas[:, 0] - meas[:, 1]).astype(np.float32)
        else: # Try standard diff
             Y = (meas[:, 0] - meas[:, 1]).astype(np.float32)
    
    # Pre-detect and zero out obvious outliers in pos-negative intensity distribution
    # y_std = np.std(Y)
    # y_mean = np.mean(Y)
    # outlier_mask = np.abs(Y - y_mean) > 5 * y_std
    # if np.any(outlier_mask):
    #     print(f"  [Outlier Detection] Identified {np.sum(outlier_mask)} outliers (>5 std) in measurements. Setting to 0.")
    #     Y[outlier_mask] = 0

    # Y = Y - np.mean(Y)
    
    if channel_idx is not None:
        print(f"Channel {channel_idx} - Data Diagnostic: Y_std={np.std(Y):.4f}, Patterns_Shape={Phi.shape}")
    else:
        print(f"Grayscale - Data Diagnostic: Y_std={np.std(Y):.4f}, Patterns_Shape={Phi.shape}")
    return Phi, Y, H, W

def preprocess_real_data(patterns, measurements, scale=1, normalize_for_nstm=False, subset_ratio=1.0):
    """
    Unified preprocessing pipeline for real experimental data.
    Handles RGB/Grayscale, point scanning/dense patterns, upsampling, and outlier detection.
    
    Args:
        patterns: numpy array of shape (N, H, W)
        measurements: numpy array of shape (N, C)
        scale: Super-resolution scale factor
        normalize_for_nstm: Whether to apply row normalization (required for NSTM, not for TVAL3)
        subset_ratio: Fraction of data to use (0.0 < subset_ratio <= 1.0). Default is 1.0 (use all).
        
    Returns:
        mats_network: Processed patterns ready for network/solver
        meas_network: Processed measurements ready for network/solver
        H_target: Target height after scaling
        W_target: Target width after scaling
        num_channels: Number of channels (1 or 3)
    """
    N_total, H_lp, W_lp = patterns.shape
    
    # Apply Data Subsetting
    if subset_ratio < 1.0:
        N_subset = int(N_total * subset_ratio)
        print(f"Applying data subset: Using first {N_subset} patterns out of {N_total} ({subset_ratio*100:.1f}%)")
        patterns = patterns[:N_subset]
        measurements = measurements[:N_subset]
    
    N, H_lp, W_lp = patterns.shape
    H, W = H_lp * scale, W_lp * scale
    
    # Determine mode: RGB or Grayscale
    # If measurements has 6 columns, it is likely RGB [R+, G+, B+, R-, G-, B-]
    is_rgb = measurements.ndim > 1 and measurements.shape[1] == 6
    num_channels = 3 if is_rgb else 1
    
    if is_rgb:
        print("Detected RGB measurements (N, 6). Processing 3 channels...")
        Phi, Y_r, _, _ = get_phi_and_y(patterns, measurements, channel_idx=0)
        _, Y_g, _, _ = get_phi_and_y(patterns, measurements, channel_idx=1)
        _, Y_b, _, _ = get_phi_and_y(patterns, measurements, channel_idx=2)
        
        Y_all = np.stack([Y_r, Y_g, Y_b], axis=1)
        mats_eff = Phi # (N, H*W) in [-1, 1]
        all_meas = Y_all
        
        if scale > 1:
            print(f"Upsampling patterns from {H_lp}x{W_lp} to {H}x{W}...")
            mats_reshaped = mats_eff.reshape(N, H_lp, W_lp)
            mats_upsampled = mats_reshaped.repeat(scale, axis=1).repeat(scale, axis=2)
            mats_eff = mats_upsampled.reshape(N, -1)
            
    else:
        # Grayscale
        if patterns.dtype == bool:
            mats_f = patterns.astype(np.float32)
        elif patterns.max() > 1.0:
            mats_f = patterns.astype(np.float32) / 255.0
        else:
            mats_f = patterns.astype(np.float32)
            
        is_point_scanning = mats_f.mean() < 0.2
        if is_point_scanning:
            print("Detected point scanning.")
            mats_eff = mats_f
            if measurements.ndim > 1 and measurements.shape[1] > 1:
                all_meas = measurements[:, 0].astype(np.float32)
            else:
                all_meas = measurements.flatten().astype(np.float32)
            all_meas[all_meas < 0] = 0.0
            # # Pre-detect and zero out obvious outliers in point-scan intensity sequence.
            # y_std = np.std(all_meas)
            # if y_std > 0:
            #     y_mean = np.mean(all_meas)
            #     outlier_mask = np.abs(all_meas - y_mean) > 1 * y_std
            #     if np.any(outlier_mask):
            #         print(f"  [Outlier Detection] Point scanning: identified {np.sum(outlier_mask)} outliers (>5 std). Setting to 0.")
            #         all_meas[outlier_mask] = 0
            all_meas = all_meas - all_meas.min()
        else:
            print("Detected dense pattern.")
            mats_eff = mats_f * 2.0 - 1.0
            all_meas = measurements[:, 0].astype(np.float32) - measurements[:, 1].astype(np.float32)

            # Remove DC
            all_meas = all_meas - np.mean(all_meas)

        if scale > 1:
             mats_reshaped = mats_eff.reshape(N, H_lp, W_lp)
             mats_upsampled = mats_reshaped.repeat(scale, axis=1).repeat(scale, axis=2)
             mats_eff = mats_upsampled.reshape(N, -1)

    mats_eff = mats_eff.reshape(N, -1)  # (N, H*W)

    if normalize_for_nstm:
        # Normalization for NSTM
        mats_norms = np.linalg.norm(mats_eff, axis=1, keepdims=True) + 1e-8
        mats_network = mats_eff / mats_norms
        
        if is_rgb:
             meas_network = all_meas / mats_norms
        else:
             meas_network = all_meas / mats_norms.squeeze()
    else:
        # For TVAL3, keep original scale
        mats_network = mats_eff
        meas_network = all_meas

    return mats_network, meas_network, H, W, num_channels
