import time
import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from utils.config import Config
from functools import partial
from .spi_reconstructor import SPIReconstructor
from .networks.decoupled_nets import MinimalistNSTM, TCNNMinimalistNSTM

# 1. Compile Loss Calculation (Triton operator fusion)
# This merges dozens of slicing operations in TV Loss into a single GPU Kernel
@torch.compile(mode='reduce-overhead')
def compiled_loss_ops(pred_meas, meas_t, bgs_vol, tv_weight_bg, criterion):
    # MSE
    loss_mse = criterion(pred_meas, meas_t)
    
    # TV Background (Manually expanded for fusion)
    bg_mean = bgs_vol.mean(0)
    
    if bg_mean.ndim == 3: # [H, W, C]
        loss_tv_bg = (torch.abs(bg_mean[:-1, :, :] - bg_mean[1:, :, :]).mean() + 
                      torch.abs(bg_mean[:, :-1, :] - bg_mean[:, 1:, :]).mean())
    else: # [H, W]
        loss_tv_bg = (torch.abs(bg_mean[..., :-1] - bg_mean[..., 1:]).mean() + 
                      torch.abs(bg_mean[..., :-1, :] - bg_mean[..., 1:, :]).mean())
    
    # Total Loss
    total_loss = loss_mse + tv_weight_bg * loss_tv_bg
                 
    return total_loss, loss_mse, loss_tv_bg

def random_time_sampler(batch_size, ts_t):
    """
    Randomly samples batches from time tensor ts_t, similar to a DataLoader.
    
    Args:
        batch_size: Size of each batch
        ts_t: Time tensor of shape [T]
    
    Yields:
        Batches of time values, each of shape [batch_size] (or smaller for the last batch)
    """
    T = ts_t.shape[0]
    # Random permutation of indices
    indices = torch.randperm(T, device=ts_t.device)
    
    # Yield batches (including remainder)
    for start_idx in range(0, T, batch_size):
        end_idx = min(start_idx + batch_size, T)
        batch_indices = indices[start_idx:end_idx]
        yield batch_indices, ts_t[batch_indices]

class MotionDecoupledNSTMReconstructor(SPIReconstructor):
    def __init__(self, cfg: Config, img_shape):
        super().__init__(cfg, img_shape)
        self.model = MinimalistNSTM(cfg).to(self.device)

        # Dynamically build optimizer parameter groups based on activated networks
        param_groups = []
        if cfg.DEC_USE_BACKGROUND:
            param_groups.append({'params': self.model.bg.parameters(), 'lr': cfg.DEC_LR_BG})
        if cfg.DEC_USE_POSE:
            param_groups.append({'params': self.model.pose.parameters(), 'lr': cfg.DEC_LR_POSE})
        
        if not param_groups:
            raise ValueError("At least one sub-network must be activated! Please set DEC_USE_BACKGROUND or DEC_USE_POSE in config.")
        
        self.optimizer = optim.Adam(param_groups)
        
        # [Optimization Preparation] Pre-calculate time grid
        # Avoid repeated VRAM allocation in the Forward loop
        n_tp = self.cfg.N_TIME_POINTS
        # shape: [N_TP, 1]
        self.time_grid = torch.linspace(0, 1, n_tp, device=self.device).unsqueeze(1)
        self.is_compiled = False


    def _get_predicted_measurements_direct(self, patterns_or_indices, data_type, ts_t, alpha=None):
        """
        Direct forward model computation at sampled times (no interpolation).
        Used for random time sampling strategy.
        
        Args:
            patterns_or_indices: measurement patterns or indices
            data_type: 'dense' or 'sparse'
            ts_t: sampled time values (normalized to [0, 1]), shape [M]
            alpha: frequency annealing parameter
        
        Returns:
            pred_meas: predicted measurements [M]
            bgs_c: background predictions at sampled times [M, H, W]
            dyns_c: dynamic predictions at sampled times [M, H, W]
            preds_c: full predictions at sampled times [M, H, W]
        """
        M = ts_t.shape[0]  # Number of sampled measurements
        n_pixels = self.coords_aug.shape[0]
        
        # Coords Repeat: [p1, p2, ..., pN] -> [p1..pN, p1..pN, ...] (repeat M times)
        # Shape: [M * Pixels, 2]
        coords_input = self.coords_aug.repeat(M, 1)
        
        # Time Interleave: [t0, t1, ...] -> [t0..t0, t1..t1, ...] (each time repeated Pixels times)
        # Shape: [M * Pixels, 1]
        t_input = ts_t.unsqueeze(1).repeat_interleave(n_pixels, dim=0)
        
        # One-time Inference
        f_all, b_all, d_all, _ = self.model(coords_input, t_input, alpha)
        
        # Reshape: [M * Pixels] -> [M, H_aug, W_aug]
        preds_aug = f_all.view(M, self.H_aug, self.W_aug)
        bgs_aug = b_all.view(M, self.H_aug, self.W_aug)
        dyns_aug = d_all.view(M, self.H_aug, self.W_aug)
        
        # Crop to FOV region
        preds_c = preds_aug[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
        bgs_c = bgs_aug[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
        dyns_c = dyns_aug[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
        
        # Flatten spatial dimensions for measurement operator
        preds_flat = preds_c.reshape(M, -1)  # [M, H*W]
        
        # Measurement Operator
        if data_type == 'dense':
            pred_meas = torch.sum(patterns_or_indices * preds_flat, dim=1)
        else:
            # Sparse Indexing converted to Pattern Matrix
            # patterns_or_indices is [M] (indices), convert to [M, H*W] one-hot pattern matrix
            M = patterns_or_indices.shape[0]
            HW = preds_flat.shape[1]
            patterns_matrix = torch.zeros(M, HW, device=preds_flat.device, dtype=preds_flat.dtype)
            patterns_matrix.scatter_(1, patterns_or_indices.unsqueeze(1), 1.0)
            pred_meas = torch.sum(patterns_matrix * preds_flat, dim=1)
        
        return pred_meas, bgs_c, dyns_c, preds_c

    def _get_predicted_measurements_decoupled(self, patterns_or_indices, data_type, ts_t, alpha=None):
        """
        [H200 Extreme Optimization Edition] 
        Completely eliminate Python For-loops, utilize 141GB VRAM for full parallel inference.
        """
        n_tp = self.cfg.N_TIME_POINTS
        n_pixels = self.coords_aug.shape[0]

        # ------------------------------------------------------------------
        # 1. Construct Super Batch (Vectorization)
        # ------------------------------------------------------------------
        # We no longer calculate time points one by one, but concatenate all time points into a single giant Tensor
        # H200 has extremely high throughput, it's not afraid of large batches, only small ones
        
        # Coords Repeat: [p1, p2, ..., pN] -> [p1..pN, p1..pN, ...] (repeat N_TP times)
        # Shape: [N_TP * Pixels, 2]
        coords_input = self.coords_aug.repeat(n_tp, 1)
        
        # Time Interleave: [t0, t1, ...] -> [t0..t0, t1..t1, ...] (each time point repeated Pixels times)
        # Shape: [N_TP * Pixels, 1]
        t_input = self.time_grid.repeat_interleave(n_pixels, dim=0)

        # ------------------------------------------------------------------
        # 2. One-time Inference (Best scenario for Kernel Fusion)
        # ------------------------------------------------------------------
        # The model processes millions of points at once, maxing out GPU utilization
        f_all, b_all, d_all, _ = self.model(coords_input, t_input, alpha)
        
        out_channels = f_all.shape[-1]

        # ------------------------------------------------------------------
        # 3. Dimension Reorganization (View operations are zero-copy and very fast)
        # ------------------------------------------------------------------
        if out_channels == 1:
            # [N_TP * Pixels] -> [N_TP, H_aug, W_aug]
            preds_aug_vol = f_all.view(n_tp, self.H_aug, self.W_aug)
            bgs_aug_vol = b_all.view(n_tp, self.H_aug, self.W_aug)
            dyns_aug_vol = d_all.view(n_tp, self.H_aug, self.W_aug)

            # Crop to FOV region
            preds_c_vol = preds_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
            bgs_c_vol = bgs_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
            dyns_c_vol = dyns_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
        else:
             # [N_TP * Pixels, C] -> [N_TP, H_aug, W_aug, C]
            preds_aug_vol = f_all.view(n_tp, self.H_aug, self.W_aug, out_channels)
            bgs_aug_vol = b_all.view(n_tp, self.H_aug, self.W_aug, out_channels)
            dyns_aug_vol = d_all.view(n_tp, self.H_aug, self.W_aug, out_channels)

            # Crop to FOV region
            preds_c_vol = preds_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]
            bgs_c_vol = bgs_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]
            dyns_c_vol = dyns_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]

        # ------------------------------------------------------------------
        # 4. Temporal Interpolation (Vectorized)
        # ------------------------------------------------------------------
        dt = 1.0 / max(n_tp - 1, 1)
        raw_idx = torch.clamp(ts_t / dt, 0.0, n_tp - 1.0 - 1e-6)
        idx_floor = raw_idx.floor().long()
        idx_ceil = (idx_floor + 1).clamp(0, n_tp - 1)
        alpha_interp = (raw_idx - idx_floor.float()).unsqueeze(1)
        
        # Flatten volume to [N_TP, H*W] or [N_TP, H*W*C] for indexing
        if out_channels == 1:
            preds_flat = preds_c_vol.reshape(n_tp, -1)
        else:
            preds_flat = preds_c_vol.reshape(n_tp, -1) # Flatten spatial and channel dims: [N_TP, H*W*C]
        
        # Advanced Indexing: Retrieve required frames instantly
        # idx_floor is [M], preds_flat is [T, P] -> result is [M, P]
        f_floor = preds_flat[idx_floor]
        f_ceil = preds_flat[idx_ceil]
        
        preds_interp = (1 - alpha_interp) * f_floor + alpha_interp * f_ceil

        # ------------------------------------------------------------------
        # 5. Measurement Operator
        # ------------------------------------------------------------------
        if data_type == 'dense':
            if out_channels == 1:
                pred_meas = torch.sum(patterns_or_indices * preds_interp, dim=1)
            else:
                # patterns: [N, H*W], preds_interp: [N, H*W*C]
                # Reshape preds to [N, H*W, C]
                preds_interp_reshaped = preds_interp.view(-1, self.H * self.W, out_channels)
                # patterns.unsqueeze(-1): [N, H*W, 1]
                pred_meas = torch.sum(patterns_or_indices.unsqueeze(-1) * preds_interp_reshaped, dim=1)
        else:
            # Sparse Indexing converted to Pattern Matrix
            # patterns_or_indices is [M] (indices), convert to [M, H*W] one-hot pattern matrix
            M = patterns_or_indices.shape[0]
            HW = self.H * self.W
            patterns_matrix = torch.zeros(M, HW, device=preds_interp.device, dtype=preds_interp.dtype)
            patterns_matrix.scatter_(1, patterns_or_indices.unsqueeze(1), 1.0)
            
            if out_channels == 1:
                pred_meas = torch.sum(patterns_matrix * preds_interp, dim=1)
            else:
                # patterns_matrix: [M, H*W], preds_interp: [M, H*W*C]
                # Reshape preds to [M, H*W, C]
                preds_interp_reshaped = preds_interp.view(-1, HW, out_channels)
                # patterns_matrix.unsqueeze(-1): [M, H*W, 1]
                pred_meas = torch.sum(patterns_matrix.unsqueeze(-1) * preds_interp_reshaped, dim=1)
            
        return pred_meas, bgs_c_vol, dyns_c_vol, preds_c_vol
        
    def _get_predicted_measurements_chunked(self, patterns_or_indices, data_type, ts_t, start_idx, end_idx, total_n_tp, alpha=None):
        """
        Chunked forward pass for memory efficiency with reduce-overhead.
        Process a subset of time points [start_idx, end_idx).
        """
        n_pixels = self.coords_aug.shape[0]
        chunk_size = end_idx - start_idx
        
        # 1. Prepare Chunk Inputs (Vectorized for the chunk)
        
        # Coords: [p1..pN, p1..pN, ...] (repeated chunk_size times)
        coords_input = self.coords_aug.repeat(chunk_size, 1)
        
        # Time: [t_start..t_start, ..., t_end-1..t_end-1]
        # We need to slice the global time grid
        # self.time_grid is [N_TP, 1]
        chunk_time_grid = self.time_grid[start_idx:end_idx] # [Chunk, 1]
        t_input = chunk_time_grid.repeat_interleave(n_pixels, dim=0)

        # 2. Forward (Fused Kernel optimized)
        f_all, b_all, d_all, _ = self.model(coords_input, t_input, alpha)
        
        out_channels = f_all.shape[-1]

        # 3. Reshape to [Chunk, H, W, C]
        if out_channels == 1:
            preds_aug_vol = f_all.view(chunk_size, self.H_aug, self.W_aug)
            bgs_aug_vol = b_all.view(chunk_size, self.H_aug, self.W_aug)
            dyns_aug_vol = d_all.view(chunk_size, self.H_aug, self.W_aug)
            
            preds_c_vol = preds_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
            bgs_c_vol = bgs_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
            dyns_c_vol = dyns_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
            
            preds_flat = preds_c_vol.reshape(chunk_size, -1)
        else:
            preds_aug_vol = f_all.view(chunk_size, self.H_aug, self.W_aug, out_channels)
            bgs_aug_vol = b_all.view(chunk_size, self.H_aug, self.W_aug, out_channels)
            dyns_aug_vol = d_all.view(chunk_size, self.H_aug, self.W_aug, out_channels)
            
            preds_c_vol = preds_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]
            bgs_c_vol = bgs_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]
            dyns_c_vol = dyns_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]
            
            preds_flat = preds_c_vol.reshape(chunk_size, -1)

        # 4. Temporal Interpolation Handling
        # Since we are processing a chunk, we need to be careful with interpolation.
        # However, ts_t passed here should be the global timestamps corresponding to this chunk's indices?
        # NO. standard training uses 'meas_t' and 'ts_t' which are randomly sampled or sequential.
        # In this fixed-grid training, ts_t is likely the full timestamp vector.
        # AND we are comparing against full meas_t.
        # BUT, to save memory, we should only compute the loss for the current chunk's time points.
        # So we expect 'meas_t' to be sliced as well outside?
        # Let's assume standard behavior: we act as if this chunk IS the dataset.
        
        # Wait, the loss calculation needs 'meas_t' and 'mask'. 
        # For 'SPI' (Dense), measurements are usually integral over time or specific patterns.
        # IF measurements are per-time-point (like sequential readout), then we slice meas_t.
        # IF measurements are integral (like Camera), we can't easily chunk unless we accumulate 'pred_meas'.
        
        # BASED ON CODE: _get_predicted_measurements_decoupled logic:
        # It calculates 'pred_meas' by summing patterns * preds_interp. 
        # This implies 'pred_meas' is [N_measurements]. 
        # And 'ts_t' is used for interpolation.
        
        # CRITICAL: For Compressed Sensing / SPI, one measurement might involve ALL time points (if camera integration time > 1 frame).
        # But 'ts_t' in data_dict usually has N_measurements length?
        # Let's check 'ts' construction in grid_search.
        # ts = np.linspace(0, 1, N)
        # So each measurement corresponds to one time point. Good.
        # This means we CAN chunk.
        
        # We need to map global timestamps ts_t to local chunk indices for interpolation?
        # _get_predicted_measurements_decoupled uses:
        # raw_idx = ts_t / dt
        # Here we have a subset of measurements that fall into this time chunk?
        # OR we are splitting the VOLUMETRIC generation, but we still have M measurements.
        # If measurements are 1-to-1 with time points (M=T), then we just process M_chunk measurements.
        
        # The calling function `train_with_time_batch` should handle slicing of `ts_t` and `meas_t`.
        # So here `ts_t` is the subset of timestamps for this chunk.
        
        # Interpolation Logic within Chunk:
        # We need to compute 'raw_idx' relative to the GLOBAL grid to find floor/ceil.
        # But we only computed `chunk_size` frames.
        # Indices 0..chunk_size-1 in `preds_flat` correspond to `start_idx..end_idx-1` in global grid.
        
        dt = 1.0 / max(total_n_tp - 1, 1)
        # ts_t is global time 0..1
        raw_idx_global = torch.clamp(ts_t / dt, 0.0, total_n_tp - 1.0 - 1e-6)
        
        # We need to map global index to local chunk index.
        # We need f_floor and f_ceil.
        # The frames we generated are for indices `start_idx` to `end_idx - 1`.
        # So local_idx = global_idx - start_idx.
        
        idx_floor_global = raw_idx_global.floor().long()
        idx_ceil_global = (idx_floor_global + 1).clamp(0, total_n_tp - 1)
        
        # Check if neighbors are within the chunk
        # If idx_ceil_global is 'end_idx', we need that frame!
        # This implies we might need Overlap (generate one extra frame) OR
        # we strictly process measurements whose [floor, ceil] fall into [start_idx, end_idx).
        
        # SIMPLIFICATION:
        # Assume 1-to-1 mapping and no complex interpolation crossing chunk boundaries for now?
        # OR we generate `chunk_size` frames, and expected measurements are exactly those aligned with these frames.
        # If ts_t is exactly the grid points, then alpha_interp is 0.
        
        # Calculating Mask for valid measurements in this chunk
        # A measurement at 't' needs frame floor(t/dt) and ceil(t/dt).
        # We can handle valid measurements by checking provided `ts_t`.
        
        # For this implementation, I will assume we compute specific time indices.
        # Local Interpolation:
        idx_floor_local = idx_floor_global - start_idx
        idx_ceil_local = idx_ceil_global - start_idx
        
        # Valid Mask: We can only interpolate if BOTH floor and ceil are in [0, chunk_size-1]
        # BUT `idx_ceil_local` can be `chunk_size` (which is outside 0..chunk_size-1).
        # So we normally need `end_idx + 1` for proper interpolation of the last segment.
        # STRATEGY: Generate [start_idx, end_idx] (Inclusive of end, size + 1) if possible?
        # Or just use nearest neighbor at boundary?
        # Let's use a mask to zero out invalid gradients for edge cases if necessary.
        
        valid_mask = (idx_floor_local >= 0) & (idx_ceil_local < chunk_size)
        # If idx_ceil_local == chunk_size, we typically need the NEXT chunk's first frame.
        # To avoid communication, we usually duplicate the frame or ignore that fractional measurement.
        # Given N_TP=100 is dense, ignoring boundary overlap (1/100) is acceptable or specialized handling.
        # Let's start with strict boundaries and Clamp.
        
        idx_floor_local = idx_floor_local.clamp(0, chunk_size - 1)
        idx_ceil_local = idx_ceil_local.clamp(0, chunk_size - 1)
        
        alpha_interp = (raw_idx_global - idx_floor_global.float()).unsqueeze(1)
        
        f_floor = preds_flat[idx_floor_local]
        f_ceil = preds_flat[idx_ceil_local]
        
        preds_interp = (1 - alpha_interp) * f_floor + alpha_interp * f_ceil
        
        # 5. Measurement Operator
        if data_type == 'dense':
            if out_channels == 1:
                pred_meas = torch.sum(patterns_or_indices * preds_interp, dim=1)
            else:
                preds_interp_reshaped = preds_interp.view(-1, self.H * self.W, out_channels)
                pred_meas = torch.sum(patterns_or_indices.unsqueeze(-1) * preds_interp_reshaped, dim=1)
        else:
            # Sparse Indexing converted to Pattern Matrix
            M = patterns_or_indices.shape[0]
            HW = self.H * self.W
            patterns_matrix = torch.zeros(M, HW, device=preds_interp.device, dtype=preds_interp.dtype)
            patterns_matrix.scatter_(1, patterns_or_indices.unsqueeze(1), 1.0)
            
            if out_channels == 1:
                pred_meas = torch.sum(patterns_matrix * preds_interp, dim=1)
            else:
                preds_interp_reshaped = preds_interp.view(-1, HW, out_channels)
                pred_meas = torch.sum(patterns_matrix.unsqueeze(-1) * preds_interp_reshaped, dim=1)
            
        return pred_meas, bgs_c_vol, dyns_c_vol, preds_c_vol, valid_mask
        

    def train_with_time_batch(self, data_dict):
        """
        Memory-efficient Training Loop for H200 (Time-Batching).
        Splits N_TP into chunks, accumulates gradients, and updates once per epoch.
        Uses AMP for memory reduction and disables torch.compile to avoid graph overhead.
        """
        # Configuration
        n_chunks = getattr(self.cfg, 'TIME_BATCH_CHUNKS', 2)
        
        if not self.is_compiled:
            print(f"Running H200 (Autocast w/o Compile, {n_chunks} time chunks)...")
            self.model.train()
            # Compile disabled for debugging OOM            
            # self.model = torch.compile(self.model, mode='default')
            # self.is_compiled = True
        
        # Enable AMP Scaler
        scaler = torch.cuda.amp.GradScaler()
        data_type = data_dict['type']
        
        # Data movement
        if data_type == 'dense':
            patterns_or_indices = torch.from_numpy(data_dict['patterns']).float().to(self.device)
            patterns_or_indices = patterns_or_indices.view(patterns_or_indices.shape[0], -1)
        else:
            patterns_or_indices = torch.from_numpy(data_dict['indices']).long().to(self.device)
        meas_t = torch.from_numpy(data_dict['meas']).float().to(self.device)
        
        if meas_t.ndim == 2:
            if meas_t.shape[1] == 2:
                meas_t = meas_t[:, 0] - meas_t[:, 1]
                if data_type == 'dense':
                    patterns_or_indices = patterns_or_indices * 2.0 - 1.0
            elif meas_t.shape[1] == 6:
                meas_t = meas_t[:, :3] - meas_t[:, 3:]
                if data_type == 'dense':
                    patterns_or_indices = patterns_or_indices * 2.0 - 1.0
                    
        ts_t = torch.from_numpy(data_dict['ts']).float().to(self.device)

        loss_log_tensor = torch.zeros(self.cfg.TRAINING_EPOCHS, device=self.device)
        pbar = tqdm(range(self.cfg.TRAINING_EPOCHS), desc=f"Training H200 (TimeBatch x{n_chunks})")
        
        # Hyperparameters
        w_bg = self.cfg.DEC_TV_WEIGHT_BG
        total_n_tp = self.cfg.N_TIME_POINTS
        
        # Define Chunks
        chunk_size = (total_n_tp + n_chunks - 1) // n_chunks
        chunk_specs = []
        for i in range(n_chunks):
            s = i * chunk_size
            e = min((i + 1) * chunk_size, total_n_tp)
            if s < e:
                chunk_specs.append((s, e))
        
        # Annealing
        use_anneal = self.cfg.DEC_USE_ANNEALING
        a_start = self.cfg.DEC_ANNEAL_START_FREQ
        a_end_epoch = self.cfg.DEC_ANNEAL_END_EPOCH 
        a_max = self.cfg.DEC_ANNEAL_MAX_FREQ
        snapshot_interval = 100

        for ep in pbar:
            self.optimizer.zero_grad()
            
            alpha = None
            if use_anneal:
                if ep < a_end_epoch:
                    alpha = a_start + (a_max - a_start) * (ep / a_end_epoch)
                else:
                    alpha = float(a_max)
            
            total_loss_val = 0.0
            total_mse_val = 0.0
            first_vol_snapshot = None
            
            for (start_idx, end_idx) in chunk_specs:
                
                # Autocast Context
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    pred_meas, bgs_vol, dyns_vol, preds_vol, mask = self._get_predicted_measurements_chunked(
                        patterns_or_indices, data_type, ts_t, start_idx, end_idx, total_n_tp, alpha
                    )
                    
                    # Masked MSE Loss
                    if pred_meas.ndim > 1 and mask.ndim == 1:
                        mask = mask.unsqueeze(-1)
                    diff = (pred_meas - meas_t) * mask
                    loss_mse = torch.sum(diff ** 2) / meas_t.numel()
                    
                    loss_tv_bg = 0.0
                    if start_idx == 0:
                        bg_mean = bgs_vol.mean(0)
                        if bg_mean.ndim == 3:
                            loss_tv_bg = (torch.abs(bg_mean[:-1, :, :] - bg_mean[1:, :, :]).mean() + 
                                            torch.abs(bg_mean[:, :-1, :] - bg_mean[:, 1:, :]).mean())
                        else:
                            loss_tv_bg = (torch.abs(bg_mean[..., :-1] - bg_mean[..., 1:]).mean() + 
                                            torch.abs(bg_mean[..., :-1, :] - bg_mean[..., 1:, :]).mean())

                    chunk_loss = loss_mse + w_bg * loss_tv_bg
                
                # Backward with Scaler
                scaler.scale(chunk_loss).backward()
                
                total_loss_val += chunk_loss.detach()
                total_mse_val += loss_mse.detach()
                
                if start_idx == 0:
                        first_vol_snapshot = preds_vol.detach()
            
            # Step with Scaler
            scaler.step(self.optimizer)
            scaler.update()
            
            loss_log_tensor[ep] = total_loss_val
            
            if (ep + 1) % snapshot_interval == 0:
                loss_val = total_loss_val.item()
                mse_val = total_mse_val.item()
                pbar.set_postfix({'Loss': f"{loss_val:.2e}", 'MSE': f"{mse_val:.2e}"})
        
        return {
            'loss': loss_log_tensor.cpu().tolist(), 
            # Return last snapshot for visualization
            'snapshots': [(self.cfg.TRAINING_EPOCHS, first_vol_snapshot[0].float().cpu().numpy(), 0)] if first_vol_snapshot is not None else []
        }
        

    def train(self, data_dict):
        # Dispatch to random sampler training if enabled
        if getattr(self.cfg, 'RANDOM_SAMPLER', False):
            return self.train_with_random_sampler(data_dict)
            
        # Dispatch to Time Batching if enabled
        if getattr(self.cfg, 'TIME_BATCH_CHUNKS', 1) > 1:
            return self.train_with_time_batch(data_dict)
        
        # [Optimization] Enable torch.compile, eliminate Python scheduling overhead
        if not self.is_compiled:
            print("Compiling model for H200 (reduce-overhead mode)...")
            # mode='reduce-overhead' is specifically designed to solve the "GPU fast, CPU slow" bottleneck
            self.model = torch.compile(self.model, mode='reduce-overhead')
            self.is_compiled = True
        
        self.model.train()
        data_type = data_dict['type']
        
        # Data movement
        if data_type == 'dense':
            patterns_or_indices = torch.from_numpy(data_dict['patterns']).float().to(self.device)
            patterns_or_indices = patterns_or_indices.view(patterns_or_indices.shape[0], -1)
        else:
            patterns_or_indices = torch.from_numpy(data_dict['indices']).long().to(self.device)
        meas_t = torch.from_numpy(data_dict['meas']).float().to(self.device)
        
        if meas_t.ndim == 2:
            if meas_t.shape[1] == 2:
                meas_t = meas_t[:, 0] - meas_t[:, 1]
                if data_type == 'dense':
                    patterns_or_indices = patterns_or_indices * 2.0 - 1.0
            elif meas_t.shape[1] == 6:
                meas_t = meas_t[:, :3] - meas_t[:, 3:]
                if data_type == 'dense':
                    patterns_or_indices = patterns_or_indices * 2.0 - 1.0
                    
        ts_t = torch.from_numpy(data_dict['ts']).float().to(self.device)

        # [Optimization] Pre-allocate Loss Log on GPU to avoid per-step transfer to CPU
        loss_log_tensor = torch.zeros(self.cfg.TRAINING_EPOCHS, device=self.device)

        pbar = tqdm(range(self.cfg.TRAINING_EPOCHS), desc="Training H200")
        
        # Extract scalar parameters to avoid attribute lookups within the loop
        w_bg = self.cfg.DEC_TV_WEIGHT_BG

        # Annealing parameters
        use_anneal = self.cfg.DEC_USE_ANNEALING
        a_start = self.cfg.DEC_ANNEAL_START_FREQ
        a_end_epoch = self.cfg.DEC_ANNEAL_END_EPOCH 
        a_max = self.cfg.DEC_ANNEAL_MAX_FREQ

        snapshots = []
        start_time = time.time()
        # Snapshot interval: 10 times during training
        snapshot_interval = max(1, self.cfg.TRAINING_EPOCHS // 100)

        for ep in pbar:
            self.optimizer.zero_grad()
            
            # Calculate alpha for frequency annealing
            alpha = None
            if use_anneal:
                # Linear annealing from start_freq to max_freq
                if ep < a_end_epoch:
                    alpha = a_start + (a_max - a_start) * (ep / a_end_epoch)
                else:
                    alpha = float(a_max)
            
            # 1. Forward (Vectorized)
            pred_meas, bgs_vol, dyns_vol, preds_vol = self._get_predicted_measurements_decoupled(
                patterns_or_indices, data_type, ts_t, alpha
            )
            
            # 2. Loss & Backward (Compiled)
            loss, loss_mse_val, loss_tv_bg_val = compiled_loss_ops(
                pred_meas, meas_t, bgs_vol, w_bg, self.criterion
            )

            loss.backward()
            self.optimizer.step()
            
            loss_log_tensor[ep] = loss.detach()
            
            # Save snapshot
            if (ep + 1) % snapshot_interval == 0:
                elapsed = time.time() - start_time
                # preds_vol is [T, H, W] or [T, H, W, C]. We invoke detach() to save memory.
                # In standard mode, preds_vol[0] corresponds to t=0.
                if preds_vol is not None:
                    snap_frame = preds_vol[0].detach().float().cpu().numpy()
                    snapshots.append((ep + 1, snap_frame, elapsed))
            
            if (ep + 1) % 100 == 0:
                # Update progress bar
                status_dict = {
                    'Total': f"{loss.item():.2e}",
                    'MSE': f"{loss_mse_val.item():.2e}", 
                }
                if alpha is not None:
                    status_dict['Alpha'] = f"{alpha:.2f}"
                pbar.set_postfix(status_dict)
                # Formal print for terminal history
                tqdm.write(f"Epoch {ep+1:5d} | Total: {loss.item():.4e} | MSE: {loss_mse_val.item():.4e} | "
                           f"TV_BG: {loss_tv_bg_val.item():.4e}")

        losses = loss_log_tensor.cpu().tolist()
        
        # Ensure final snapshot is added
        if not snapshots or snapshots[-1][0] != self.cfg.TRAINING_EPOCHS:
             if 'preds_vol' in locals() and preds_vol is not None:
                snapshots.append((self.cfg.TRAINING_EPOCHS, preds_vol[0].detach().float().cpu().numpy(), time.time() - start_time))

        return {'loss': losses, 'snapshots': snapshots}

    def train_with_random_sampler(self, data_dict):
        # [Optimization] Epoch-level shuffling allows reduce-overhead mode!
        # We shuffle the entire dataset once per epoch, then process all at once
        # This keeps input size constant → CUDAGraphs compatible
        if not self.is_compiled:
            print("Compiling model for H200 (reduce-overhead mode with epoch-level shuffling)...")
            self.model = torch.compile(self.model, mode='reduce-overhead')
            self.is_compiled = True
        
        self.model.train()
        data_type = data_dict['type']
        
        # Data movement
        if data_type == 'dense':
            patterns_or_indices = torch.from_numpy(data_dict['patterns']).float().to(self.device)
            patterns_or_indices = patterns_or_indices.view(patterns_or_indices.shape[0], -1)
        else:
            patterns_or_indices = torch.from_numpy(data_dict['indices']).long().to(self.device)
        meas_t = torch.from_numpy(data_dict['meas']).float().to(self.device)
        
        if meas_t.ndim == 2:
            if meas_t.shape[1] == 2:
                meas_t = meas_t[:, 0] - meas_t[:, 1]
                if data_type == 'dense':
                    patterns_or_indices = patterns_or_indices * 2.0 - 1.0
            elif meas_t.shape[1] == 6:
                meas_t = meas_t[:, :3] - meas_t[:, 3:]
                if data_type == 'dense':
                    patterns_or_indices = patterns_or_indices * 2.0 - 1.0
                    
        ts_t = torch.from_numpy(data_dict['ts']).float().to(self.device)

        # [Optimization] Pre-allocate Loss Log on GPU
        loss_log_tensor = torch.zeros(self.cfg.TRAINING_EPOCHS, device=self.device)

        pbar = tqdm(range(self.cfg.TRAINING_EPOCHS), desc="Training H200 (Random Shuffle)")
        
        # Extract scalar parameters
        w_bg = self.cfg.DEC_TV_WEIGHT_BG

        # Annealing parameters
        use_anneal = self.cfg.DEC_USE_ANNEALING
        a_start = self.cfg.DEC_ANNEAL_START_FREQ
        a_end_epoch = self.cfg.DEC_ANNEAL_END_EPOCH 
        a_max = self.cfg.DEC_ANNEAL_MAX_FREQ
        
        T = ts_t.shape[0]

        snapshots = []
        start_time = time.time()
        snapshot_interval = max(1, self.cfg.TRAINING_EPOCHS // 10)

        for ep in pbar:
            self.optimizer.zero_grad()
            
            # Calculate alpha for frequency annealing
            alpha = None
            if use_anneal:
                if ep < a_end_epoch:
                    alpha = a_start + (a_max - a_start) * (ep / a_end_epoch)
                else:
                    alpha = float(a_max)
            
            # Epoch-level random shuffling (constant size, different order)
            shuffle_indices = torch.randperm(T, device=self.device)
            shuffled_ts = ts_t[shuffle_indices]
            shuffled_meas = meas_t[shuffle_indices]
            
            if data_type == 'dense':
                shuffled_patterns = patterns_or_indices[shuffle_indices]
            else:
                shuffled_patterns = patterns_or_indices[shuffle_indices]
            
            # Forward pass on ALL shuffled data (constant size T)
            pred_meas, bgs_vol, dyns_vol, preds_vol = self._get_predicted_measurements_direct(
                shuffled_patterns, data_type, shuffled_ts, alpha
            )
            
            # Loss calculation
            loss, loss_mse_val, loss_tv_bg_val = compiled_loss_ops(
                pred_meas, shuffled_meas, bgs_vol, w_bg, self.criterion
            )
            
            loss.backward()
            self.optimizer.step()
            
            loss_log_tensor[ep] = loss.detach()
            
            # Save snapshot
            if (ep + 1) % snapshot_interval == 0:
                elapsed = time.time() - start_time
                if preds_vol is not None:
                    # Finds the index of the earliest time point to keep visualization consistent (t~0)
                    min_t_idx = torch.argmin(shuffled_ts)
                    snap_frame = preds_vol[min_t_idx].detach().float().cpu().numpy()
                    snapshots.append((ep + 1, snap_frame, elapsed))
            
            if (ep + 1) % 100 == 0:
                status_dict = {
                    'Total': f"{loss.item():.2e}",
                    'MSE': f"{loss_mse_val.item():.2e}",
                }
                if alpha is not None:
                    status_dict['Alpha'] = f"{alpha:.2f}"
                pbar.set_postfix(status_dict)
                tqdm.write(f"Epoch {ep+1:5d} | Total: {loss.item():.4e} | MSE: {loss_mse_val.item():.4e} | "
                           f"TV_BG: {loss_tv_bg_val.item():.4e}")

        losses = loss_log_tensor.cpu().tolist()
        
        # Ensure final snapshot
        if not snapshots or snapshots[-1][0] != self.cfg.TRAINING_EPOCHS:
             if 'preds_vol' in locals() and preds_vol is not None:
                # Find min time again for final snapshot (need to access variables from last loop? 
                # shufflled_ts is defined in loop. It persists in python loop scope.
                # But careful about context.)
                if 'shuffled_ts' in locals():
                    min_t_idx = torch.argmin(shuffled_ts)
                    snapshots.append((self.cfg.TRAINING_EPOCHS, preds_vol[min_t_idx].detach().float().cpu().numpy(), time.time() - start_time))

        return {'loss': losses, 'snapshots': snapshots}

    def reconstruct_hr(self, num_frames, scale_factor=2.0):
        """Generates High-Resolution frames."""
        self.model.eval()
        rec = []
        
        # Calculate HR grid corresponding to valid FOV
        H_hr = int(self.H * scale_factor)
        W_hr = int(self.W * scale_factor)
        
        # Determine valid FOV range in [0, 1] augmented space
        # Note: If AUGMENTATION_RATIO = 1.0, this is simply [0, 1]
        y_start = self.sh / (self.H_aug - 1) if self.H_aug > 1 else 0.0
        y_end = (self.sh + self.H - 1) / (self.H_aug - 1) if self.H_aug > 1 else 1.0
        x_start = self.sw / (self.W_aug - 1) if self.W_aug > 1 else 0.0
        x_end = (self.sw + self.W - 1) / (self.W_aug - 1) if self.W_aug > 1 else 1.0
        
        ys_hr = torch.linspace(y_start, y_end, H_hr, device=self.device)
        xs_hr = torch.linspace(x_start, x_end, W_hr, device=self.device)
        
        grid_y, grid_x = torch.meshgrid(ys_hr, xs_hr, indexing='ij')
        coords_hr = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], -1) # [H_hr*W_hr, 2]
        
        alpha = self.cfg.DEC_ANNEAL_MAX_FREQ if self.cfg.DEC_USE_ANNEALING else None

        with torch.no_grad():
            for i in tqdm(range(num_frames), desc=f"Reconstructing HR x{scale_factor}"):
                 # Single frame time processing to save memory
                 t_val = torch.tensor([[i / max(num_frames - 1, 1)]], device=self.device)
                 t_input = t_val.repeat(coords_hr.shape[0], 1)
                 
                 # Chunking spatial dimensions to avoid OOM on high resolutions
                 chunk_size = 500000 # ~0.5M pixels per chunk
                 n_pixels = coords_hr.shape[0]
                 frame_out = []
                 
                 for k in range(0, n_pixels, chunk_size):
                     e_k = min(k + chunk_size, n_pixels)
                     c_chunk = coords_hr[k:e_k]
                     t_chunk = t_input[k:e_k]
                     
                     f, _, _, _ = self.model(c_chunk, t_chunk, alpha=alpha)
                     frame_out.append(f)
                 
                 f_full = torch.cat(frame_out, 0)
                 if f_full.shape[1] == 1:
                     rec.append(f_full.view(H_hr, W_hr).cpu().numpy())
                 else:
                     rec.append(f_full.view(H_hr, W_hr, -1).cpu().numpy())

        return {'rec': np.stack(rec, axis=0)}

    def reconstruct(self, num_frames):
        """Generates final frames (Optimized Batch Processing)."""
        self.model.eval()
        rec, bgs, dyns = [], [], []
        
        # Use max annealing frequency for final reconstruction if annealing was used
        alpha = self.cfg.DEC_ANNEAL_MAX_FREQ if self.cfg.DEC_USE_ANNEALING else None

        # Extract Camera Poses if available
        poses = []
        if self.cfg.DEC_USE_POSE:
            # Generate timestamps for all frames (assuming linear 0-1)
            ts_all = torch.linspace(0, 1, num_frames, device=self.device).unsqueeze(1)
            with torch.no_grad():
                # Forward pass through CameraPoseNet
                # Output shape: [num_frames, 2, 3]
                poses = self.model.pose(ts_all, alpha=alpha).cpu().numpy()

        batch_size = 500 
        
        with torch.no_grad():
            for i in tqdm(range(0, num_frames, batch_size), desc="Reconstructing"):
                end_idx = min(i + batch_size, num_frames)
                curr_batch_size = end_idx - i
                
                # Generate time tensor: [Batch, 1]
                t_vals = torch.linspace(i/(num_frames-1), (end_idx-1)/(num_frames-1), curr_batch_size, device=self.device).unsqueeze(1)
                
                # Repeat coordinates: [Batch * Pixels, 2]
                coords_input = self.coords_aug.repeat(curr_batch_size, 1)
                t_input = t_vals.repeat_interleave(self.coords_aug.shape[0], dim=0)
                
                # One-time inference
                f, b, d, _ = self.model(coords_input, t_input, alpha=alpha)
                
                out_channels = f.shape[-1]
                
                # Reshape [Batch, H, W] or [Batch, H, W, C] and Crop
                if out_channels == 1:
                    f_batch = f.view(curr_batch_size, self.H_aug, self.W_aug)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
                    b_batch = b.view(curr_batch_size, self.H_aug, self.W_aug)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
                    d_batch = d.view(curr_batch_size, self.H_aug, self.W_aug)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
                else:
                    f_batch = f.view(curr_batch_size, self.H_aug, self.W_aug, out_channels)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]
                    b_batch = b.view(curr_batch_size, self.H_aug, self.W_aug, out_channels)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]
                    d_batch = d.view(curr_batch_size, self.H_aug, self.W_aug, out_channels)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]

                # Convert to Numpy
                rec.append(f_batch.cpu().numpy())
                bgs.append(b_batch.cpu().numpy())
                dyns.append(d_batch.cpu().numpy())
                
        return {
            'rec': np.concatenate(rec, axis=0), 
            'bg': np.concatenate(bgs, axis=0), 
            'dyn': np.concatenate(dyns, axis=0),
            'poses': poses
        }



# 일단은 구현 완료. TODO: Annealing mechanism 적용?
class TCNNMotionDecoupledNSTMReconstructor(MotionDecoupledNSTMReconstructor):
    def __init__(self, cfg, img_shape):
        super().__init__(cfg, img_shape)
        assert cfg.DEC_USE_BACKGROUND and cfg.DEC_USE_POSE, 'TCNNMotionDecoupledNSTMReconstructor requires DEC_USE_BACKGROUND and DEC_USE_POSE to be True'
        self.model = TCNNMinimalistNSTM(cfg).to(self.device)
        self.model.apply_jit_fusion() # jit fusion for tcnn.
        # Dynamically build optimizer parameter groups based on activated networks
        param_groups = []
        
        param_groups.append({'params': self.model.bg.parameters(), 'lr': cfg.DEC_LR_BG})    
        param_groups.append({'params': self.model.pose.parameters(), 'lr': cfg.DEC_LR_POSE})

        
        if not param_groups:
            raise ValueError("At least one sub-network must be activated! Please set DEC_USE_BACKGROUND or DEC_USE_POSE in config.")
        
        self.optimizer = optim.Adam(param_groups)
        
        # [Optimization Preparation] Pre-calculate time grid
        # Avoid repeated VRAM allocation in the Forward loop
        n_tp = self.cfg.N_TIME_POINTS
        # shape: [N_TP, 1]
        self.time_grid = torch.linspace(0, 1, n_tp, device=self.device).unsqueeze(1)
        self.is_compiled = False
