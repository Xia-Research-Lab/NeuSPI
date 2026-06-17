import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from utils.config import Config
from .spi_reconstructor import SPIReconstructor
from utils.loss_ops import calculate_st_tv_loss
from .networks.standard_nets import SpaceTimeMLP

@torch.compile(mode='reduce-overhead')
def compiled_nstm_loss(pred_meas, meas_t, vol, tv_weight, criterion):
    # MSE Loss
    loss_mse = criterion(pred_meas, meas_t)
    
    # Spatiotemporal TV Loss
    loss_tv = calculate_st_tv_loss(vol)
    
    # Total Loss
    total_loss = loss_mse + tv_weight * loss_tv
    
    return total_loss, loss_mse, loss_tv

# ==========================================
# 2. Fix alpha passing in Reconstructor
# ==========================================
class StandardNSTMReconstructor(SPIReconstructor):
    def __init__(self, cfg: Config, img_shape):
        super().__init__(cfg, img_shape)
        self.model = SpaceTimeMLP(img_shape, cfg).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=cfg.STD_NSTM_LR)
        
        # coords_aug is already in [0, 1] range, convert directly to [-1, 1]
        # Consistent with conversion in MinimalistNSTM forward of decoupled version
        self.coords_norm = self.coords_aug * 2.0 - 1.0
        
        n_tp = getattr(self.cfg, 'N_TIME_POINTS', 10)
        self.time_grid = torch.linspace(0, 1, n_tp, device=self.device).unsqueeze(1)
        self.is_compiled = False

    def _predict_optimized(self, patterns_indices, data_type, ts_t, alpha=None):
        n_tp = self.time_grid.shape[0]
        n_pix = self.coords_norm.shape[0]
        
        coords_in = self.coords_norm.repeat(n_tp, 1)
        t_in = self.time_grid.repeat_interleave(n_pix, dim=0)
        
        # Pass alpha parameter based on whether annealing is used
        if self.cfg.STD_NSTM_USE_ANNEALING and alpha is not None:
            f_all = self.model(coords_in, t_in, alpha)
        else:
            f_all = self.model(coords_in, t_in)
        
        if self.cfg.CHANNELS > 1:
            vol = f_all.view(n_tp, self.H_aug, self.W_aug, self.cfg.CHANNELS)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]
        else:
            vol = f_all.view(n_tp, self.H_aug, self.W_aug)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
        
        dt = 1.0 / max(n_tp - 1, 1)
        raw_idx = torch.clamp(ts_t / dt, 0.0, n_tp - 1.0 - 1e-6)
        idx_fl = raw_idx.floor().long()
        alpha_t = (raw_idx - idx_fl.float()).unsqueeze(1)
        
        flat = vol.reshape(n_tp, -1)
        interp = (1 - alpha_t) * flat[idx_fl] + alpha_t * flat[(idx_fl + 1).clamp(0, n_tp - 1)]

        if data_type == 'dense':
            # Handle multi-channel prediction
            if self.cfg.CHANNELS > 1:
                # interp: [N, H*W*C] -> reshape to [N, H*W, C]
                interp_c = interp.view(ts_t.shape[0], -1, self.cfg.CHANNELS)
                # patterns_indices: [N, H*W] -> unsqueeze to [N, H*W, 1]
                # pred: [N, C]
                pred = torch.sum(patterns_indices.unsqueeze(-1) * interp_c, dim=1)
            else:
                pred = torch.sum(patterns_indices * interp, dim=1)
        else:
            pred = torch.gather(interp, 1, patterns_indices.unsqueeze(1)).squeeze(1)
        return pred, vol

    def train(self, data_dict):
        # Enable torch.compile to eliminate Python scheduling overhead (consistent with decoupled)
        if not self.is_compiled:
            print("Compiling model for H200 (reduce-overhead mode)...")
            self.model = torch.compile(self.model, mode='reduce-overhead')
            self.is_compiled = True
        
        self.model.train()
        data_type = data_dict['type']
        
        # Data movement (consistent with decoupled)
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
        
        # Pre-allocate Loss Log on GPU to avoid per-step transfer to CPU
        loss_log_tensor = torch.zeros(self.cfg.TRAINING_EPOCHS, device=self.device)
        
        pbar = tqdm(range(self.cfg.TRAINING_EPOCHS), desc="Training H200")
        
        # Extract scalar parameters to avoid attribute lookups within the loop
        w_tv = self.cfg.STD_NSTM_TV_WEIGHT
        
        # Annealing parameters
        use_annealing = self.cfg.STD_NSTM_USE_ANNEALING
        if use_annealing:
            anneal_start = self.cfg.STD_NSTM_ANNEAL_START_FREQ
            anneal_end_epoch = self.cfg.STD_NSTM_ANNEAL_END_EPOCH
            alpha_max = self.cfg.STD_NSTM_ANNEAL_MAX_FREQ
        
        for ep in pbar:
            self.optimizer.zero_grad()
            
            # Calculate current epoch's alpha value (annealing parameter)
            if use_annealing:
                if ep < anneal_end_epoch:
                    # Linear growth: alpha grows from anneal_start to alpha_max
                    alpha_val = anneal_start + (alpha_max - anneal_start) * (ep / anneal_end_epoch)
                    alpha_tensor = torch.tensor(alpha_val, device=self.device)
                else:
                    # Use max frequency after annealing ends
                    alpha_tensor = torch.tensor(alpha_max, device=self.device)
            else:
                alpha_tensor = None
            
            # Forward (Vectorized) with alpha
            pred_meas, vol = self._predict_optimized(patterns_or_indices, data_type, ts_t, alpha_tensor)
            
            # Loss & Backward (Compiled) - Using loss function consistent with decoupled
            loss, loss_mse_val, loss_tv_val = compiled_nstm_loss(
                pred_meas, meas_t, vol, w_tv, self.criterion
            )
            
            loss.backward()
            self.optimizer.step()
            
            # Asynchronously record Loss (GPU -> GPU copy), without blocking CPU
            loss_log_tensor[ep] = loss.detach()
            
            # Synchronize only when UI refresh is needed
            if (ep + 1) % 100 == 0:
                info = {
                    'L_MSE': f"{loss_mse_val.item():.2e}", 
                    'L_TV': f"{loss_tv_val.item():.2e}"
                }
                if use_annealing and ep < anneal_end_epoch:
                    info['Alpha'] = f"{alpha_val:.2f}"
                pbar.set_postfix(info)
        
        # Retrieve Loss all at once after training
        losses = loss_log_tensor.cpu().tolist()
        
        return {'loss': losses}

    def reconstruct(self, num_frames):
        """Generates final frames (consistent batch processing with decoupled)."""
        self.model.eval()
        rec = []
        
        # Use larger batch size, consistent with decoupled
        batch_size = 500
        
        with torch.no_grad():
            for i in tqdm(range(0, num_frames, batch_size), desc="Reconstructing"):
                # Construct time points for the current batch
                end_idx = min(i + batch_size, num_frames)
                curr_batch_size = end_idx - i
                
                # Generate time tensor: [Batch, 1]
                t_vals = torch.linspace(i/(num_frames-1), (end_idx-1)/(num_frames-1), curr_batch_size, device=self.device).unsqueeze(1)
                
                # Expand coordinates and time
                c_in = self.coords_norm.repeat(curr_batch_size, 1)
                t_in = t_vals.repeat_interleave(self.coords_norm.shape[0], dim=0)
                
                # Forward inference (use max frequency during reconstruction)
                if self.cfg.STD_NSTM_USE_ANNEALING:
                    alpha_max = torch.tensor(self.cfg.STD_NSTM_ANNEAL_MAX_FREQ, device=self.device)
                    f = self.model(c_in, t_in, alpha_max)
                else:
                    f = self.model(c_in, t_in)
                
                # Reshape and crop
                if self.cfg.CHANNELS > 1:
                    img = f.view(curr_batch_size, self.H_aug, self.W_aug, self.cfg.CHANNELS)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W, :]
                else:
                    img = f.view(curr_batch_size, self.H_aug, self.W_aug)[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]
                rec.append(img.cpu().numpy())
        
        return {'rec': np.concatenate(rec, axis=0)}
