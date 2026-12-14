from abc import ABC, abstractmethod
import random

import torch
import numpy as np
from utils.config import Config
from utils.loss_ops import CharbonnierLoss
from reconstruction.networks.decoupled_nets import MinimalistNSTM

class SPIReconstructor(ABC):
    """Abstract Base Class for SPI Reconstruction Methods."""
    def __init__(self, cfg: Config, img_shape):
        self.cfg = cfg
        random.seed(cfg.SEED)
        np.random.seed(cfg.SEED)
        torch.manual_seed(cfg.SEED)
        self.H, self.W = img_shape
        self.device = cfg.DEVICE
        self.model = None # Concrete classes must initialize this
        self.optimizer = None # Concrete classes must initialize this
        self.criterion = CharbonnierLoss().to(self.device)
        self._init_augmentation_grid()

    def _init_augmentation_grid(self):
        """Pre-calculates the spatial coordinate grid for reconstruction."""
        # Determine augmented size based on ratio
        self.H_aug = int(self.H * self.cfg.AUGMENTATION_RATIO)
        self.W_aug = int(self.W * self.cfg.AUGMENTATION_RATIO)
        # Calculate crop margins to get back to original H, W
        self.sh = (self.H_aug - self.H) // 2
        self.sw = (self.W_aug - self.W) // 2
        
        # Create [0, 1] coordinate grid
        xs = torch.linspace(0, 1, self.W_aug, device=self.device)
        ys = torch.linspace(0, 1, self.H_aug, device=self.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        # Flatten to [N_pixels, 2]
        self.coords_aug = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], -1)

    def load_model(self, path):
        """Loads model weights from a checkpoint file."""
        print(f"Loading model from {path}")
        # Fix for PyTorch 2.6+ secure loading change
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        
        # Remove '_orig_mod.' prefix if present (artifact from torch.compile)
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('_orig_mod.'):
                new_state_dict[k[10:]] = v
            else:
                new_state_dict[k] = v
                
        self.model.load_state_dict(new_state_dict)
        self.model.eval()

    @abstractmethod
    def train(self, data_dict):
        """
        Main training loop.
        Args:
            data_dict: Dictionary loaded from simulation npz file.
        Returns:
            stats: Dictionary containing training statistics (e.g., loss history).
        """
        pass

    @abstractmethod
    def reconstruct(self, num_frames):
        """
        Performs final reconstruction after training.
        Args:
            num_frames: Number of frames to reconstruct.
        Returns:
            results: Dictionary containing reconstructed frames and potentially intermediate components.
        """
        pass

    def _get_predicted_measurements(self, patterns_or_indices, data_type, ts_t):
        """
        Core forward pass: Model Pred -> Temporal Interp -> Measurement Operator.
        Used by Standard NSTM and potentially others.
        """
        # 1. Generate Spatiotemporal Volume (Keyframes)
        n_tp = self.cfg.N_TIME_POINTS
        preds = []
        time_pts = torch.linspace(0, 1, n_tp, device=self.device)
        for tp in time_pts:
            # Create time tensor for all spatial points
            t_ten = torch.full((self.coords_aug.shape[0], 1), tp.item(), device=self.device)
            
            # Model-agnostic forward call
            # (Handle models that return tuples like MinimalistNSTM)
            if isinstance(self.model, MinimalistNSTM):
                 frame_pred, _, _, _ = self.model(self.coords_aug, t_ten)
            else:
                 frame_pred = self.model(self.coords_aug, t_ten)
            preds.append(frame_pred)
            
        # Reshape to volume [T, H_aug, W_aug]
        preds_aug_vol = torch.stack(preds, 0).view(n_tp, self.H_aug, self.W_aug)
        # Crop to actual FOV [T, H, W]
        preds_c_vol = preds_aug_vol[:, self.sh:self.sh+self.H, self.sw:self.sw+self.W]

        # 2. Temporal Interpolation (to match measurement timestamps)
        dt = 1.0 / max(n_tp - 1, 1)
        # Find lower bound index for each timestamp
        raw_idx = torch.clamp(ts_t / dt, 0.0, n_tp - 1.0 - 1e-6)
        idx_floor = raw_idx.floor().long()
        idx_ceil = (idx_floor + 1).clamp(0, n_tp - 1)
        # Interpolation weight
        alpha_interp = (raw_idx - idx_floor.float()).unsqueeze(1)

        # Flatten spatial dims for easy interpolation [T, H*W]
        preds_flat = preds_c_vol.reshape(n_tp, -1)
        # Interpolate: [N_measurements, H*W]
        preds_interp = (1 - alpha_interp) * preds_flat[idx_floor] + alpha_interp * preds_flat[idx_ceil]

        # 3. Measurement Operator (Apply sampling pattern)
        if data_type == 'dense':
            # Dense Matrix Multiplication: Y = A * X
            # patterns_or_indices is [M, H*W], preds_interp is [M, H*W] (element-wise then sum)
            pred_meas = torch.sum(patterns_or_indices * preds_interp, dim=1)
        elif data_type == 'sparse':
            # Sparse Indexing converted to Pattern Matrix: Y = A * X
            # patterns_or_indices is [M] (indices), convert to [M, H*W] one-hot pattern matrix
            M = patterns_or_indices.shape[0]
            HW = preds_interp.shape[1]
            # Create one-hot pattern matrix: patterns_matrix[i, indices[i]] = 1
            patterns_matrix = torch.zeros(M, HW, device=preds_interp.device, dtype=preds_interp.dtype)
            patterns_matrix.scatter_(1, patterns_or_indices.unsqueeze(1), 1.0)
            # Now use same matrix multiplication as dense
            pred_meas = torch.sum(patterns_matrix * preds_interp, dim=1)
        else:
            raise ValueError(f"Unknown data type for measurement operator: {data_type}")
            
        # Return predicted measurements and the generated volume (for TV loss)
        return pred_meas, preds_c_vol
