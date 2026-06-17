import torch
import numpy as np
import time
from utils.config import Config
from .spi_reconstructor import SPIReconstructor
from .tval3_solver import TVSolver

class StaticTVAL3Reconstructor(SPIReconstructor):
    """
    Implementation of Static TVAL3 Reconstruction.
    Assumes the scene is static and uses all measurements for a single reconstruction.
    """
    def __init__(self, cfg: Config, img_shape):
        super().__init__(cfg, img_shape)
        self.solver = TVSolver(
            img_shape, 
            cfg.TVAL3_LAMBDA, 
            cfg.TVAL3_ITER, 
            cfg.TVAL3_TV_ITER
        )
        self.static_result = None

    def train(self, data_dict):
        """
        Performs the static reconstruction using all data.
        Since it's a single solve, we do it here and store the result.
        """
        print("[Static TVAL3] Starting global reconstruction...")
        
        # 1. Load data to CPU first
        if data_dict['type'] == 'dense':
            A_cpu = torch.from_numpy(data_dict['patterns']).float()
        else:
            # For sparse data (e.g. point scan), we need to construct the effective
            # measurement matrix A from indices.
            # A has shape [M, H*W]. Each row is a one-hot vector.
            M = len(data_dict['indices'])
            N = self.H * self.W
            indices = torch.from_numpy(data_dict['indices']).long()
            
            # Efficiently create sparse matrix on CPU
            row_indices = torch.arange(M).long()
            # Create sparse tensor coordinates [2, M]
            coords = torch.stack([row_indices, indices])
            values = torch.ones(M)
            # Create sparse tensor and convert to dense
            A_sparse = torch.sparse_coo_tensor(coords, values, (M, N))
            A_cpu = A_sparse.to_dense()
            
        y_cpu = torch.from_numpy(data_dict['meas']).float()

        # 2. Move all data to GPU for solving
        print(f"Moving {len(y_cpu)} measurements and matrix {A_cpu.shape} to GPU...")
        start_transfer = time.time()
        y_gpu = y_cpu.to(self.device)
        A_gpu = A_cpu.to(self.device)
        print(f"Data transfer complete in {time.time() - start_transfer:.2f}s.")

        # 3. Solve once
        print("Starting FISTA solver...")
        start_solve = time.time()
        # Show progress bar for static solve as it might take time
        self.static_result = self.solver.solve(y_gpu, A_gpu, show_progress=True)
        print(f"Static reconstruction complete in {time.time() - start_solve:.2f}s.")

        # 4. Clean up GPU memory
        del y_gpu, A_gpu
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        # No training loss history for optimization-based method
        return {}

    def reconstruct(self, num_frames):
            """
            Since this is a static reconstruction, we just replicate the single 
            reconstructed image across all requested time points.
            """
            if self.static_result is None:
                raise RuntimeError("Must run train() (which performs the static recon) before reconstruct().")

            print(f"Performing final reconstruction...")
            print(f"Replicating static result across {num_frames} frames.")
            
            # === Fix Start ===
            # Error Reason: TypeError: can't convert cuda:0 device type tensor to numpy
            # Solution: Call .detach().cpu().numpy() first
            
            # 1. Convert to CPU numpy array
            static_res_np = self.static_result.detach().cpu().numpy()
            
            # 2. Ensure dimensions are correct (H, W) -> (1, H, W) or (H, W, C) -> (1, H, W, C) for tiling
            if static_res_np.ndim == 2:
                static_res_np = static_res_np[np.newaxis, :, :]
            elif static_res_np.ndim == 3:
                static_res_np = static_res_np[np.newaxis, :, :, :]
                
            # 3. Replicated into video stream
            # For 2D: tile (num_frames, 1, 1)
            # For 3D: tile (num_frames, 1, 1, 1)
            tile_reps = (num_frames,) + (1,) * (static_res_np.ndim - 1)
            rec_frames = np.tile(static_res_np, tile_reps)
            # === Fix End ===

            return {'rec': rec_frames}
