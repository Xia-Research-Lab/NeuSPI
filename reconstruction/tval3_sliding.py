import torch
import numpy as np
from tqdm import tqdm
from utils.config import Config
from .spi_reconstructor import SPIReconstructor
from .tval3_solver import TVSolver

class SlidingWindowTVAL3Reconstructor(SPIReconstructor):
    def __init__(self, cfg: Config, img_shape):
        super().__init__(cfg, img_shape)
        self.solver = TVSolver(
            img_shape, 
            cfg.TVAL3_LAMBDA, 
            cfg.TVAL3_ITER, 
            cfg.TVAL3_TV_ITER
        )
        self.sample_ratio = cfg.TVAL3_SAMPLE_RATIO
        self.target_samples = int(self.H * self.W * self.sample_ratio)
        # [GPU Parallel Optimization] Batch size, adjusted according to VRAM
        self.batch_size = 4  # Can process 4 frames in parallel
        print(f"[Sliding TVAL3] Target samples: {self.target_samples}, Batch size: {self.batch_size}")
        self.data_gpu = None

    def train(self, data_dict):
        print(f"[Sliding TVAL3] Preparing data on GPU...")
        
        # 1. Load Matrix A
        if data_dict['type'] == 'dense':
            A_gpu = torch.from_numpy(data_dict['patterns']).float().to(self.device)
        else:
            M = len(data_dict['indices'])
            N = self.H * self.W
            indices = torch.from_numpy(data_dict['indices']).long().to(self.device)
            row_indices = torch.arange(M, device=self.device).long()
            coords = torch.stack([row_indices, indices])
            values = torch.ones(M, device=self.device)
            # Build sparse first, then convert to dense
            A_sparse = torch.sparse_coo_tensor(coords, values, (M, N)).to(self.device)
            A_gpu = A_sparse.to_dense()
            
        # 2. Load measurements
        y_gpu = torch.from_numpy(data_dict['meas']).float().to(self.device)
        ts_gpu = torch.from_numpy(data_dict['ts']).float().to(self.device)

        self.data_gpu = {
            'A': A_gpu,
            'y': y_gpu,
            'ts': ts_gpu
        }
        return {}

    def _find_window_indices_batch(self, ts_gpu, frame_centers, target_samples):
        """[GPU Parallel Optimization] Batch lookup for sliding window indices of multiple frames"""
        # frame_centers: temporal centers of [batch_size]
        batch_size = len(frame_centers)
        
        # Broadcast calculation: [batch_size, 1] - [1, num_measurements] = [batch_size, num_measurements]
        time_diffs = torch.abs(ts_gpu.unsqueeze(0) - frame_centers.unsqueeze(1))
        
        # Find target_samples nearest measurement points for each frame
        # topk returns: values [batch_size, target_samples], indices [batch_size, target_samples]
        _, indices_batch = torch.topk(time_diffs, k=target_samples, dim=1, largest=False)
        
        return indices_batch
    
    def _solve_batch(self, y_gpu, A_gpu, indices_batch):
        """[GPU Parallel Optimization] Batch solve multiple sliding windows"""
        batch_size = indices_batch.shape[0]
        results = []
        
        # Although each window still needs to be solved independently, we can accelerate by reducing CPU-GPU synchronization
        for i in range(batch_size):
            idx = indices_batch[i]
            y_win = y_gpu[idx]
            A_win = A_gpu[idx]
            
            # Solve single frame
            img_tensor = self.solver.solve(y_win, A_win, show_progress=False)
            results.append(img_tensor)
        
        # Batch stack, keep on GPU
        return torch.stack(results, dim=0)

    def reconstruct(self, num_frames):
        if self.data_gpu is None:
            raise RuntimeError("Must run train() before reconstruct().")

        A_gpu = self.data_gpu['A']
        y_gpu = self.data_gpu['y']
        ts_gpu = self.data_gpu['ts']
        total_measurements = len(ts_gpu)
        target_samples = min(self.target_samples, total_measurements)

        # [GPU Parallel Optimization] Pre-calculate temporal centers for all frames
        frame_indices = torch.arange(num_frames, device=self.device, dtype=torch.float32)
        frame_centers = frame_indices / (num_frames - 1) if num_frames > 1 else torch.zeros_like(frame_indices)

        # [GPU Parallel Optimization] Batch reconstruction
        reconstructed_frames_list = []
        num_batches = (num_frames + self.batch_size - 1) // self.batch_size
        
        for batch_idx in tqdm(range(num_batches), desc="Sliding Window (GPU Batch)"):
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, num_frames)
            batch_centers = frame_centers[start_idx:end_idx]
            
            # 1. [Parallel] Batch lookup window indices
            indices_batch = self._find_window_indices_batch(ts_gpu, batch_centers, target_samples)
            
            # 2. [Parallel] Batch solving
            batch_results = self._solve_batch(y_gpu, A_gpu, indices_batch)
            
            # 3. Store results (keep on GPU)
            reconstructed_frames_list.append(batch_results)

        # 4. [Optimization] Stack all batches and transfer to CPU at once
        all_frames_tensor = torch.cat(reconstructed_frames_list, dim=0)
        final_rec = all_frames_tensor.cpu().numpy()

        # Clean up
        self.data_gpu = None
        torch.cuda.empty_cache()

        return {'rec': final_rec}
