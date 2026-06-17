import torch
import numpy as np
from tqdm import tqdm

# 编译 Chambolle TV (保留，这是计算密集的纯算子)
# 修改：使用 'default' 模式并克隆输入以避免 CUDA graph 覆盖问题
@torch.compile(mode='default')
def compiled_chambolle_step(img, p, weight, tau):
    # 克隆输入以避免 CUDA graph 中的覆盖问题
    p0, p1 = p[0].clone(), p[1].clone()
    img = img.clone()
    
    div_p = (p0 - torch.roll(p0, 1, dims=1)) + (p1 - torch.roll(p1, 1, dims=0))
    v = img + div_p
    grad_x = torch.roll(v, -1, dims=1) - v
    grad_y = torch.roll(v, -1, dims=0) - v
    g_mag = torch.sqrt(grad_x**2 + grad_y**2)
    denom = 1 + tau * g_mag / (weight + 1e-8)
    p0_new = (p0 + tau * grad_x) / denom
    p1_new = (p1 + tau * grad_y) / denom
    p_new = torch.stack([p0_new, p1_new])
    return p_new

# 编译 FISTA 更新 (保留)
# 修改：使用 'default' 模式并克隆输入以避免 CUDA graph 覆盖问题
@torch.compile(mode='default')
def compiled_fista_update(z, x, x_old, t, grad, step_size):
    # 克隆输入以避免 CUDA graph 中的覆盖问题
    z = z.clone()
    x = x.clone()
    x_old = x_old.clone()
    t = t.clone() if isinstance(t, torch.Tensor) else t
    
    z_gd = z - step_size * grad
    t_new = (1 + torch.sqrt(1 + 4*t**2)) / 2
    z_new = x + ((t - 1) / t_new) * (x - x_old)
    return z_gd, z_new, t_new

class TVSolver:
    def __init__(self, img_shape, lambda_tv, max_iter=100, tv_iter=5):
        self.H, self.W = img_shape
        self.lam = lambda_tv
        self.iter = max_iter
        self.tv_iter = tv_iter
        # [修改] 移除缓存相关变量，因为滑动窗口下 A 内容一直在变
        # 即使 Shape 不变，Lipschitz 常数也会变
        
    def estimate_lipschitz(self, A, tol=1e-3, max_iter=20):
        if A.shape[0] == 0: return 1.0
        
        # [修改] 不再使用缓存，每次强制重新计算
        # 20次迭代在 H200 上极快，相比于错误的收敛风险，这很划算
        
        b = torch.randn(A.shape[1], device=A.device)
        b = b / torch.norm(b)

        # [修改] 内部函数完全使用 Eager Mode，不使用 compile
        # 避免 "overwritten tensor" 错误
        def power_iteration_step(A, b):
            Av = torch.mv(A, b)
            AtAv = torch.mv(A.t(), Av)
            norm_AtAv = torch.norm(AtAv)
            b_new = AtAv / (norm_AtAv + 1e-8)
            return b_new, norm_AtAv

        for _ in range(max_iter):
            b_new, _ = power_iteration_step(A, b)
            if torch.norm(b - b_new) < tol:
                b = b_new
                break
            b = b_new
            
        L = torch.norm(torch.mv(A, b)) ** 2
        return L.item()

    def chambolle_prox_tv_optimized(self, img, weight, n_iter):
        p = torch.zeros((2, self.H, self.W), device=img.device)
        tau = 0.24
        
        for _ in range(n_iter):
            p = compiled_chambolle_step(img, p, weight, tau)
            
        p0, p1 = p[0], p[1]
        div_p = (p0 - torch.roll(p0, 1, dims=1)) + (p1 - torch.roll(p1, 1, dims=0))
        return img + div_p

    def solve(self, y, A, show_progress=False):
        # [优化] 如果 A 是空的，直接返回 GPU 上的零张量，减少传输
        if A.shape[0] == 0: 
            # Handle multi-channel case
            if y.ndim > 1 and y.shape[1] > 1:
                return torch.zeros((y.shape[1], self.H, self.W), device=y.device, dtype=torch.float32)
            return torch.zeros((self.H, self.W), device=y.device, dtype=torch.float32)

        # Handle multi-channel (RGB) data
        is_multichannel = y.ndim > 1 and y.shape[1] > 1
        if is_multichannel:
            num_channels = y.shape[1]
            results = []
            for c in range(num_channels):
                if show_progress:
                    print(f"Solving channel {c+1}/{num_channels}...")
                # Solve each channel independently
                res_c = self._solve_single_channel(y[:, c], A, show_progress)
                results.append(res_c)
            # Stack along channel dimension: [C, H, W] -> [H, W, C] for standard image format
            return torch.stack(results, dim=-1)
        else:
            return self._solve_single_channel(y, A, show_progress)

    def _solve_single_channel(self, y, A, show_progress=False):
        L = self.estimate_lipschitz(A)
        step_size = 1.0 / (L + 1e-8)

        x = torch.zeros(A.shape[1], device=y.device)
        z = x.clone()
        t = torch.tensor(1.0, device=y.device)

        iterator = tqdm(range(self.iter), desc="FISTA", leave=False) if show_progress else range(self.iter)
        
        lam_step = torch.tensor(self.lam * step_size, device=y.device)

        for k in iterator:
            x_old = x.clone()
            
            # 1. Gradient Calculation
            prediction = torch.mv(A, z)
            residual = prediction - y
            grad = torch.mv(A.t(), residual)
            
            # 2. Proximal Step
            z_gd = z - step_size * grad
            z_img = z_gd.view(self.H, self.W)
            x_img = self.chambolle_prox_tv_optimized(z_img, lam_step, self.tv_iter)
            # [Optimization] Remove hard-coded [0, 1] clamping as experimental data scale varies
            # x_img = torch.clamp(x_img, 0, 1) 
            x = x_img.view(-1)

            # 3. FISTA Momentum
            _, z, t = compiled_fista_update(z_gd, x, x_old, t, grad=0, step_size=0)

        # [修改] 返回 GPU Tensor，不要急着转 CPU
        return x.reshape(self.H, self.W)