import torch
import torch.nn as nn

class CharbonnierLoss(nn.Module):
    """Robust Loss function (a smooth L1 loss)."""
    def __init__(self, eps=1e-8):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps
    def forward(self, x, y):
        diff = x - y
        # sqrt(x^2 + eps)
        loss = torch.sqrt(diff * diff + self.eps)
        return torch.mean(loss)

def calculate_st_tv_loss(voxel_grid):
    """
    Calculates Spatiotemporal Total Variation (TV) loss on a 3D volume [T, H, W].
    Enforces smoothness in time and space dimensions.
    """
    # Temporal TV
    tv_t = torch.mean(torch.abs(voxel_grid[1:, :, :] - voxel_grid[:-1, :, :]))
    # Spatial TV (Height)
    tv_h = torch.mean(torch.abs(voxel_grid[:, 1:, :] - voxel_grid[:, :-1, :]))
    # Spatial TV (Width)
    tv_w = torch.mean(torch.abs(voxel_grid[:, :, 1:] - voxel_grid[:, :, :-1]))
    return tv_t + tv_h + tv_w