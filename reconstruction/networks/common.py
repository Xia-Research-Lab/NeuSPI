import torch
import torch.nn as nn
import numpy as np

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (includes original input)."""
    def __init__(self, levels):
        super().__init__()
        self.levels = levels
    def forward(self, x):
        # If levels is 0, return input directly (no encoding)
        if self.levels == 0: return x
        # Ensure input has a feature dimension
        if x.dim() == 1: x = x.unsqueeze(-1)
        enc = [x]  # Include original input (critical for gradient flow!)
        for i in range(self.levels):
            # sin(2^i * pi * x) and cos(2^i * pi * x)
            enc.append(torch.sin(2.0**i * np.pi * x))
            enc.append(torch.cos(2.0**i * np.pi * x))
        # Concatenate: [original, sin, cos] - matches official NSTM
        return torch.cat(enc, dim=-1)
    
class AnnealedPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding with annealing control via alpha.
    Higher alpha allows more frequency components to be used.
    """
    def __init__(self, num_freqs, min_freq_log2=0, max_freq_log2=None):
        super().__init__()
        if max_freq_log2 is None: max_freq_log2 = num_freqs - 1
        self.num_freqs = num_freqs
        
        freq_bands = 2.0 ** torch.linspace(min_freq_log2, max_freq_log2, num_freqs)
        self.register_buffer('freq_bands', freq_bands)
        
        bar = torch.linspace(0, num_freqs - 1, num_freqs)
        self.register_buffer('bar', bar)

    def forward(self, x, alpha):
        """
        x: [Batch, 1]
        alpha: [1] Tensor (or float) controlling the annealing level
        """
        x_expanded = x.unsqueeze(-1) * self.freq_bands 
        x_sin = torch.sin(torch.pi * x_expanded)
        x_cos = torch.cos(torch.pi * x_expanded)
        
        # Annealing Mask
        if isinstance(alpha, float): 
            mask = torch.clamp(alpha - self.bar, 0, 1).view(1, 1, -1)
        else:
            mask = torch.clamp(alpha - self.bar, 0, 1).view(1, 1, -1)
        
        # Apply mask
        x_sin = x_sin * mask
        x_cos = x_cos * mask
        
        # Concat: [Original(1), Sin(Freqs), Cos(Freqs)]
        return torch.cat([x, x_sin.flatten(1), x_cos.flatten(1)], dim=-1)