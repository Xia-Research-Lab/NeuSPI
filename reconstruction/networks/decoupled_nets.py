import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.config import Config
from .common import PositionalEncoding, AnnealedPositionalEncoding
try:
    import tinycudann as tcnn
except ImportError:
    tcnn = None

def make_network_config(
    network_type='FullyFusedMLP', 
    activation='ReLU', 
    n_neurons= 64, 
    n_hidden_layers=2 # fixed.
):
    network_kwargs = {
        'otype': network_type,
        'activation': activation,
        'n_neurons': n_neurons,
        'n_hidden_layers': n_hidden_layers
    }
    return network_kwargs

def make_encoding_config(
    encoding_type='HashGrid',
    n_levels=16,
    n_features_per_level=2,
    log2_hashmap_size=16,
    base_resolution=16,
    per_level_scale=1.5,
    fixed_point_pose=False
):
    encoding_kwargs = {
        'otype': encoding_type,
        'n_levels': n_levels,
        'n_features_per_level': n_features_per_level,
        'log2_hashmap_size': log2_hashmap_size,
        'base_resolution': base_resolution,
        'per_level_scale': per_level_scale,
        'fixed_point_pose': fixed_point_pose
    }
    return encoding_kwargs


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 
                                             1 / self.in_features)      
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0, 
                                             np.sqrt(6 / self.in_features) / self.omega_0)
        
    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

class BackgroundNet(nn.Module):
    """Models the static background scene I_bg(x)."""
    def __init__(self, cfg: Config):
        super().__init__()
        h_dim = cfg.DEC_SCENE_HIDDEN_DIM
        out_dim = getattr(cfg, 'CHANNELS', 1)
        
        self.use_siren = getattr(cfg, 'DEC_USE_SIREN', False)

        if self.use_siren:
            # SIREN mode
            in_dim = 2
            layers = [SineLayer(in_dim, h_dim, is_first=True, omega_0=30.0)]
            for _ in range(cfg.DEC_SCENE_NUM_LAYERS-1):
                layers.append(SineLayer(h_dim, h_dim, is_first=False, omega_0=30.0))
            layers.append(nn.Linear(h_dim, out_dim))
            # layers.append(nn.Softplus()) # Removed Softplus to allow negative values in intermediate if needed, but usually intensity is positive.
            # However, user didn't specify activation. Standard code had Softplus.
            # If RGB, we want [0, 1] range usually.
            # But SIREN output is usually unconstrained.
            # Sticking to Softplus for specific reasons? Original code had Softplus.
            # For RGB, maybe we still want positive intensities.
            layers.append(nn.Softplus())
            self.net = nn.Sequential(*layers)
            self.pe = None
        else:
            # Input: (x, y) encoded - each coordinate: 1 * (1 + 2*L)
            pe_lev = cfg.DEC_PE_SPATIAL_BG
            in_dim = 2 * (1 + 2 * pe_lev)  # Two coordinates, each encoded
            layers = [nn.Linear(in_dim, h_dim)]
            for _ in range(cfg.DEC_SCENE_NUM_LAYERS-1):
                layers.extend([nn.ReLU(), nn.Linear(h_dim, h_dim)])
            # Output: out_dim channel intensity with ELU activation (ensures non-negative)
            layers.extend([nn.ReLU(), nn.Linear(h_dim, out_dim), nn.ELU()])
            self.net = nn.Sequential(*layers)
            
            self.use_annealing = getattr(cfg, 'DEC_USE_ANNEALING', False)
            if self.use_annealing:
                self.pe = AnnealedPositionalEncoding(cfg.DEC_PE_SPATIAL_BG)
            else:
                self.pe = PositionalEncoding(cfg.DEC_PE_SPATIAL_BG)

    def forward(self, x, alpha=None):
        if self.use_siren:
            return self.net(x * 2.0 - 1.0)
        else:
            if self.use_annealing:
                if alpha is None:
                    alpha = self.pe.num_freqs
                out = self.net(torch.cat([self.pe(x[:,0:1], alpha), self.pe(x[:,1:2], alpha)], -1))
            else:
                out = self.net(torch.cat([self.pe(x[:,0:1]), self.pe(x[:,1:2])], -1))
            return out + 1.0  # ELU + 1 ensures output >= 0

RIGID_POSE_MODES = {'rigid', 'similarity'}


def _pose_output_dim(mode):
    if mode == 'homography':
        return 8
    if mode == 'translate':
        return 2
    if mode in RIGID_POSE_MODES:
        return 3
    if mode == 'affine':
        return 6
    raise ValueError(
        f"Unsupported DEC_POSE_MODE '{mode}'. "
        "Choose from 'affine', 'homography', 'translate', or 'rigid'."
    )


def _init_pose_bias(mode, bias):
    if mode == 'homography':
        # Identity Homography: diag(1, 1, 1) -> [1, 0, 0, 0, 1, 0, 0, 0]
        values = [1., 0., 0., 0., 1., 0., 0., 0.]
    elif mode == 'translate':
        # Identity Translation: [tx, ty] = [0, 0]
        values = [0., 0.]
    elif mode in RIGID_POSE_MODES:
        # Identity rigid transform: [angle, tx, ty] = [0, 0, 0]
        values = [0., 0., 0.]
    elif mode == 'affine':
        # Identity Affine: [1, 0, 0, 0, 1, 0]
        values = [1., 0., 0., 0., 1., 0.]
    else:
        raise ValueError(
            f"Unsupported DEC_POSE_MODE '{mode}'. "
            "Choose from 'affine', 'homography', 'translate', or 'rigid'."
        )
    bias.copy_(torch.tensor(values, device=bias.device, dtype=bias.dtype))


def _pose_params_to_matrix(mode, out):
    if mode == 'homography':
        # out: [N, 8] -> [h11, h12, h13, h21, h22, h23, h31, h32], with h33=1
        ones = torch.ones_like(out[:, 0:1])
        return torch.cat([out, ones], dim=1).view(-1, 3, 3)

    if mode == 'translate':
        # 2x3 translation matrix: [[1, 0, tx], [0, 1, ty]]
        N = out.shape[0]
        theta = torch.zeros(N, 2, 3, device=out.device, dtype=out.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, :, 2] = out
        return theta

    if mode in RIGID_POSE_MODES:
        # 2x3 rigid transform with 3 DoF: [angle, tx, ty].
        angle = out[:, 0]
        tx = out[:, 1]
        ty = out[:, 2]
        cos_a = torch.cos(angle)
        sin_a = torch.sin(angle)

        N = out.shape[0]
        theta = torch.zeros(N, 2, 3, device=out.device, dtype=out.dtype)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a
        theta[:, 1, 2] = ty
        return theta

    if mode == 'affine':
        return out.view(-1, 2, 3)

    raise ValueError(
        f"Unsupported DEC_POSE_MODE '{mode}'. "
        "Choose from 'affine', 'homography', 'translate', or 'rigid'."
    )


class CameraPoseNet(nn.Module):
    """Models global camera motion Theta(t). Supports affine, homography, translation, or rigid transforms."""
    def __init__(self, cfg: Config):
        super().__init__()
        h_dim = cfg.DEC_POSE_HIDDEN_DIM
        pe_lev = cfg.DEC_PE_TEMPORAL_POSE
        
        self.use_annealing = getattr(cfg, 'DEC_USE_ANNEALING', False)
        if self.use_annealing:
            self.pe = AnnealedPositionalEncoding(pe_lev)
        else:
            self.pe = PositionalEncoding(pe_lev)
            
        self.mode = getattr(cfg, 'DEC_POSE_MODE', 'affine') # Default to affine

        # Input: t encoded - 1 * (1 + 2*L)
        in_dim = (1 + 2 * pe_lev) if pe_lev > 0 else 1
        
        # Output dimension:
        # 'affine': 6 params (2x3 matrix)
        # 'homography': 8 params (3x3 matrix with h33=1)
        # 'translate': 2 params (tx, ty)
        # 'rigid'/'similarity': 3 params (angle, tx, ty)
        out_dim = _pose_output_dim(self.mode)

        pose_layers = getattr(cfg, 'DEC_POSE_NUM_LAYERS', 3)

        layers = []
        layers.append(nn.Linear(in_dim, h_dim))
        layers.append(nn.ReLU())
        for _ in range(pose_layers - 2): # only hidden layers.
            layers.append(nn.Linear(h_dim, h_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(h_dim, out_dim))
        self.net = nn.Sequential(*layers)
        # Initialize to identity transform
        with torch.no_grad():
            self.net[-1].weight.data.fill_(0.0)
            _init_pose_bias(self.mode, self.net[-1].bias)

    def forward(self, t, alpha=None):
        if self.use_annealing:
            if alpha is None:
                alpha = self.pe.num_freqs
            out = self.net(self.pe(t, alpha))
        else:
            out = self.net(self.pe(t))
            
        return _pose_params_to_matrix(self.mode, out)

class TCNNHashGridCameraPoseNet(nn.Module):
    """Models global camera motion Theta(t). Supports affine, homography, translation, or rigid transforms."""
    def __init__(self, cfg: Config, encoding_kwargs):
        super().__init__()
        h_dim = cfg.DEC_POSE_HIDDEN_DIM
        pe_lev = cfg.DEC_PE_TEMPORAL_POSE
        
        self.use_annealing = getattr(cfg, 'DEC_USE_ANNEALING', False)
        # if self.use_annealing:
        #     self.pe = AnnealedPositionalEncoding(pe_lev)
        # else:
        #     self.pe = PositionalEncoding(pe_lev)
        

        self.encoding = tcnn.Encoding(1, encoding_kwargs, seed=cfg.SEED)
        layers = [self.encoding]

        
            
        self.mode = getattr(cfg, 'DEC_POSE_MODE', 'affine') # Default to affine

        # Input: t encoded - 1 * (1 + 2*L)
        in_dim = (1 + 2 * pe_lev) if pe_lev > 0 else 1
        
        # Output dimension:
        # 'affine': 6 params (2x3 matrix)
        # 'homography': 8 params (3x3 matrix with h33=1)
        # 'translate': 2 params (tx, ty)
        # 'rigid'/'similarity': 3 params (angle, tx, ty)
        out_dim = _pose_output_dim(self.mode)

        num_layers = cfg.DEC_POSE_NUM_LAYERS
        assert num_layers > 1, "num_layers must be greater than 1"
        for i in range(num_layers-1):
            if i == 0:
                layers.append(nn.Linear(in_dim, h_dim))
            else:
                layers.append(nn.Linear(h_dim, h_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(h_dim, out_dim))
        self.net = nn.Sequential(*layers)
        # Initialize to identity transform
        with torch.no_grad():
            self.net[-1].weight.data.fill_(0.0)
            _init_pose_bias(self.mode, self.net[-1].bias)

    def apply_jit_fusion(self):
        self.net.jit_fusion = tcnn.supports_jit_fusion()

    def forward(self, t, alpha=None):
        # if self.use_annealing:
        #     if alpha is None:
        #         alpha = self.pe.num_freqs
        #     out = self.net(self.pe(t, alpha))
        # else:
        # TODO: Annealing mechanism
        out = self.net(t)
            
        return _pose_params_to_matrix(self.mode, out)

class MinimalistNSTM(nn.Module):
    """Combines background and pose networks into the decoupled NSTM model."""
    def __init__(self, cfg: Config):
        super().__init__()
        self.use_bg = cfg.DEC_USE_BACKGROUND
        self.use_pose = cfg.DEC_USE_POSE
        self.out_channels = getattr(cfg, 'CHANNELS', 1)

        if self.use_bg:
            self.bg = BackgroundNet(cfg)
        if self.use_pose:
            self.pose = CameraPoseNet(cfg)
    
    def forward(self, coords, time, alpha=None):
        bg_val = torch.zeros(coords.shape[0], self.out_channels, device=coords.device)
        zero_component = torch.zeros(coords.shape[0], self.out_channels, device=coords.device)
        theta = None

        if self.use_pose and self.use_bg:
            theta = self.pose(time, alpha)
            coords_n = coords * 2.0 - 1.0

            if theta.shape[-2:] == (3, 3):
                ones = torch.ones_like(coords_n[:, :1])
                coords_h = torch.cat([coords_n, ones], dim=1).unsqueeze(2)
                warped_h = torch.bmm(theta, coords_h)
                z = warped_h[:, 2, :] + 1e-8
                warped_norm = torch.cat([warped_h[:, 0, :] / z, warped_h[:, 1, :] / z], dim=1)
            else:
                ones = torch.ones_like(coords_n[:, :1])
                grid = torch.cat([coords_n, ones], dim=1).unsqueeze(2)
                warped_norm = torch.bmm(theta, grid).squeeze(2)

            warped_coords = (warped_norm + 1.0) / 2.0
            bg_val = self.bg(warped_coords, alpha)
        elif self.use_bg:
            bg_val = self.bg(coords, alpha)
        elif self.use_pose:
            theta = self.pose(time, alpha)

        final = torch.relu(bg_val)
        return final, bg_val, zero_component, theta


class TCNNMinimalistNSTM(nn.Module):
    """Tiny-CUDA-NN background plus pose variant."""
    def __init__(self, cfg: Config):
        super().__init__()
        self.use_bg = cfg.DEC_USE_BACKGROUND
        self.use_pose = cfg.DEC_USE_POSE
        self.out_channels = getattr(cfg, 'CHANNELS', 1)

        if self.use_bg:
            network_kwargs = make_network_config(
                network_type='FullyFusedMLP', 
                activation='ReLU',
                n_neurons=cfg.DEC_SCENE_HIDDEN_DIM, 
                n_hidden_layers=2 # fixed. # just for HASH GRID..
            ) # NOTE: make sure the output should be added 1.
            encoding_kwargs = make_encoding_config(
                encoding_type='HashGrid',
                n_levels=getattr(cfg, 'DEC_HASHGRID_LEVELS', 16),
                n_features_per_level=2,
                base_resolution=getattr(cfg, 'DEC_HASHGRID_BASE_RESOLUTION', 16),
                per_level_scale=1.5,    
                fixed_point_pose=False
            )
            self.bg = tcnn.NetworkWithInputEncoding(
                n_input_dims=2,
                n_output_dims=self.out_channels,
                encoding_config=encoding_kwargs,
                network_config=network_kwargs,
                seed=cfg.SEED,
            )
        if self.use_pose:
            self.pose = CameraPoseNet(cfg) # 1D hash grid is not supported in TCNN

    ## Before training, apply jit fusion.
    def apply_jit_fusion(self):
        self.bg.jit_fusion = tcnn.supports_jit_fusion()
        # self.pose.apply_jit_fusion() # pose layer has a jit_fusion operation itself.
    
    def forward(self, coords, time, alpha=None):
        bg_val = torch.zeros(coords.shape[0], self.out_channels, device=coords.device)
        zero_component = torch.zeros(coords.shape[0], self.out_channels, device=coords.device)
        theta = None

        assert self.use_pose and self.use_bg, "TCNN version only support pose and background"
        if self.use_pose and self.use_bg:
            # Using both pose and background: transform coordinates first then sample background
            theta = self.pose(time, alpha)
            coords_n = coords * 2.0 - 1.0
            
            if theta.shape[-2:] == (3, 3): # Homography Mode
                # 1. Construct homogeneous coordinates [x, y, 1]
                ones = torch.ones_like(coords_n[:, :1])
                coords_h = torch.cat([coords_n, ones], dim=1).unsqueeze(2) # [N, 3, 1]
                
                # 2. Apply Homography: p' = H @ p
                warped_h = torch.bmm(theta, coords_h) # [N, 3, 1]
                
                # 3. Perspective Division: x = x'/z', y = y'/z'
                z = warped_h[:, 2, :] + 1e-8 # Avoid division by zero
                warped_x = warped_h[:, 0, :] / z
                warped_y = warped_h[:, 1, :] / z
                warped_norm = torch.cat([warped_x, warped_y], dim=1) # [N, 2]
                
            else: # Affine Mode (2x3)
                ones = torch.ones_like(coords_n[:, :1])
                grid = torch.cat([coords_n, ones], dim=1).unsqueeze(2)
                warped_norm = torch.bmm(theta, grid).squeeze(2)

            warped_coords = (warped_norm + 1.0) / 2.0
            bg_val = F.elu(self.bg(warped_coords)) + 1

        final = torch.relu(bg_val)
        return final, bg_val, zero_component, theta
