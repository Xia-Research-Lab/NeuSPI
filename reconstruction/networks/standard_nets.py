import torch
import torch.nn as nn
from utils.config import Config
from .common import AnnealedPositionalEncoding, PositionalEncoding


class NSTM_MLP(nn.Module):
    def __init__(self, in_dim, out_dim, net_width=256, net_depth=8, skip_layer=4):
        super().__init__()
        self.skip_layer = skip_layer
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(in_dim, net_width))
        for i in range(net_depth - 1):
            if i > 0 and (i + 1) % skip_layer == 0:
                self.layers.append(nn.Linear(net_width + in_dim, net_width))
            else:
                self.layers.append(nn.Linear(net_width, net_width))
        self.out_layer = nn.Linear(net_width, out_dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        input_x, h = x, x
        for i, layer in enumerate(self.layers):
            if i > 0 and i % self.skip_layer == 0:
                h = torch.cat([h, input_x], dim=-1)
            h = self.act(layer(h))
        return self.out_layer(h)


class SpaceTimeMLP(nn.Module):
    """Standard NSTM network with motion and object MLPs."""

    def __init__(self, dim_x, cfg: Config):
        super().__init__()
        self.ndim = len(dim_x)
        self.use_annealing = cfg.STD_NSTM_USE_ANNEALING

        pe_temporal = cfg.STD_NSTM_PE_TEMPORAL
        pe_spatial = cfg.STD_NSTM_PE_SPATIAL

        if self.use_annealing:
            self.motion_embed = AnnealedPositionalEncoding(pe_temporal)
            self.object_embed = AnnealedPositionalEncoding(pe_spatial)
        else:
            self.motion_embed = PositionalEncoding(pe_temporal)
            self.object_embed = PositionalEncoding(pe_spatial)

        mot_in = (self.ndim + 1) * (1 + 2 * pe_temporal)
        obj_in = self.ndim * (1 + 2 * pe_spatial)

        net_depth = cfg.STD_NSTM_NUM_LAYERS
        self.motion_mlp = NSTM_MLP(mot_in, self.ndim, net_width=128, net_depth=net_depth)

        net_width = cfg.STD_NSTM_HIDDEN_DIM
        out_channels = getattr(cfg, 'CHANNELS', 1)
        self.object_mlp = NSTM_MLP(obj_in, out_channels, net_width=net_width, net_depth=net_depth)
        self.out_act = nn.ELU()

    def forward(self, x, t, alpha=None):
        xt_concat = torch.cat([x, t], dim=-1)
        if self.use_annealing and alpha is not None:
            xt_emb = self.motion_embed(xt_concat, alpha)
        else:
            xt_emb = self.motion_embed(xt_concat)

        offset = self.motion_mlp(xt_emb)
        x_warped = x + offset

        if self.use_annealing and alpha is not None:
            obj_emb = self.object_embed(x_warped, alpha)
        else:
            obj_emb = self.object_embed(x_warped)

        out = self.object_mlp(obj_emb)
        return self.out_act(out) + 1.0
