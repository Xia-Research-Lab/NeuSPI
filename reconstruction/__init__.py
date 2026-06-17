from utils.config import Config
from .spi_nstm_standard import StandardNSTMReconstructor
from .spi_nstm_decoupled import MotionDecoupledNSTMReconstructor, TCNNMotionDecoupledNSTMReconstructor
from .tval3_static import StaticTVAL3Reconstructor
from .tval3_sliding import SlidingWindowTVAL3Reconstructor

def get_reconstructor(cfg: Config, img_shape):
    """Factory function to instantiate the appropriate reconstructor based on config."""
    method = cfg.RECON_METHOD
    if method == 'nstm_standard':
        return StandardNSTMReconstructor(cfg, img_shape)
    elif method == 'nstm_decoupled':
        encoding = getattr(cfg, 'DEC_SCENE_ENCODING', 'frequency')
        if encoding == 'frequency':
            return MotionDecoupledNSTMReconstructor(cfg, img_shape)
        elif encoding == 'hashgrid':
            return TCNNMotionDecoupledNSTMReconstructor(cfg, img_shape)
    elif method == 'tval3_static':
        return StaticTVAL3Reconstructor(cfg, img_shape)
    elif method == 'tval3_sliding':
        return SlidingWindowTVAL3Reconstructor(cfg, img_shape)
    else:
        raise ValueError(f"Unknown reconstruction method: {method}")
