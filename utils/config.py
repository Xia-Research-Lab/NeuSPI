import ast
import os
from pathlib import Path

import torch
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yml"


def _flatten_dict(data):
    flat = {}
    for key, value in data.items():
        if isinstance(value, dict):
            flat.update(_flatten_dict(value))
        else:
            flat[key] = value
    return flat


def _serializable_config(config):
    data = {}
    for key, value in config.__dict__.items():
        if key == "DEVICE":
            continue
        if isinstance(value, Path):
            data[key] = str(value)
        else:
            data[key] = value
    return data


class Config:
    SEED = 42

    def __init__(self, config_path=None):
        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config_path = str(config_path or DEFAULT_CONFIG_PATH)
        self.load_yaml(self.config_path)
        self._update_paths()

    def load_yaml(self, path):
        """Load YAML fields as attributes, independent of their section names."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for key, value in _flatten_dict(raw).items():
            setattr(self, key, value)

    def _update_paths(self):
        self.FRAMES_DIR = os.path.join(self.DATA_ROOT, "gt_frames_hr_hfr/000")
        self.EXP_DIR = os.path.join(self.RESULTS_ROOT, self.EXP_NAME)
        self.MEASUREMENT_FILE = os.path.join(self.EXP_DIR, "simulated_measurements.npz")
        if self.RECON_METHOD == "tval3_sliding":
            self.RECON_DIR = os.path.join(
                self.EXP_DIR, "tval3_sliding" + "_SR_" + str(self.TVAL3_SAMPLE_RATIO)
            )
        elif self.RECON_METHOD == "nstm_decoupled":
            self.RECON_DIR = os.path.join(self.EXP_DIR, "neuspi")
        else:
            self.RECON_DIR = os.path.join(self.EXP_DIR, self.RECON_METHOD)

    def set_experiment_name(self, name):
        self.EXP_NAME = name
        self._update_paths()

    def prepare_run(self, exp_name, method, channels, **path_overrides):
        self.EXP_NAME = exp_name
        self.RECON_METHOD = method
        self.CHANNELS = channels
        for key, value in path_overrides.items():
            setattr(self, key, value)
        self._update_paths()

    def create_directories(self):
        os.makedirs(self.DATA_ROOT, exist_ok=True)
        os.makedirs(self.EXP_DIR, exist_ok=True)
        os.makedirs(self.RECON_DIR, exist_ok=True)

    def update_from_file(self, path):
        suffix = Path(path).suffix.lower()
        if suffix in {".yml", ".yaml"}:
            self.load_yaml(path)
            self._update_paths()
            return

        string_fields = {
            "DATA_ROOT",
            "RESULTS_ROOT",
            "EXP_NAME",
            "FRAMES_DIR",
            "SIM_METHOD",
            "RECON_METHOD",
            "DEC_POSE_MODE",
            "EXP_DIR",
            "MEASUREMENT_FILE",
            "RECON_DIR",
            "DEVICE",
        }
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if " = " not in line:
                    continue
                key, value = line.strip().split(" = ", 1)
                if key in string_fields:
                    setattr(self, key, value)
                    continue
                try:
                    if value.lower() == "true":
                        parsed_value = True
                    elif value.lower() == "false":
                        parsed_value = False
                    else:
                        parsed_value = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    parsed_value = value
                setattr(self, key, parsed_value)
        self._update_paths()

    def to_dict(self):
        return _serializable_config(self)


def write_config_file(config, path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=True)
