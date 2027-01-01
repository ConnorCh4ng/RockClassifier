import os, random
import numpy as np
import torch

def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

def load_config(path=None) -> dict:
    """Load a YAML config; defaults to configs/data.yaml at the repo root."""
    from pathlib import Path
    import yaml
    if path is None:
        path = Path(__file__).resolve().parents[2] / "configs" / "data.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
