"""
Seed and device utilities for reproducible experiments.

Provides functions to set all random seeds for full reproducibility
and to detect the best available compute device.
"""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility.

    Parameters
    ----------
    seed : int, optional
        The random seed value, by default 42.

    Notes
    -----
    This sets seeds for Python's ``random``, NumPy, and PyTorch (CPU and CUDA).
    It also configures CuDNN for deterministic behaviour, which may reduce
    performance slightly.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic CuDNN behaviour
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Python hash seed for reproducible hashing
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(preferred: str = "cuda") -> torch.device:
    """Return the best available compute device.

    Parameters
    ----------
    preferred : str, optional
        Preferred device string, by default ``"cuda"``. Falls back to
        ``"cpu"`` when CUDA is unavailable.

    Returns
    -------
    torch.device
        The selected device.
    """
    if preferred == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"[Device] Using CUDA: {gpu_name} ({gpu_mem:.1f} GB)")
    elif preferred == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Using Apple MPS")
    else:
        device = torch.device("cpu")
        print("[Device] Using CPU")
    return device
