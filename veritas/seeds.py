"""Global seeding.

`graph.json` must be byte-identical across runs, so every source of randomness
is pinned in one place and called once at CLI entry.
"""

import os
import random


def set_all_seeds(seed: int) -> None:
    """Seed Python, NumPy, and (if present) PyTorch, and pin hash ordering."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency in practice
        pass

    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # torch arrives with sentence-transformers; tolerate absence
        pass


__all__ = ["set_all_seeds"]
