"""General-purpose utilities shared by the TRACE-EPI codebase."""
from __future__ import annotations

import random


def set_seed(seed: int) -> None:
    """Fix all relevant random seeds for reproducible runs."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
