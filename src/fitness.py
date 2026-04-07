"""
fitness.py

Fitness evaluation for the triangle-based image reconstruction GA.

Primary metric — RMSE (Root Mean Squared Error):
    RMSE = sqrt( (1 / (W * H * 3)) * sum((pixel_original - pixel_generated)^2) )

Computed pixel-by-pixel across all 3 RGB channels over the 300x400 image.
Lower is better.

Author: Miguel (Member B — Rendering & Fitness)
"""

import numpy as np
from PIL import Image

from src.representation import IMAGE_WIDTH, IMAGE_HEIGHT
from src.rendering import render_individual


# ---------------------------------------------------------------------------
# Target image loading
# ---------------------------------------------------------------------------

_target_cache: dict = {}


def load_target(path: str = "data/target.png") -> np.ndarray:
    """
    Load and cache the target image as a (H, W, 3) uint8 RGB array.
    """
    if path not in _target_cache:
        img = Image.open(path).convert("RGB")
        img = img.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.LANCZOS)
        _target_cache[path] = np.array(img, dtype=np.uint8)
    return _target_cache[path]


# ---------------------------------------------------------------------------
# RMSE
# ---------------------------------------------------------------------------

def rmse(rendered: np.ndarray, target: np.ndarray) -> float:
    """
    Compute RMSE between two (H, W, 3) uint8 images.

    Parameters
    ----------
    rendered : np.ndarray, shape (H, W, 3)
    target   : np.ndarray, shape (H, W, 3)

    Returns
    -------
    float
        RMSE value (lower is better). Range roughly [0, 255].
    """
    diff = rendered.astype(np.float64) - target.astype(np.float64)
    return float(np.sqrt(np.mean(diff ** 2)))


# ---------------------------------------------------------------------------
# Fitness function (used by the GA)
# ---------------------------------------------------------------------------

def evaluate(individual: np.ndarray, target: np.ndarray | None = None) -> float:
    """
    Evaluate the fitness of an individual.

    Renders the individual to an image and computes RMSE against the target.

    Parameters
    ----------
    individual : np.ndarray, shape (num_triangles, 10)
    target     : np.ndarray, shape (H, W, 3), optional
        If None, the default target image is loaded from disk.

    Returns
    -------
    float
        Fitness value (RMSE — lower is better).
    """
    if target is None:
        target = load_target()
    rendered = render_individual(individual)
    return rmse(rendered, target)
