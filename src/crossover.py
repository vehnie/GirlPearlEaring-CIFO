"""
crossover.py

Crossover operators for the triangle-based genetic algorithm.

Methods:
    - Triangle-level single-point crossover
    - Uniform triangle swap crossover
"""

import numpy as np


def triangle_single_point_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Split at triangle index i, child gets triangles 0..i from parent A and i+1..99 from parent B
    """
    num_triangles = parent_a.shape[0]

    if parent_a.shape != parent_b.shape:
        raise ValueError("Parents must have the same shape.")

    i = rng.integers(1, num_triangles)

    child = np.empty_like(parent_a)

    child[:i] = parent_a[:i]
    child[i:] = parent_b[i:]

    return child


def uniform_triangle_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Uniform triangle crossover.

    Each triangle is independently inherited from parent A or B
    with probability 0.5.
    """
    if parent_a.shape != parent_b.shape:
        raise ValueError("Parents must have the same shape.")

    num_triangles = parent_a.shape[0]
    mask = rng.random(num_triangles) < 0.5

    child = np.empty_like(parent_a)

    for i in range(num_triangles):
        if mask[i]:
            child[i] = parent_a[i]
        else:
            child[i] = parent_b[i]

    return child


def crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    method: str = "single_point",
    rng: np.random.Generator | None = None
) -> np.ndarray:
    """
    Wrapper for crossover methods.
    """
    if rng is None:
        rng = np.random.default_rng()

    method = method.lower()

    if method == "single_point":
        return triangle_single_point_crossover(parent_a, parent_b, rng)

    if method == "uniform":
        return uniform_triangle_crossover(parent_a, parent_b, rng)

    raise ValueError("Unknown crossover method. Use 'single_point' or 'uniform'.")