"""
mutation.py

Mutation operators for the triangle-based image reconstruction GA.

Operators:
    - gaussian_mutation   : perturbs genes with Gaussian noise
    - uniform_mutation    : resets random triangles to new random values
    - adaptive_mutation   : gaussian mutation with sigma that decays over generations

All operators return a new individual (do not modify in-place).
All operators call clamp_individual() to enforce valid gene ranges.

Author: Tiago (Member B — Mutation & Experiments)
"""

import numpy as np

from src.representation import (
    clamp_individual,
    random_triangle,
)


def gaussian_mutation(
    individual: np.ndarray,
    rng: np.random.Generator,
    sigma: float = 10.0,
    mutation_rate: float = 0.1,
) -> np.ndarray:
    """
    Perturb individual genes with Gaussian noise.
    Each gene is mutated independently with probability mutation_rate.
    A random Gaussian offset (mean=0, std=sigma) is added to the gene.

    Parameters
    ----------
    individual    : np.ndarray, shape (num_triangles, 10)
    rng           : np.random.Generator
    sigma         : standard deviation of the Gaussian noise
    mutation_rate : probability of mutating each gene

    Returns
    -------
    np.ndarray, shape (num_triangles, 10)
    """
    mutant = individual.copy()
    mask = rng.random(mutant.shape) < mutation_rate
    noise = rng.normal(0.0, sigma, mutant.shape)
    mutant[mask] += noise[mask]
    return clamp_individual(mutant)


def uniform_mutation(
    individual: np.ndarray,
    rng: np.random.Generator,
    mutation_rate: float = 0.05,
) -> np.ndarray:
    """
    Reset random triangles to entirely new random values.
    Each triangle is replaced with probability mutation_rate.

    Parameters
    ----------
    individual    : np.ndarray, shape (num_triangles, 10)
    rng           : np.random.Generator
    mutation_rate : probability of replacing each triangle

    Returns
    -------
    np.ndarray, shape (num_triangles, 10)
    """
    mutant = individual.copy()
    for i in range(len(mutant)):
        if rng.random() < mutation_rate:
            mutant[i] = random_triangle(rng)
    return mutant


def adaptive_mutation(
    individual: np.ndarray,
    rng: np.random.Generator,
    generation: int,
    max_generations: int,
    sigma_initial: float = 20.0,
    sigma_final: float = 1.0,
    mutation_rate: float = 0.1,
) -> np.ndarray:
    """
    Gaussian mutation with sigma that decays linearly over generations.
    Early generations: large sigma -> broad exploration
    Late generations:  small sigma -> fine-grained refinement

    Parameters
    ----------
    individual      : np.ndarray, shape (num_triangles, 10)
    rng             : np.random.Generator
    generation      : current generation (0-indexed)
    max_generations : total number of generations
    sigma_initial   : starting sigma (large, for exploration)
    sigma_final     : ending sigma (small, for refinement)
    mutation_rate   : probability of mutating each gene

    Returns
    -------
    np.ndarray, shape (num_triangles, 10)
    """
    sigma = current_sigma(generation, max_generations, sigma_initial, sigma_final)
    return gaussian_mutation(individual, rng, sigma=sigma, mutation_rate=mutation_rate)


def current_sigma(
    generation: int,
    max_generations: int,
    sigma_initial: float = 20.0,
    sigma_final: float = 1.0,
) -> float:
    """
    Returns the sigma value for a given generation.
    Useful for convergence logging.
    """
    t = generation / max_generations
    return sigma_initial + (sigma_final - sigma_initial) * t
