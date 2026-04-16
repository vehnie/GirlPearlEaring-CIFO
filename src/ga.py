"""
ga.py

Main genetic algorithm loop for the triangle-based image reconstruction problem.

    - initialize population
    - evaluate fitness
    - select parents
    - apply crossover
    - apply mutation
    - apply elitism
    - track fitness history
"""

import os

import numpy as np
from PIL import Image

from src.representation import random_individual, NUM_TRIANGLES
from src.selection import select_parent
from src.crossover import crossover
from src.mutation import (
    gaussian_mutation,
    vertex_jitter,
    color_perturbation,
    triangle_reset,
    swap_mutation,
    adaptive_mutation,
)
from src.fitness import evaluate
from src.rendering import render_individual


def initialize_population(
    pop_size: int,
    rng: np.random.Generator,
    num_triangles: int = NUM_TRIANGLES
) -> np.ndarray:
    """
    Create the initial population.
    """
    return np.array(
        [random_individual(rng, num_triangles=num_triangles) for _ in range(pop_size)],
        dtype=np.float32
    )


def evaluate_population(
    population: np.ndarray,
    target_image: np.ndarray
) -> np.ndarray:
    """
    Evaluate all individuals in the population.
    Lower fitness is better.
    """
    return np.array(
        [evaluate(individual, target_image) for individual in population],
        dtype=np.float32
    )


def mutate_child(
    child: np.ndarray,
    rng: np.random.Generator,
    mutation_method: str,
    mutation_rate: float,
    generation: int,
    generations: int,
    sigma: float
) -> np.ndarray:
    """
    Apply the chosen mutation operator to one child.
    """
    if mutation_method == "gaussian":
        return gaussian_mutation(child, rng=rng, sigma=sigma, mutation_rate=mutation_rate)

    if mutation_method == "vertex_jitter":
        return vertex_jitter(child, rng=rng, sigma=sigma, mutation_rate=mutation_rate)

    if mutation_method == "color_perturbation":
        return color_perturbation(child, rng=rng, sigma=sigma, mutation_rate=mutation_rate)

    if mutation_method == "triangle_reset":
        return triangle_reset(child, rng=rng, mutation_rate=mutation_rate)

    if mutation_method == "swap":
        return swap_mutation(child, rng=rng, mutation_rate=mutation_rate)

    if mutation_method == "adaptive":
        return adaptive_mutation(
            child,
            rng=rng,
            generation=generation,
            max_generations=generations,
            sigma_initial=sigma,
            sigma_final=1.0,
            mutation_rate=mutation_rate
        )

    raise ValueError(
        "Unknown mutation method. Use 'gaussian', 'vertex_jitter', "
        "'color_perturbation', 'triangle_reset', 'swap', or 'adaptive'."
    )


def run_ga(
    target_image: np.ndarray,
    pop_size: int = 50,
    generations: int = 100,
    selection_method: str = "tournament",
    tournament_k: int = 3,
    crossover_method: str = "single_point",
    crossover_rate: float = 0.8,
    mutation_method: str = "gaussian",
    mutation_rate: float = 0.1,
    sigma: float = 10.0,
    elite_size: int = 1,
    seed: int | None = None,
    early_stop_generations: int = 0,
    snapshot_interval: int = 0,
    snapshot_dir: str = "data/snapshots"
):
    """
    Run the genetic algorithm.

    Parameters
    ----------
    target_image : np.ndarray
        Target image to approximate.
    pop_size : int
        Population size.
    generations : int
        Number of generations.
    selection_method : str
        'tournament', 'roulette', or 'rank'
    tournament_k : int
        Tournament size for tournament selection.
    crossover_method : str
        'single_point' or 'uniform'
    crossover_rate : float
        Probability of applying crossover (otherwise child = copy of parent A).
    mutation_method : str
        'gaussian', 'uniform', or 'adaptive'
    mutation_rate : float
        Mutation probability.
    sigma : float
        Sigma for gaussian/adaptive mutation.
    elite_size : int
        Number of best individuals copied directly to next generation.
    seed : int | None
        Random seed.
    early_stop_generations : int
        Stop if best fitness doesn't improve for this many generations. 0 = disabled.
    snapshot_interval : int
        Save best individual image every N generations. 0 = disabled.
    snapshot_dir : str
        Directory for snapshot images.

    Returns
    -------
    best_individual : np.ndarray
    best_fitness : float
    history : dict
    """
    rng = np.random.default_rng(seed)

    population = initialize_population(pop_size, rng)
    history = {
        "best_fitness": [],
        "avg_fitness": [],
        "worst_fitness": []
    }

    best_individual = None
    best_fitness = float("inf")
    generations_without_improvement = 0

    if snapshot_interval > 0:
        os.makedirs(snapshot_dir, exist_ok=True)

    for generation in range(generations):
        fitness = evaluate_population(population, target_image)
        sorted_indices = np.argsort(fitness)

        current_best_idx = sorted_indices[0]
        current_best_fitness = float(fitness[current_best_idx])

        if current_best_fitness < best_fitness:
            best_fitness = current_best_fitness
            best_individual = population[current_best_idx].copy()
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1

        history["best_fitness"].append(float(fitness[sorted_indices[0]]))
        history["avg_fitness"].append(float(np.mean(fitness)))
        history["worst_fitness"].append(float(fitness[sorted_indices[-1]]))

        # Save snapshot of best individual every N generations
        if snapshot_interval > 0 and (generation + 1) % snapshot_interval == 0:
            img = render_individual(best_individual)
            path = os.path.join(snapshot_dir, f"gen_{generation + 1}.png")
            Image.fromarray(img).save(path)

        new_population = []

        # Elitism: keep top N individuals
        for idx in sorted_indices[:elite_size]:
            new_population.append(population[idx].copy())

        # Create the rest of the new population
        while len(new_population) < pop_size:
            parent_a = select_parent(
                population,
                fitness,
                method=selection_method,
                rng=rng,
                k=tournament_k
            )

            parent_b = select_parent(
                population,
                fitness,
                method=selection_method,
                rng=rng,
                k=tournament_k
            )

            if rng.random() < crossover_rate:
                child = crossover(
                    parent_a,
                    parent_b,
                    method=crossover_method,
                    rng=rng
                )
            else:
                child = parent_a.copy()

            child = mutate_child(
                child,
                rng=rng,
                mutation_method=mutation_method,
                mutation_rate=mutation_rate,
                generation=generation,
                generations=generations,
                sigma=sigma
            )

            new_population.append(child)

        population = np.array(new_population, dtype=np.float32)

        print(
            f"Generation {generation + 1}/{generations} | "
            f"Best: {history['best_fitness'][-1]:.4f} | "
            f"Avg: {history['avg_fitness'][-1]:.4f}"
        )

        # Early stopping
        if early_stop_generations > 0 and generations_without_improvement >= early_stop_generations:
            print(f"Early stop: no improvement for {early_stop_generations} generations.")
            break

    return best_individual, best_fitness, history
