import unittest

import numpy as np

from run import DEFAULTS, load_config
from src.crossover import crossover
from src.fitness import rmse
from src.mutation import multi_mutation
from src.rendering import render_individual_downscaled, render_individual_fast
from src.representation import (
    ALPHA_MAX,
    ALPHA_MIN,
    NUM_TRIANGLES,
    RGB_MAX,
    RGB_MIN,
    X_MAX,
    X_MIN,
    Y_MAX,
    Y_MIN,
    clamp_individual,
    random_individual,
)
from src.selection import select_parent


class CoreBehaviorTests(unittest.TestCase):
    def test_random_individual_matches_shape_and_bounds(self):
        individual = random_individual(np.random.default_rng(1))

        self.assertEqual(individual.shape, (NUM_TRIANGLES, 10))
        self.assertTrue(np.all((individual[:, 0:6:2] >= X_MIN) & (individual[:, 0:6:2] <= X_MAX)))
        self.assertTrue(np.all((individual[:, 1:6:2] >= Y_MIN) & (individual[:, 1:6:2] <= Y_MAX)))
        self.assertTrue(np.all((individual[:, 6:9] >= RGB_MIN) & (individual[:, 6:9] <= RGB_MAX)))
        self.assertTrue(np.all((individual[:, 9] >= ALPHA_MIN) & (individual[:, 9] <= ALPHA_MAX)))

    def test_clamp_individual_enforces_gene_ranges(self):
        individual = np.full((NUM_TRIANGLES, 10), -999.0, dtype=np.float32)
        individual[:, 2] = 999.0
        individual[:, 3] = 999.0
        individual[:, 6:9] = 999.0
        individual[:, 9] = 2.0

        clamped = clamp_individual(individual)

        self.assertTrue(np.all(clamped[:, 0:6:2] >= X_MIN))
        self.assertTrue(np.all(clamped[:, 0:6:2] <= X_MAX))
        self.assertTrue(np.all(clamped[:, 1:6:2] >= Y_MIN))
        self.assertTrue(np.all(clamped[:, 1:6:2] <= Y_MAX))
        self.assertTrue(np.all(clamped[:, 6:9] >= RGB_MIN))
        self.assertTrue(np.all(clamped[:, 6:9] <= RGB_MAX))
        self.assertTrue(np.all(clamped[:, 9] >= ALPHA_MIN))
        self.assertTrue(np.all(clamped[:, 9] <= ALPHA_MAX))

    def test_renderers_return_expected_image_shapes_and_zero_self_rmse(self):
        individual = random_individual(np.random.default_rng(2))

        full = render_individual_fast(individual)
        downscaled = render_individual_downscaled(individual)

        self.assertEqual(full.shape, (400, 300, 3))
        self.assertEqual(downscaled.shape, (200, 150, 3))
        self.assertEqual(full.dtype, np.uint8)
        self.assertEqual(downscaled.dtype, np.uint8)
        self.assertEqual(rmse(full, full), 0.0)

    def test_crossover_and_mutation_preserve_shape_and_bounds(self):
        rng = np.random.default_rng(3)
        parent_a = random_individual(rng)
        parent_b = random_individual(rng)

        child = crossover(parent_a, parent_b, method="uniform", rng=rng)
        mutant = multi_mutation(child, rng=rng, sigma=10.0, mutation_rate=0.2)

        self.assertEqual(mutant.shape, parent_a.shape)
        self.assertTrue(np.all((mutant[:, 0:6:2] >= X_MIN) & (mutant[:, 0:6:2] <= X_MAX)))
        self.assertTrue(np.all((mutant[:, 1:6:2] >= Y_MIN) & (mutant[:, 1:6:2] <= Y_MAX)))
        self.assertTrue(np.all((mutant[:, 6:9] >= RGB_MIN) & (mutant[:, 6:9] <= RGB_MAX)))
        self.assertTrue(np.all((mutant[:, 9] >= ALPHA_MIN) & (mutant[:, 9] <= ALPHA_MAX)))

    def test_selection_returns_a_copy(self):
        rng = np.random.default_rng(4)
        population = np.array([random_individual(rng) for _ in range(4)], dtype=np.float32)
        original = population.copy()
        fitness = np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float32)

        selected = select_parent(population, fitness, method="rank", rng=rng)
        selected[:] = -1.0

        np.testing.assert_array_equal(population, original)

    def test_default_yaml_matches_cli_defaults(self):
        config = load_config("experiments/configs/default.yaml")

        for key, value in config.items():
            self.assertEqual(DEFAULTS[key], value, key)


if __name__ == "__main__":
    unittest.main()
