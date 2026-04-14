from src.ga import run_ga
from src.fitness import load_target
from src.rendering import render_individual
from PIL import Image
import os


def main():
    target = load_target()

    best_individual, best_fitness, history = run_ga(
        target_image=target,
        pop_size=70,
        generations=200,
        selection_method="tournament",
        crossover_method="uniform",
        mutation_method="adaptive",
        mutation_rate=0.1,
        elite_size=1,
        seed=42
    )

    print("Final best fitness:", best_fitness)
    os.makedirs("data/snapshots", exist_ok=True)

    img = render_individual(best_individual)
    Image.fromarray(img).save("data/snapshots/ga_result.png")


if __name__ == "__main__":
    main()