import argparse
import os

from src.ga import run_ga
from src.fitness import load_target
from src.rendering import render_individual
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Run the triangle GA")
    parser.add_argument("--pop-size", type=int, default=50)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--selection-method", type=str, default="tournament",
                        choices=["tournament", "roulette", "rank"])
    parser.add_argument("--tournament-k", type=int, default=3)
    parser.add_argument("--crossover-method", type=str, default="single_point",
                        choices=["single_point", "uniform", "gene_single_point", "gene_uniform"])
    parser.add_argument("--crossover-rate", type=float, default=0.8)
    parser.add_argument("--mutation-method", type=str, default="gaussian",
                        choices=["gaussian", "vertex_jitter", "color_perturbation", "triangle_reset", "swap", "adaptive"])
    parser.add_argument("--mutation-rate", type=float, default=0.1)
    parser.add_argument("--sigma", type=float, default=10.0)
    parser.add_argument("--elite-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--early-stop", type=int, default=0,
                        help="Stop if no improvement for N generations (0=disabled)")
    parser.add_argument("--snapshot-interval", type=int, default=0,
                        help="Save best image every N generations (0=disabled)")
    parser.add_argument("--snapshot-dir", type=str, default="data/snapshots")
    args = parser.parse_args()

    target = load_target()

    best_individual, best_fitness, history = run_ga(
        target_image=target,
        pop_size=args.pop_size,
        generations=args.generations,
        selection_method=args.selection_method,
        tournament_k=args.tournament_k,
        crossover_method=args.crossover_method,
        crossover_rate=args.crossover_rate,
        mutation_method=args.mutation_method,
        mutation_rate=args.mutation_rate,
        sigma=args.sigma,
        elite_size=args.elite_size,
        seed=args.seed,
        early_stop_generations=args.early_stop,
        snapshot_interval=args.snapshot_interval,
        snapshot_dir=args.snapshot_dir
    )

    print("Final best fitness:", best_fitness)
    os.makedirs("data/snapshots", exist_ok=True)

    img = render_individual(best_individual)
    Image.fromarray(img).save("data/snapshots/ga_result.png")


if __name__ == "__main__":
    main()
