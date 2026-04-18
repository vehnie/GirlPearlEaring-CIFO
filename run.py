import argparse
import os

import yaml
from PIL import Image

from src.ga import run_ga
from src.fitness import load_target
from src.rendering import render_individual


DEFAULTS = {
    "pop_size": 50,
    "generations": 200,
    "selection_method": "tournament",
    "tournament_k": 3,
    "crossover_method": "single_point",
    "crossover_rate": 0.8,
    "mutation_method": "gaussian",
    "mutation_rate": 0.1,
    "sigma": 10.0,
    "elite_size": 1,
    "seed": None,
    "early_stop_generations": 0,
    "snapshot_interval": 0,
    "snapshot_dir": "data/snapshots",
}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Run the triangle GA")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to a YAML config file (overrides defaults; CLI args override config)")
    parser.add_argument("--run-id", type=str, default=None,
                        help="Name for the log file (default: 'run')")
    parser.add_argument("--pop-size", type=int)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--selection-method", type=str,
                        choices=["tournament", "roulette", "rank"])
    parser.add_argument("--tournament-k", type=int)
    parser.add_argument("--crossover-method", type=str,
                        choices=["single_point", "uniform", "gene_single_point", "gene_uniform"])
    parser.add_argument("--crossover-rate", type=float)
    parser.add_argument("--mutation-method", type=str,
                        choices=["gaussian", "vertex_jitter", "color_perturbation", "triangle_reset", "swap", "adaptive"])
    parser.add_argument("--mutation-rate", type=float)
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--elite-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--early-stop", type=int)
    parser.add_argument("--snapshot-interval", type=int)
    parser.add_argument("--snapshot-dir", type=str)
    args = parser.parse_args()

    # Priority: defaults < config file < CLI args
    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(load_config(args.config))

    cli_overrides = {
        "run_id": args.run_id,
        "pop_size": args.pop_size,
        "generations": args.generations,
        "selection_method": args.selection_method,
        "tournament_k": args.tournament_k,
        "crossover_method": args.crossover_method,
        "crossover_rate": args.crossover_rate,
        "mutation_method": args.mutation_method,
        "mutation_rate": args.mutation_rate,
        "sigma": args.sigma,
        "elite_size": args.elite_size,
        "seed": args.seed,
        "early_stop_generations": args.early_stop,
        "snapshot_interval": args.snapshot_interval,
        "snapshot_dir": args.snapshot_dir,
    }
    cfg.update({k: v for k, v in cli_overrides.items() if v is not None})

    target = load_target()

    best_individual, best_fitness, history = run_ga(
        target_image=target,
        pop_size=cfg["pop_size"],
        generations=cfg["generations"],
        selection_method=cfg["selection_method"],
        tournament_k=cfg["tournament_k"],
        crossover_method=cfg["crossover_method"],
        crossover_rate=cfg["crossover_rate"],
        mutation_method=cfg["mutation_method"],
        mutation_rate=cfg["mutation_rate"],
        sigma=cfg["sigma"],
        elite_size=cfg["elite_size"],
        seed=cfg["seed"],
        early_stop_generations=cfg["early_stop_generations"],
        snapshot_interval=cfg["snapshot_interval"],
        snapshot_dir=cfg["snapshot_dir"],
    )

    print("Final best fitness:", best_fitness)
    os.makedirs("data/snapshots", exist_ok=True)

    img = render_individual(best_individual)
    Image.fromarray(img).save("data/snapshots/ga_result.png")

    # Save convergence log
    run_id = cfg.get("run_id", "run")
    log_dir = "experiments/logs"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{run_id}.csv")

    import csv
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "best_fitness", "avg_fitness", "worst_fitness"])
        for i, (b, a, w) in enumerate(zip(
            history["best_fitness"], history["avg_fitness"], history["worst_fitness"]
        )):
            writer.writerow([i + 1, b, a, w])

    print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
