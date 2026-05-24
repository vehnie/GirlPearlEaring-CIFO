# 🧬 Girl with a Pearl Earring — Triangle Approximation
### CIFO Group Project — NOVA IMS 2025/2026

A genetic algorithm that reconstructs Vermeer's *Girl with a Pearl Earring* using **100 semi-transparent triangles**, minimising pixel-level RMSE against the original 300×400 image.

> **Deadline:** 28 May 2026, 00:01 · **Submission:** Moodle (`GROUP_X.pdf` + `GROUP_X.zip`)

---

## 📁 Repository Structure

```
cifo-project/
│
├── data/
│   ├── target.png                   # Original 300x400 reference image
│   └── snapshots/                   # Best-individual images saved per N generations
│
├── src/
│   ├── representation.py            # Triangle & Individual encoding (Anastasiia)
│   ├── rendering.py                 # Triangle → image rasterisation (Miguel)
│   ├── fitness.py                   # RMSE + optional perceptual metric (Miguel)
│   ├── selection.py                 # Tournament, roulette, rank-based (Anastasiia)
│   ├── crossover.py                 # Triangle-level & gene-level operators (Anastasiia + D)
│   ├── mutation.py                  # Vertex jitter, color shift, full reset (Tiago)
│   ├── ga.py                        # Main GA loop, elitism, termination (Anastasiia)
│   ├── challenge.py                 # Challenge implementation (Sílvia)
│   └── utils.py                     # Logging, plotting, config loading (Sílvia)
│
├── experiments/
│   ├── configs/                     # YAML/JSON configs per experiment run
│   ├── logs/                        # Fitness history CSVs per run
│   └── figures/                     # Convergence plots, comparison charts
│
├── notebooks/
│   ├── 01_eda_target.ipynb                       # Target image analysis — color distribution, regions (Miguel)
│   ├── 02_ga_loop_elitism_test.ipynb             # GA loop sanity checks and elitism validation
│   ├── 03_parameter_sweep_analysis.ipynb         # One-factor parameter sweep analysis (Tiago)
│   ├── 04_random_search_analysis.ipynb           # Broad configuration random-search analysis
│   ├── 05_improved_ga.ipynb                      # Improved GA comparisons and candidate configurations
│   ├── 06_statistical_comparison.ipynb           # Multi-seed comparison of top configurations
│   ├── 07_challenge_analysis.ipynb               # Challenge #3 component ablation study (Sílvia)
│   ├── 08_final_results.ipynb                    # Final figures for the report (Sílvia)
│   └── 09_smart_initialization_appendix.ipynb    # Target-dependent side experiment
│
├── report/
│   └── GROUP_X.pdf                  # Final report — max 10 pages (Sílvia lead)
│
├── requirements.txt
├── README.md
├── run.py                           # CLI entry point for GA runs
└── .gitignore
```

---

## 🧩 Representation

Each **individual** is a list of 100 triangles, rendered in order (first = back, last = front).

Each **triangle** is encoded as a flat vector of 10 genes:

| Gene | Symbol | Range | Description |
|------|--------|-------|-------------|
| 0–1 | x₁, y₁ | [0, 300], [0, 400] | Vertex 1 |
| 2–3 | x₂, y₂ | [0, 300], [0, 400] | Vertex 2 |
| 4–5 | x₃, y₃ | [0, 300], [0, 400] | Vertex 3 |
| 6 | r | [0, 255] | Red channel |
| 7 | g | [0, 255] | Green channel |
| 8 | b | [0, 255] | Blue channel |
| 9 | α | [0.0, 1.0] | Opacity |

**Chromosome length:** 100 triangles × 10 genes = **1000 genes per individual**.

> **Design decisions to justify in report:** Why flat vector vs. object-oriented triangles? Why these value ranges? Whether to allow triangles to extend outside the canvas. Whether alpha is continuous or discretised.

---

## 🎯 Fitness Function

**Primary metric — RMSE (Root Mean Squared Error):**

```
RMSE = sqrt( (1 / (W × H × 3)) × Σ (pixel_original - pixel_generated)² )
```

Computed pixel-by-pixel across all 3 RGB channels over the 300×400 image. **Lower is better.**

> **Performance note:** Fitness evaluation is the bottleneck — each generation evaluates `pop_size` individuals, each requiring rendering 100 triangles and comparing 360,000 pixel values. NumPy vectorisation and optional GPU rendering (OpenCV/Cairo) are critical.

---

## ⚙️ GA Components

### Selection
- **Tournament selection** (default, k=3) — robust baseline
- **Roulette wheel** — for comparison experiments
- **Rank-based** — alternative if fitness landscape is flat

### Crossover
- **Triangle-level single-point** *(Anastasiia)* — split at triangle index i, child gets triangles 0..i from parent A and i+1..99 from parent B
- **Uniform triangle swap** *(Anastasiia)* — each triangle independently inherited from parent A or B with probability 0.5
- **Gene-level crossover** *(Sílvia)* — single-point or uniform at the gene level (within-triangle mixing)

### Mutation
- **Vertex jitter** — add Gaussian noise N(0, σ) to vertex coordinates
- **Color perturbation** — add Gaussian noise to RGB channels and scaled alpha noise, clamp to valid range
- **Triangle reset** — replace entire triangle with a new random one (low probability)
- **Swap mutation** — swap rendering order of two triangles (affects z-order)
- **Adaptive σ** — decrease mutation magnitude as fitness improves

### Elitism
Top N individuals (default N=1) pass directly to the next generation.

---

## 🏆 Challenge

**Chosen challenge: #3 — Component Contribution Analysis**

Evaluate the individual contribution of mutation, crossover, and selection to the final result through a controlled ablation study:

| Experiment | Selection | Crossover | Mutation | Purpose |
|------------|-----------|-----------|----------|---------|
| Full GA | ✓ | ✓ | ✓ | Baseline — all components active |
| No crossover | ✓ | ✗ | ✓ | Isolate mutation's contribution |
| No mutation | ✓ | ✓ | ✗ | Isolate crossover's contribution |
| Random selection | Random | ✓ | ✓ | Isolate selection pressure's effect |
| Mutation only | Random | ✗ | ✓ | Pure random search with mutation |

Each experiment runs **5× with different seeds** for statistical robustness. Compare convergence curves (fitness vs. generation) and final image quality.

> **Alternative (if group prefers):** Challenge #1 with CIEDE2000 or SSIM as a perceptual fitness metric.

---

## 👥 Team & Responsibilities

| Member | Role | Primary Responsibilities |
|--------|------|--------------------------|
| **Anastasiia** | GA Architect | Representation design, selection operators, triangle-level crossover, main GA loop (`ga.py`), elitism, termination criteria |
| **Miguel** | Rendering & Fitness | Triangle rendering pipeline (`rendering.py`), RMSE fitness function, target image EDA, performance optimisation |
| **Tiago** | Mutation & Experiments | All mutation operators, adaptive mutation, experiment config framework, parameter sweep runs, convergence logging |
| **Sílvia** | Challenge, Tooling & Report Lead | Gene-level crossover operators (co-own with Anastasiia), logging/plotting/config utils (`utils.py`), challenge implementation & analysis, report writing (lead), submission packaging |

> **Cross-cutting:** All members contribute to the report. All members must understand all code for the oral defense.

---

## 🗓️ Project Timeline

| Week | Dates | Milestones | Owner(s) |
|------|-------|------------|----------|
| **W1–2** | Mar 23–Apr 5 | Repo setup, representation design finalised, rendering pipeline working, basic RMSE fitness, logging/config utils scaffolded. *Easter break — no classes, prep work only.* | Anastasiia + Miguel, Sílvia |
| **W3** | Apr 6–12 | GA covered in class. Selection + triangle-level crossover implemented, gene-level crossover started, first end-to-end GA run | Anastasiia + Sílvia, Tiago |
| **W4** | Apr 13–19 | Mutation operators complete, gene-level crossover complete, GA loop with elitism working, first recognisable results | Tiago + Anastasiia + Sílvia |
| **W5** | Apr 20–26 | GA producing recognisable results, plotting utils finalised, initial parameter tuning | Anastasiia + Tiago, Sílvia |
| **W6** | Apr 27–May 3 | Parameter tuning continues, challenge implementation started | Anastasiia + Tiago, Sílvia |
| **W7** | May 4–10 | Challenge experiments running, experiment logging framework ready | Sílvia + Tiago |
| **W8** | May 11–17 | All experiments complete, final best results generated, report v1 drafted | Sílvia (report), all (review) |
| **W9** | May 18–24 | Report v2 with all figures integrated, code cleanup and documentation | Sílvia + Anastasiia |
| **W10** | May 25–28 | Final report polish, code review, upload `GROUP_X.pdf` + `GROUP_X.zip` to Moodle | All |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-org/cifo-project.git
cd cifo-project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the GA
```bash
# Default configuration
python run.py --config experiments/configs/default.yaml

# Custom parameters
python run.py --pop-size 100 --generations 5000 --mutation-rate 0.05 --crossover-rate 0.8

# Challenge ablation — no crossover
python run.py --config experiments/configs/no_crossover.yaml --seed 42
```

### 4. View results
```bash
# Plot convergence curve
python -m src.utils plot --log experiments/logs/run_001.csv

# Generate comparison figure
python -m src.utils compare --runs experiments/logs/run_001.csv experiments/logs/run_002.csv
```

---

## 📊 Experiment Tracking

Each run saves:
- `experiments/logs/<run_id>.csv` — generation, best_fitness, avg_fitness, worst_fitness, timestamp
- `data/snapshots/<run_id>/gen_<N>.png` — best individual rendered every N generations
- `experiments/configs/<run_id>.yaml` — full config snapshot for reproducibility

---

## 📋 Submission Checklist

- [ ] All source code documented and working
- [ ] Report PDF — max 10 pages, margins 2.5cm, font 11pt, spacing 1.15 (`report/GROUP_X.pdf`)
- [ ] Report justifies: representation, fitness function, operator choices, challenge results
- [ ] Report does NOT explain what a GA is (professor's instruction)
- [ ] Code matches report claims (discrepancies = severe penalty)
- [ ] All files zipped as `GROUP_X.zip`
- [ ] Both PDF and ZIP uploaded to Moodle before **May 28, 00:01**
- [ ] All 4 members prepared for oral defense on any part of the project

---

## ⚙️ Requirements

Key dependencies (see `requirements.txt` for pinned versions):

- `numpy`
- `Pillow` or `opencv-python` — image rendering
- `matplotlib` — plotting & visualisation
- `pyyaml` — experiment configs
- `tqdm` — progress bars

Optional:
- `numba` — JIT compilation for fitness evaluation speedup
- `scikit-image` — for SSIM if pursuing Challenge #1

---

## 📄 License

Academic project — NOVA IMS Computational Intelligence for Optimization, 2025/2026.
