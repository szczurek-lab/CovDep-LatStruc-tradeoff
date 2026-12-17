# Figures

Notebooks that make the figures (and tables) of the paper, the supplement, and additional ones. They read
the `.csv` files in [`../results/`](../results) and save every figure
as a PNG/PDF to [`saved/`](saved).


| Notebook | Contents | Data |
|---|---|---|
| [`01_theory_scenarios.ipynb`](01_theory_scenarios.ipynb) | Figs. S10–S13 A–C (generative covariances, covariances after $T_{ex}$, $T_0$, $T_{1/2}$, $T_1$, frontier of $T_\lambda$) for the four scenarios; Fig. 5 (population disentanglement metrics along $\alpha$, scenario PN) | none: population covariances |
| [`02_posthoc_embeddings.ipynb`](02_posthoc_embeddings.ipynb) | Fig. 2 (post-hoc transformations of CLIP, DINOv2 and ViT embeddings, train vs held-out, 20 animal classes, `fig2_heldout_tradeoff_20classes`); Fig. S8 (the same with all 40 classes, no $T_{ex}$, `figS8_heldout_tradeoff_40classes`); Fig. S9 (correlation matrices); Fig. 3 (generation and classification, one fixed classifier, $P = 20$, `fig3_generated_classification`); the previous version of Fig. 2, fitted on all images (`fig2_posthoc_tradeoff_previous_version`); tables of the held-out evaluation and of the generation-and-classification experiment | `results/embeddings/` |
| [`03_simulations_real_data.ipynb`](03_simulations_real_data.ipynb) | Fig. 4 (trade-off for scenarios PN and N); Figs. S10–S13 D (methods, basic and reduced settings); Figs. S14–S17 (metrics along the $\alpha$ and $b$ sweeps); Fig. 6 (breast TCGA, $K = 20$) | `results/simulations/`, `results/real_data/` |
| [`04_consistency.ipynb`](04_consistency.ipynb) | Fig. S18 (consistency of iFA (no T) as $N$ grows, scenario PN): A recovery of $\beta_p$, B its squared error, C cosine similarity to the true factors; Fig. S19 (runtime) | `results/simulations/consistency.csv`, `results/simulations/runtime.csv` |

The plotting code is in [`src/toolkit/plotting.py`](../src/toolkit/plotting.py), and
[`src/toolkit/results.py`](../src/toolkit/results.py) reads the csv files.

