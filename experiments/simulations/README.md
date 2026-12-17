# Simulations

| Script | What |
|---|---|
| `simulation_ours_and_baselines.py` | iFA (no $T$; fine-tuned with $\lambda = 0, 0.25, 0.5, 0.75, 1$), PCA, PLS, supervised PCA (Bair; Barshan), Y as factors |
| `simulation_sofa.py` | SOFA with scaling factors 0.01–0.1 |
| `simulation_mofa.py` | MOFA |
| `simulation_ivae.py` | iVAE |
| `data_generation.py` | the generative model and the scenarios |
| `simulation_utils.py`, `dci.py` | evaluation metrics |
| `runner.py` | runs everything |
| `export_results.py` | converts the `.npz` outputs to one csv; with `--consistency-out`, also the iFA diagnostics of the `vary_N` sweep (Fig. S18) |

## Script arguments and their names in the paper

Each script takes `<sweep> <scenario> <beta_type>` (SOFA also the parameter index) and runs 20
replicates per parameter value, writing `.npz` files to `output/`.

| Scenario in the scripts | Paper |
|---|---|
| `pos_neg_strong4` | 1 (PN) |
| `AR_strong3` | 2 (AR) |
| `strong_same4` | 3 (P) |
| `neg_same` | 4 (N) |

`beta_type = M` is $\beta = (0.9, 0.75, 0.6, 0.45, 0.3)$. Sweeps: `vary_alpha` (covariate
correlations, $\alpha = 0, .25, .5, .75, 1$), `vary_beta` (factor–covariate associations,
$b = 1/3, \dots, 1$), `vary_N` (sample size), `vary_noise` (noise-to-signal ratio).

