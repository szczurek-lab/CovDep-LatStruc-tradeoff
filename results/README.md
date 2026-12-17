# Results

| File | Rows | Produced by |
|---|---|---|
| `embeddings/posthoc_transformations.csv` | model × representation | `experiments/embeddings/posthoc_transformations.py` |
| `embeddings/posthoc_correlations.csv` | model × representation × matrix (corr(Y, Z) or corr(Z)) × row × column (Fig. S9) | `experiments/embeddings/posthoc_transformations.py --corr-out` |
| `embeddings/heldout_metrics_40classes.csv` | CLIP, DINOv2, ViT; model × fold × representation; all 40 class indicators as covariates | `experiments/embeddings/heldout_eval.py` |
| `embeddings/heldout_metrics_20classes.csv` | the same with the 20 animal-class indicators of Fig. 2 as covariates | `experiments/embeddings/heldout_eval.py --first-class 20` |
| `embeddings/contingency_tables.csv` | CLIP, DINOv2, ViT, tabby vs Egyptian cat (Fig. 3): 20 animal-class indicators as covariates ($P = 20$), one fixed pair of classifiers trained on the real images, generated vectors mapped back with $T_\lambda^{-1}$, 20 generations; model × seed × transformation × split × true × predicted class (`original (train)` rows only for seed 0) | `experiments/embeddings/generate_and_classify.py --classifier-space original --first-class 20 --n-seeds 20` |
| `simulations/simulations.csv` | scenario × sweep × parameter value × method × replicate | `experiments/simulations/export_results.py` |
| `simulations/consistency.csv` | N × replicate × factor $p$ for iFA (no T), scenario PN: true and estimated $\beta_p$, $(\hat\beta_p - \beta_p)^2$, $`\lvert\cos(\hat z_p, z_p^*)\rvert`$ (Fig. S18) | `experiments/simulations/export_results.py --consistency-out` |
| `simulations/runtime.csv` | method × replicate runtime (s) of the setting used for Fig. S19 (earlier run, scenario `pos_neg_1`, $\beta$ type O, $\alpha = 1$) | exported from an earlier run |
| `real_data/breastTCGA.csv` | fold × method (K = 20) | `experiments/real_data/export_results.py` |

## Metrics

| Column | Definition |
|---|---|
| `dependence` | $\frac1P\sum_p \lvert\mathrm{corr}(z_p, y_p)\rvert$ |
| `structure` | $\lVert \mathrm{corr}(Z_{\mathrm{inf}}) - I\rVert_F$ (figures plot its square root) |
| `var_exp` | $\frac1P\sum_p R^2(z_p, X)$, variance of $X$ explained by each informed factor alone |
| `var_exp_joint` | $R^2(Z_{\mathrm{inf}}, X)$, explained by all informed factors together |
| `D`, `C`, `I`, `MIG`, `SAP`, `nSAP` | disentanglement metrics (DCI, MIG, SAP, normalised SAP) |
| `time_s` | fitting time in seconds |

## Method names

| Name | Method |
|---|---|
| `ours_no_t` | iFA without transformation |
| `ours_lam<λ>` | iFA fine-tuned with $T_\lambda$ |
| `ours_noY`, `ours_kabsch`, `ours_transformation` | iFA without covariates; then Kabsch rotation or regression rotation |
| `PCA`, `PLS`, `SPCA_Bair`, `SPCA_Barshan` | PCA, PLS, supervised PCA (Bair et al. 2006; Barshan et al. 2011) |
| `regression` | Y as factors |
| `SOFA_sf<s>`, `SOFA_Y` | SOFA with scaling factor $s$; SOFA with default settings |
| `MOFA`, `iVAE` | MOFA, iVAE |