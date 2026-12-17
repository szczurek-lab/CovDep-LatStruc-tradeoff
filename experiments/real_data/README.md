# Real data: breast TCGA

Three omics views (miRNA, mRNA, proteomics) of 150 breast cancer patients; covariates are the
indicators of the PAM50 subtypes Basal, Her2 and LumA. Methods are evaluated in 5-fold
cross-validation.

| Script | What |
|---|---|
| `get_breastTCGA.R` | exports the data from the mixOmics R package to `data/BreastTCGA/*.csv` |
| `prepare_breastTCGA.py` | standardizes the views and writes `input/breastTCGA.npz`, `input/breastTCGA_y.npz` |
| `simulation_ours_and_baselines.py` | iFA (no $T$; $\lambda = 0, 0.25, 0.5, 0.75, 0.9$), PCA, PLS, supervised PCA, Y as factors |
| `simulation_sofa.py`, `simulation_mofa.py`, `simulation_ivae.py` | SOFA, MOFA, iVAE |
| `simulation_utils.py`, `dci.py`, `data_generation.py` | helpers |
| `ds_selecting_var.py` | variance explained against $K$, used to choose the number of factors |
| `runner.py` | runs everything |
| `export_results.py` | converts the `.npz` outputs to one csv |

## Data

The `breast.TCGA` dataset of the [mixOmics](https://mixomics.org/mixdiablo/diablo-tcga-case-study/)
R package (Bioconductor), training part (`breast.TCGA$data.train`).

```bash
Rscript get_breastTCGA.R           # -> data/BreastTCGA/{mirna,mrna,protein,subtype}.csv
python prepare_breastTCGA.py       # -> input/
```
