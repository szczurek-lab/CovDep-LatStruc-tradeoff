# Covariate Dependence (CovDep) vs Latent Structure (LatStruc) in Representation Learning

Repository for the paper

> Małgorzata Łazęcka and Ewa Szczurek. 2027.
> **The Trade-off Between Covariate Dependence and Latent Structure in Representation Learning.**
> In *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)*,
> August 01–05, 2027, San Jose, CA, USA. ACM, New York, NY, USA, 12 pages.
> https://doi.org/10.1145/3862868.3871111
>
> arXiv: https://arxiv.org/abs/2608.16245

## Overview

This repository provides:

- **closed-form optimal transformations** of a latent space ($`T_0^*`$, $`T_\lambda^*`$, $`T_1^*`$, $`T_{ex}^*`$) that move a representation along this trade-off,
- **iFA** (informed Factor Analysis), a probabilistic factor model whose first $P$ factors are informed by covariates, with the transformations built in.

## Repository layout

| Folder | Contents |
|---|---|
| [`src/iFA/`](src/iFA) | the iFA model |
| [`src/toolkit/`](src/toolkit) | supporting code used by the experiments, figures and tutorial (see below) |
| [`experiments/`](experiments) | scripts that run the paper's experiments: `embeddings/`, `simulations/`, `real_data/` |
| [`results/`](results) | experiment results (`.csv`), in the same three folders |
| [`figures/`](figures) | notebooks that make the paper's figures from `results/` |
| [`tutorial/`](tutorial) | [`tutorial_PN.ipynb`](tutorial/tutorial_PN.ipynb): one simulation (scenario PN), the transformations and iFA |
| [`supplementary_material/`](supplementary_material) | `supplement.pdf`, `poster.pdf` |

## Poster

[![Poster](supplementary_material/poster.png)](supplementary_material/poster.pdf)

## Funding

M. Ł. was supported by the Polish National Science Centre, Poland (SONATA BIS grant No. 2020/38/E/NZ2/00305).

Funded by the European Union. This project has received funding from the European Union's Horizon Europe research and innovation programme under grant agreement No. 101136552 (SPACETIME). Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union. Neither the European Union nor the granting authority can be held responsible for them.