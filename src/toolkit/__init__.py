"""Supporting code for the paper: latent-space transformations, simulations,
metrics, matching and baseline methods.

    transformations   - closed-form T_0, T_lambda, T_1, T_ex and the objectives J, F
    simulation        - scenarios PN, AR, P, N and the data generator
    metrics           - dependence vs structure, variance explained, held-out metrics
    disentanglement   - DCI, MIG, SAP
    matching          - pairing latents with covariates (Hungarian, Kabsch, regression)
    baselines         - PCA-based and PLS baselines
    experiment        - one simulation replicate: data, iFA and baselines, evaluation
    results           - read the csv files in results/ into the format used by plotting
    plotting          - figures in the paper's style (import explicitly; needs matplotlib, seaborn)
"""
from . import baselines, disentanglement, experiment, matching, metrics, results, simulation, transformations

__all__ = ["transformations", "simulation", "metrics", "disentanglement", "matching", "baselines",
           "experiment", "results"]
