"""
Run all simulation experiments (scenarios 1-4, parameter sweeps).

Scenario names in the scripts -> paper:
    pos_neg_strong4 -> 1 (PN),  AR_strong3 -> 2 (AR),  strong_same4 -> 3 (P),  neg_same -> 4 (N)
beta_type 'M' is beta = (0.9, 0.75, 0.6, 0.45, 0.3).

Sweeps: vary_alpha (Sigma_Y towards I), vary_beta (scale b of beta), vary_N (sample size),
vary_noise (noise-to-signal ratio).

    simulation_ours_and_baselines.py  iFA (no T, lambda = 0, .25, .5, .75, 1), PCA, PLS, SPCA, Y as factors
    simulation_sofa.py                SOFA, one process per parameter value
    simulation_mofa.py                MOFA
    simulation_ivae.py                iVAE

Each run has 20 replicates. Results (.npz) are written to output/; convert them with
export_results.py.

Usage (from experiments/simulations):
    python runner.py                        # everything
    python runner.py ours                   # only iFA and the linear baselines
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import subprocess
import sys

SCENARIOS = ["pos_neg_strong4", "AR_strong3", "strong_same4", "neg_same"]
BETA_TYPE = "M"
SWEEPS = ["vary_alpha", "vary_beta", "vary_N", "vary_noise"]
N_PARAMS = {"vary_alpha": 5, "vary_beta": 5, "vary_N": 8, "vary_noise": 5}

methods = sys.argv[1:] or ["ours", "sofa", "mofa", "ivae"]
procs = []
for scenario in SCENARIOS:
    for sweep in SWEEPS:
        if "ours" in methods:
            procs.append(subprocess.Popen(["python", "simulation_ours_and_baselines.py", sweep, scenario, BETA_TYPE]))
        if "sofa" in methods and sweep != "vary_N":
            for i in range(N_PARAMS[sweep]):
                procs.append(subprocess.Popen(["python", "simulation_sofa.py", sweep, scenario, BETA_TYPE, str(i)]))
        if "mofa" in methods and sweep != "vary_N":
            procs.append(subprocess.Popen(["python", "simulation_mofa.py", sweep, scenario, BETA_TYPE]))
        if "ivae" in methods and sweep != "vary_N":
            procs.append(subprocess.Popen(["python", "simulation_ivae.py", sweep, scenario, BETA_TYPE]))

for p in procs:
    p.wait()
