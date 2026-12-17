"""
Run all methods on breast TCGA (5-fold CV), as for Fig. 6.

    simulation_ours_and_baselines.py  iFA (no T, lambda = 0, .25, .5, .75, .9), PCA, PLS, SPCA, Y as factors
    simulation_sofa.py                SOFA, one process per fold
    simulation_mofa.py                MOFA   (K = 20; dataset and K are set inside the script)
    simulation_ivae.py                iVAE   (K = 20; dataset and K are set inside the script)

Results (.npz) are written to output/; convert them with export_results.py.

Usage (from experiments/real_data, after prepare_breastTCGA.py):
    python runner.py                 # all methods, K = 20
    python runner.py ours sofa       # a subset of methods
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import subprocess
import sys

X_NAME, Y_NAME = "breastTCGA", "breastTCGA_y"
KS = ["20"]
N_FOLDS = 5

methods = sys.argv[1:] or ["ours", "sofa", "mofa", "ivae"]
procs = []
for K in KS:
    if "ours" in methods:
        procs.append(subprocess.Popen(["python", "simulation_ours_and_baselines.py", X_NAME, Y_NAME, K]))
    if "sofa" in methods:
        for fold in range(N_FOLDS):
            procs.append(subprocess.Popen(["python", "simulation_sofa.py", X_NAME, Y_NAME, K, str(fold)]))
if "mofa" in methods:
    procs.append(subprocess.Popen(["python", "simulation_mofa.py"]))
if "ivae" in methods:
    procs.append(subprocess.Popen(["python", "simulation_ivae.py"]))

for p in procs:
    p.wait()
