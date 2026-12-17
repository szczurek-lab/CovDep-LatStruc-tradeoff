"""
Run MOFA (Argelaguet et al. 2018, MOFA+ 2020) on the same simulation as
`simulation.py`, and produce a combined plot.

MOFA is unsupervised — it has no native way to "guide" factors by covariates.
We include it because:
  (a) it's the standard multi-view FA baseline,
  (b) it's important to show that "ours (no Y)" matches MOFA when Y is not
      used, validating our inference.

We fit MOFA on both views with K factors, no Y, and Hungarian-match the
resulting Z to Y for the trade-off plot.

Requirements (install separately):
    pip install mofapy2 mudata anndata pandas

Usage:
    python simulation.py        # produces sim_results.npz
    python simulation_mofa.py   # produces mofa_results.npz +
                                # sim_plot_with_mofa.png and var_exp version
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
import sofa
import sys
import numpy as np
import numpy.core
sys.modules.setdefault('numpy._core', numpy.core)
sys.modules.setdefault('numpy._core.multiarray', numpy.core.multiarray)
sys.modules.setdefault('numpy._core.numeric', numpy.core.numeric)
sys.modules.setdefault('numpy._core.umath', numpy.core.umath)

import warnings
import time
from sklearn.preprocessing import scale
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["OPENBLAS_NUM_THREADS"] = "1"
# os.environ["BLIS_NUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"


# import numpy as np
# import scipy.linalg
# from scipy.optimize import linear_sum_assignment
# from sklearn.preprocessing import scale
# import sys
# import time
# from concurrent.futures import ProcessPoolExecutor
# import warnings
# warnings.filterwarnings("ignore")

# --- heavy deps with guard ---
from mofapy2.run.entry_point import entry_point


# imports
from simulation_utils import *
from data_generation import *


artificial = True
real = False

file_name = 'output'
os.makedirs(file_name, exist_ok=True)


if artificial:
    N_experiments = 20
    max_workers = 5

    mofa_iter = 2000

    scenario = sys.argv[1]#'vary_beta'
    Sigma_Y = sys.argv[2]#strong_same
    beta_type = sys.argv[3]#H

    if scenario == 'vary_alpha':
        param_list = vary_alpha(name=Sigma_Y, beta_type=beta_type)
    if scenario == 'vary_N':
        param_list = vary_N(name=Sigma_Y, beta_type=beta_type)
    if scenario == "vary_noise":
        param_list = vary_noise(name=Sigma_Y, beta_type=beta_type)
    if scenario == 'vary_beta':
        param_list = vary_beta(name=Sigma_Y, beta_type=beta_type)

    param_list_all = []
    for i in range(len(param_list)):
        param_list_all_tmp = {
            'param': param_list[i],
            'param_ind': i,
            'Sigma_Y': Sigma_Y,
            'beta_type': beta_type
        }
        param_list_all.append(param_list_all_tmp)
if real:
    N_experiments = 1
    max_workers = 5

    mofa_iter = 5000

    X_name = 'breastTCGA'
    Y_name = 'breastTCGA_y'
    nfolds = 5
    K = 20
    param_list_all = []
    for i in range(nfolds):
        param_list_all_tmp = {
            'param_ind': i,
            'X_name': X_name,
            'Y_name': Y_name,
            'K': K
        }
        param_list_all.append(param_list_all_tmp)

# ------------------- MOFA fit -------------------

def fit_mofa(X_views, K, seed, convergence_mode="medium", iter=1000):
    """
    Fit MOFA on a list of view matrices. Returns Z (N x K).
    """
    import tempfile
    ent = entry_point()
    # data: list of one list per view, each containing arrays per group
    # we use a single group
    data = [[X] for X in X_views]
    view_names = [f"M{m}" for m in range(len(X_views))]
    ent.set_data_options(scale_views=False, scale_groups=False)
    ent.set_data_matrix(data, views_names=view_names,
                        groups_names=["g0"])
    ent.set_model_options(factors=K, spikeslab_weights=True, ard_weights=True,
                          ard_factors=True)
    ent.set_train_options(iter=iter, convergence_mode=convergence_mode,
                          seed=seed, verbose=False, gpu_mode=False)
    ent.build()
    ent.run()
    # save and reload? Easier: read directly from the trained model
    Z = np.asarray(ent.model.nodes["Z"].getExpectation())     # N x K
    return Z


# ------------------- single run -------------------

def one_run(seed, params):
    if artificial:
        param = params['param']

        x, y, z, w, data = generate_data(**param, seed=seed)
        x_concat = np.hstack(x)
        K = z.shape[1]
        P = y.shape[1]
        betas = params['param']['beta']
        sigma_y = params['param']['Sigma_Y']

    if real:
        X_name = params['X_name']
        Y_name = params['Y_name']
        fold = params['param_ind']
        K = params['K']

        sys.modules['numpy._core'] = np.core
        # sys.modules['numpy._core.multiarray'] = np.core.multiarray
        X = np.load("input/"+X_name+".npz", allow_pickle=True)['X'].item()
        Y = np.load("input/"+Y_name+".npz", allow_pickle=True)['X']
        # with open("input/"+X_name+'.dill', "rb") as f:
        #     X = dill.load(f)
        # with open("input/"+Y_name+'.dill', "rb") as f:
        #     Y = dill.load(f)
        P = Y.shape[1]
        X_cv, Y_cv = cross_val_dataset(X, Y, fold)

        data = X_cv
        y = Y_cv
        x = [X_cv['M'+str(i)] for i in range(len(X_cv))]
        x_concat = np.hstack(x)


    out = {}

    t0 = time.perf_counter()
    Z = fit_mofa(x, K=K, seed=seed, iter=mofa_iter)
    cols, signs = hungarian_match(Z, y)
    t1 = time.perf_counter() - t0     
    out["MOFA"] = evaluate(Z[:, cols] * signs, y, x_concat, Z_full=Z, compute_dci=True) + (t1,)
    return out


# ------------------- driver -------------------
def one_param_set(params, save_path=file_name):
    n_reps = N_experiments
    seeds = list(range(n_reps))
    all_results = []
    for s in seeds:
        print(f"--- repetition {s+1}/{n_reps} (seed={s}) ---")
        r = one_run(seed=s, params=params)
        all_results.append(r)        

        # aggregate
        methods = list(all_results[0].keys())
        agg = {}
        for m in methods:
            arr = np.empty(n_reps, dtype=object)
            for i, r in enumerate(all_results):
                arr[i] = r[m]
            agg[m] = arr
        param_ind = params['param_ind']
        if artificial:
            Sigma_Y = params['Sigma_Y']
            beta_type = params['beta_type']
            save_path_ = os.path.join(save_path, Sigma_Y+"_"+beta_type+"_"+scenario+'_'+str(param_ind)+"_mofa.npz")
            np.savez(save_path_, **{m: agg[m] for m in methods})
        if real:
            X_name = params['X_name']
            Y_name = params['Y_name']
            K = params['K']
            save_path_ = os.path.join(save_path, X_name+"_"+Y_name+'_'+str(K)+"_"+str(param_ind)+"_mofa.npz")
            np.savez(save_path_, **{m: agg[m] for m in methods})
    print('saved at: '+save_path)
    return agg

if __name__ == '__main__':
    # one_param_set(param_list_all[0])
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        executor.map(one_param_set, param_list_all)