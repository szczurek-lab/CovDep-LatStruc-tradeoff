"""
Run SOFA (Capraz et al. 2024) on the same simulation as `simulation.py`,
sweeping the SOFA `scaling_factor` hyperparameter on the guiding variables.

The scaling_factor (set per guiding variable via
    sofa.tl.get_ad(df, llh, scaling_factor=...))
is SOFA's analogue of our lambda: large values pull the supervised factors
hard toward Y (alignment up, variance explained down); small values let
them drift toward unsupervised behaviour. Sweeping it produces a SOFA
trade-off curve directly comparable to our lambda path.

Requirements (install separately, in a Python 3.10 env):
    pip install biosofa torch pyro-ppl muon anndata

Usage:
    1. Run `simulation.py` first (produces sim_results.npz, two plots).
    2. Run this script. It will:
         - re-generate the same data (same seeds),
         - fit SOFA once per scaling_factor in SCALING_FACTORS,
         - fit one unsupervised SOFA (no Y) baseline,
         - compute (corr, frob, var_exp) for each,
         - save sofa_results.npz,
         - produce two combined plots overlaying SOFA on the prior results.

Tip: with 5 scaling factors + 1 unsupervised fit, SOFA training time per
seed is ~6x the single-fit version. Reduce n_steps or trim SCALING_FACTORS
to iterate faster.
"""
import os
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["OPENBLAS_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["BLIS_NUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"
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
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.preprocessing import scale
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")


# i0 = int(sys.argv[1])


# --- import SOFA + heavy deps ---
import pandas as pd
from muon import MuData

# imports
from simulation_utils import *
from data_generation import *

# sofa params
SCALING_FACTORS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.1)
lr = 0.01
    
# params

artificial = False
real = True

file_name = 'output'
os.makedirs(file_name, exist_ok=True)


if artificial:
    llh_list = ['gaussian','gaussian','gaussian','gaussian','gaussian']
    N_experiments = 20
    max_workers = 1

    n_steps = 2000
    scenario = sys.argv[1]#'vary_beta'
    Sigma_Y = sys.argv[2]#strong_same
    beta_type = sys.argv[3]#H
    i0 = int(sys.argv[4])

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
    llh_list = ['bernoulli', 'bernoulli', 'bernoulli', 'bernoulli']
    N_experiments = 1
    max_workers = 1
    n_steps = 5000
    X_name = sys.argv[1]
    Y_name = sys.argv[2]
    nfolds = 5
    K = int(sys.argv[3])
    i0 = int(sys.argv[4])

    param_list_all = []
    for i in range(nfolds):
        param_list_all_tmp = {
            'param_ind': i,
            'X_name': X_name,
            'Y_name': Y_name,
            'K': K
        }
        param_list_all.append(param_list_all_tmp)

# ------------------- SOFA helpers -------------------

def _to_ad(arr, llh="gaussian", scaling_factor=None, prefix="f"):
    """Wrap a 2D numpy array as an AnnData via sofa.tl.get_ad."""
    if llh == "gaussian":
        df = pd.DataFrame(arr, columns=[f"{prefix}{i}" for i in range(arr.shape[1])])
    if llh == "bernoulli":
        df = pd.DataFrame(arr.astype(int), columns=[f"{prefix}{i}" for i in range(arr.shape[1])])
    if scaling_factor is not None:
        return sofa.tl.get_ad(df, llh=llh, scaling_factor=scaling_factor)
    return sofa.tl.get_ad(df, llh=llh)


def fit_sofa_supervised(X_views, Y, K, seed, n_steps=1500, lr=0.01,
                        scaling_factor=0.1, verbose=False):
    """
    Fit SOFA with all P columns of Y as guiding variables.
    Returns Z (N x K), with first P factors guided one-to-one with Y columns.
    """
    P = Y.shape[1]
    Xmdata = MuData({f"M{m}": _to_ad(X_views[m], llh="gaussian",
                                     prefix=f"v{m}_")
                     for m in range(len(X_views))})
    Ymdata = MuData({f"y{p}": _to_ad(Y[:, p:p + 1], llh=llh_list[p],
                                     scaling_factor=scaling_factor,
                                     prefix=f"y{p}_")
                     for p in range(P)})
    design = np.zeros((P, K))
    for p in range(P):
        design[p, p] = 1.0
    design = torch.tensor(design)

    model = sofa.SOFA(Xmdata=Xmdata, num_factors=K, Ymdata=Ymdata,
                      design=design, device="cpu", seed=seed,
                      verbose=verbose)
    model.fit(n_steps=n_steps, lr=lr)
    Z = np.asarray(model.Z)
    return Z

def fit_sofa_supervised_default(X_views, Y, K, seed, n_steps=1500, lr=0.01,
                                verbose=False):
    """
    Fit SOFA with all P columns of Y as guiding variables.
    Returns Z (N x K), with first P factors guided one-to-one with Y columns.
    """
    P = Y.shape[1]
    Xmdata = MuData({f"M{m}": _to_ad(X_views[m], llh="gaussian",
                                     prefix=f"v{m}_")
                     for m in range(len(X_views))})
    Ymdata = MuData({f"y{p}": _to_ad(Y[:, p:p + 1], llh=llh_list[p],
                                     prefix=f"y{p}_")
                     for p in range(P)})
    design = np.zeros((P, K))
    for p in range(P):
        design[p, p] = 1.0
    design = torch.tensor(design)

    model = sofa.SOFA(Xmdata=Xmdata, num_factors=K, Ymdata=Ymdata,
                      design=design, device="cpu", seed=seed,
                      verbose=verbose)
    model.fit(n_steps=n_steps, lr=lr)
    Z = np.asarray(model.Z)
    return Z


def fit_sofa_unsupervised(X_views, K, seed, n_steps=1500, lr=0.01,
                          verbose=False):
    """Fit SOFA with no guiding variables."""
    Xmdata = MuData({f"M{m}": _to_ad(X_views[m], llh="gaussian",
                                     prefix=f"v{m}_")
                     for m in range(len(X_views))})
    model = sofa.SOFA(Xmdata=Xmdata, num_factors=K, Ymdata=None,
                      design=None, device="cpu", seed=seed,
                      verbose=verbose)
    model.fit(n_steps=n_steps, lr=lr)
    return np.asarray(model.Z)


# ------------------- single run -------------------

def one_run(seed, params, scaling_factors):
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
        X = np.load("input/"+X_name+".npz", allow_pickle=True)['X'].item()
        Y = np.load("input/"+Y_name+".npz", allow_pickle=True)['X']
        # with open("input/"+X_name+'.dill', "rb") as f:
        #     X = dill.load(f)
        # with open("input/"+Y_name+'.dill', "rb") as f:
        #     Y = dill.load(f)
        P = Y.shape[1]
        X_cv, Y_cv = cross_val_dataset(X, Y, fold, scale_y=False)

        data = X_cv
        y = Y_cv
        x = [X_cv['M'+str(i)] for i in range(len(X_cv))]
        x_concat = np.hstack(x)

    out = {}

    # supervised SOFA at multiple scaling_factor values
    for sf in scaling_factors:
        t0 = time.perf_counter()
        Z_sup = fit_sofa_supervised(x, y, K=K, seed=seed,
                                    n_steps=n_steps, lr=lr,
                                    scaling_factor=float(sf))
        t1 = time.perf_counter() - t0  
        out[f"SOFA_sf{sf}"] = evaluate(Z_sup[:, :P], y, x_concat, Z_sup, compute_dci=True) + (t1,)

    t0 = time.perf_counter()
    Z_sup = fit_sofa_supervised_default(x, y, K=K, seed=seed,
                                        n_steps=n_steps, lr=lr)
    t1 = time.perf_counter() - t0  
    out[f"SOFA_Y"] = evaluate(Z_sup[:, :P], y, x_concat, Z_sup, compute_dci=True) + (t1,)

    # unsupervised SOFA + Hungarian
    # t0 = time.perf_counter()
    # Z_uns = fit_sofa_unsupervised(x, K=K, seed=seed,
    #                               n_steps=n_steps, lr=lr)
    # cols, signs = hungarian_match(Z_uns, y)
    # t1 = time.perf_counter() - t0  
    # out["SOFA_noY"] = evaluate(Z_uns[:, cols] * signs, y, x_concat, Z_uns, compute_dci=True) + (t1,)

    return out


# ------------------- driver -------------------
def one_param_set(params, save_path=file_name):
    n_reps = N_experiments
    seeds = list(range(n_reps))
    all_results = []
    for s in seeds:
        print(f"--- repetition {s+1}/{n_reps} (seed={s}) ---")
        r = one_run(seed=s, params=params, scaling_factors=SCALING_FACTORS)
        all_results.append(r)
        # for k, v in r.items():
        #     print(f"  {k:18s}  corr={v[0]:.3f}  frob={v[1]:.3f}")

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
            save_path_ = os.path.join(save_path, Sigma_Y+"_"+beta_type+"_"+scenario+'_'+str(param_ind)+"_sofa.npz")
            np.savez(save_path_, **{m: agg[m] for m in methods})
        if real:
            X_name = params['X_name']
            Y_name = params['Y_name']
            K = params['K']
            save_path_ = os.path.join(save_path, X_name+"_"+Y_name+'_'+str(K)+"_"+str(param_ind)+"_sofa.npz")
            np.savez(save_path_, **{m: agg[m] for m in methods})
    print('saved at: '+save_path)
    return agg

if __name__ == '__main__':
    # with ProcessPoolExecutor(max_workers=max_workers) as executor:
    #     executor.map(one_param_set, param_list_all)
    # for i in range(5):
    print(i0)
    one_param_set(param_list_all[i0])
