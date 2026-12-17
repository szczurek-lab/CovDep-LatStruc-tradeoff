"""
Simulation: decorrelation-vs-alignment trade-off plot.

x-axis: averaged absolute correlation across paired (z_p, y_p), p=1..P
y-axis: ||corr(Z_informed) - I_P||_F  (i.e., how far the informed-factor
        correlation matrix is from identity)

Methods:
  - ours (no fine-tune)           [supervised]
  - ours lambda in {0, .25, .5, .75, 1} via closed-form T_lambda  [supervised]
  - ours without Y                                                [unsupervised]
  - PCA                                                           [unsupervised]
  - sklearn FactorAnalysis                                        [unsupervised]
  - regression: Z_informed := Y (Y as fixed factors, extra K-P from residual PCA) [supervised]

For unsupervised methods we use Hungarian matching on |corr(Z, Y)| to pick
which P latent factors correspond to which covariate (and align signs).

Repeated N_experiments times.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import dill
import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import scale
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import warnings
warnings.filterwarnings("ignore")

# imports
from simulation_utils import *
from data_generation import *

# methods:
from iFA import FAModel
from sklearn.decomposition import PCA, FactorAnalysis

# params
max_workers = 5
artificial = True
real = False

file_name = 'output'
os.makedirs(file_name, exist_ok=True)

if artificial:
    lam_seq =  [0.0, 0.25, 0.5, 0.75, 1.0]
    N_experiments = 20
    # our params
    max_iter = 2000
    max_iter_pretrain = 250
    elbo_tres = 5*1e-7

    # scenario = 'vary_beta'
    # Sigma_Y = 'strong_same'
    # beta_type = 'H'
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
    lam_seq =  [0.0, 0.25, 0.5, 0.75, 0.9]
    N_experiments = 1
    # our params
    max_iter = 5000
    max_iter_pretrain = 1000
    elbo_tres = 5*1e-7

    X_name = sys.argv[1]
    Y_name = sys.argv[2]
    nfolds = 5
    K = int(sys.argv[3])
    param_list_all = []
    for i in range(nfolds):
        param_list_all_tmp = {
            'param_ind': i,
            'X_name': X_name,
            'Y_name': Y_name,
            'K': K
        }
        param_list_all.append(param_list_all_tmp)


# ------------------------- T_lambda closed forms -------------------------
 
def compute_T_lambda_from_cov(Sigma_Z, Sigma_ZY, lam):
    """
    Closed-form transformation T_lambda, given P x P covariances directly.
    Useful when you already have population (or oracle) covariances and
    don't want to recompute them from samples.
 
    lam = 0: T_0^* (whitening + Procrustes alignment).
    lam = 1: T_1^* (rows aligned with covariate-cross-cov).
    Intermediate: interpolation.
    """
    P = Sigma_Z.shape[0]
    Sigma_Z_inv_half = np.real(scipy.linalg.fractional_matrix_power(Sigma_Z, -0.5))
    M = Sigma_Z_inv_half @ Sigma_ZY
    U, _, Vt = np.linalg.svd(M)
    Q = U @ Vt
    T0 = Q @ Sigma_Z_inv_half
 
    if lam <= 1e-9:
        return T0
 
    Sigma_tZY = T0 @ Sigma_ZY
    T_lam = np.zeros((P, P))
    eye = np.eye(P)
    for p in range(P):
        a_p = Sigma_tZY[:, p]
        e_p = eye[:, p]
        v = lam * a_p + (1 - lam) * e_p
        nrm = np.linalg.norm(v)
        T_lam[p, :] = v / (nrm + 1e-12)
    return T_lam @ T0
 
 
def compute_T_lambda(Z_inf, Y, lam):
    """
    T_lambda based on SAMPLE covariances of (Z_inf, Y).
 
    Returns T (P x P) such that Z_new = Z_inf @ T.T is the transformed
    representation.
 
    lam = 0: T_0^* (whitening + Procrustes alignment) — decorrelates.
    lam = 1: T_1^* (max dependence) — rows are scaled covariate-cross-cov vectors.
    Intermediate: interpolation T_lambda.
    """
    # standardize so the unit-variance assumption holds on the inputs,
    # matching the model's framing
    Z_c = (Z_inf - Z_inf.mean(0)) / (Z_inf.std(0) + 1e-12)
    Y_c = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    N = Z_inf.shape[0]
    Sigma_Z = (Z_c.T @ Z_c) / (N - 1)
    Sigma_ZY = (Z_c.T @ Y_c) / (N - 1)
    return compute_T_lambda_from_cov(Sigma_Z, Sigma_ZY, lam)
 
 
def compute_T_lambda_population(betas, sigma_y, lam):
    """
    T_lambda using the TRUE (population) covariances implied by the model.
 
    Under our generative process:
        Z_p | Y_p ~ N(beta_p * Y_p + b0_p,  1 - beta_p^2)     (informed factors)
        var(Y_p) = 1
    so the population covariances are
        Sigma_Y      = sigma_y                          (given)
        Sigma_Z      = D_beta @ Sigma_Y @ D_beta + D_{1-beta^2}
        Sigma_ZY     = D_beta @ Sigma_Y
    where D_beta = diag(betas).
    """
    betas = np.asarray(betas, dtype=float)
    Db = np.diag(betas)
    Sigma_Z  = Db @ sigma_y @ Db + np.diag(1.0 - betas ** 2)
    Sigma_ZY = Db @ sigma_y
    return compute_T_lambda_from_cov(Sigma_Z, Sigma_ZY, lam)
 

# -------------- other methods helpers -------------------------
 
def regression_rotation(Z_full, Y):
    """ 
    For each covariate y_i (i = 0..P-1) regress it on the full K-dim Z, take
    the regression coefficient vector, normalize it to unit length, and use
    it as the i-th row of a K x K matrix R. The remaining K-P rows are
    QR-completed to span the orthogonal complement of the first P rows'
    span. Returns Z_rot = Z_full @ R.T (i.e., R @ z_n for each n).
 
    Caveat: the first P rows are NOT orthogonalised among themselves, so R
    is not in general an orthogonal matrix. This matches build_model.py.
    """
    from sklearn.linear_model import LinearRegression
    N, K = Z_full.shape
    P = Y.shape[1]
    R = np.zeros((K, K))
    for i in range(P):
        mask = ~np.isnan(Y[:, i])
        reg = LinearRegression(fit_intercept=False)
        reg.fit(X=Z_full[mask, :], y=Y[mask, i])
        coef = reg.coef_
        R[i, :] = coef / (np.linalg.norm(coef) + 1e-12)
    # complete the basis: QR on the transpose of the first P rows
    Q, _ = np.linalg.qr(R[:P, :].T, mode='complete')   # K x K
    R[P:, :] = Q[:, P:].T
    return Z_full @ R.T
 
 
def kabsch_rotation(Z_full, Y):
    """
    Builds a K x K target matrix whose first P columns are corr(Z, Y) and
    whose remaining columns are zero, then solves the orthogonal Procrustes
    problem to obtain R = V U^T (with H = U S V^T). Returns Z_full @ R.T.
    """
    N, K = Z_full.shape
    P = Y.shape[1]
    # Pearson corr K x P (NaN-safe column-by-column)
    corr = np.zeros((K, P))
    Zc = (Z_full - np.nanmean(Z_full, axis=0)) / (np.nanstd(Z_full, axis=0) + 1e-12)
    Yc = (Y - np.nanmean(Y, axis=0)) / (np.nanstd(Y, axis=0) + 1e-12)
    for i in range(K):
        for j in range(P):
            mask = ~np.isnan(Yc[:, j]) & ~np.isnan(Zc[:, i])
            if mask.sum() < 2:
                corr[i, j] = 0.0
            else:
                corr[i, j] = float(np.corrcoef(Zc[mask, i], Yc[mask, j])[0, 1])
    H = np.zeros((K, K))
    H[:, :P] = corr
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    return Z_full @ R.T

def regression_baseline(X_concat, Y, K):
    """
    Use Y as the first P factors (fixed), regress X on Y, then PCA the residual
    for additional K-P factors. Returns Z (N x K) with first P = Y.
    """
    N, _ = X_concat.shape
    P = Y.shape[1]
    # least squares: W_y minimizes ||X - Y W_y||^2 -> W_y = (Y'Y)^-1 Y'X
    W_y, *_ = np.linalg.lstsq(Y, X_concat, rcond=None)
    R = X_concat - Y @ W_y
    extra = PCA(n_components=K - P).fit_transform(R)
    return np.hstack([Y, extra])

def spca_bair(X_concat, Y, K, threshold_q=0.5):
    """
    Bair et al. (2006) Supervised PCA.
 
    Score each feature by max |corr(x_d, y_p)| over p; keep features with
    score above the threshold_q-quantile, then PCA on the kept block.
    threshold_q=0.5 keeps the top 50% of features.
 
    Returns Z (N x K). Implementation follows the original paper:
    feature screening + PCA, no further constraints.
    """
    N, D = X_concat.shape
    P = Y.shape[1]
    Xs = (X_concat - X_concat.mean(0)) / (X_concat.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    # |corr| feature-by-covariate
    corr = (Xs.T @ Ys) / N                                # D x P
    score = np.max(np.abs(corr), axis=1)                  # D
    thr = np.quantile(score, threshold_q)
    mask = score >= thr
    if mask.sum() < K:
        mask = np.argsort(-score)[:max(K, int(0.1 * D))]
        mask_bool = np.zeros(D, dtype=bool)
        mask_bool[mask] = True
        mask = mask_bool
    return PCA(n_components=K).fit_transform(X_concat[:, mask])
 
 
def spca_barshan(X_concat, Y, K, gamma_y=None):
    """
    Barshan et al. (2011) Supervised PCA via HSIC.
 
    Maximizes HSIC(U^T X, Y) over orthogonal U. The closed form is the top-K
    eigenvectors of the matrix
            Q = X^T H L H X
    where L is the kernel matrix on Y and H = I - 1/n 11^T is centering.
    For continuous Y we use a Gaussian (RBF) kernel on Y with bandwidth
    gamma_y (default: median heuristic).
 
    Returns Z = X @ U (N x K).
    """
    N, D = X_concat.shape
    Xc = X_concat - X_concat.mean(0)
    # RBF kernel on Y
    from scipy.spatial.distance import cdist
    sq = cdist(Y, Y, 'sqeuclidean')
    if gamma_y is None:
        med = np.median(sq[sq > 0]) if np.any(sq > 0) else 1.0
        gamma_y = 1.0 / (2.0 * med + 1e-12)
    L = np.exp(-gamma_y * sq)
    H = np.eye(N) - np.ones((N, N)) / N
    HLH = H @ L @ H
    Q = Xc.T @ HLH @ Xc                                   # D x D
    # symmetrize for numerical safety
    Q = 0.5 * (Q + Q.T)
    # top-K eigenvectors
    eigvals, eigvecs = np.linalg.eigh(Q)
    idx = np.argsort(-eigvals)[:K]
    U = eigvecs[:, idx]                                   # D x K
    return Xc @ U

# def fit_cspca(X, Y, K, gamma=0.5):
#     """
#     Fit CSPCA. Returns Z (N x K) and W (D x K) loadings.
#     https://github.com/theopapazoglou/CSPCA/blob/main/Covariance%20Supervised%20Principal%20Components%20Analysis%20(CSPCA)).txt
#     """

#     XtX = Xs.T @ Xs
#     XtY = Xs.T @ Ys
#     XtYYtX = XtY @ XtY.T
#     n_x = float(np.linalg.norm(XtX, 'fro')) + 1e-12
#     n_xy = float(np.linalg.norm(XtYYtX, 'fro')) + 1e-12
#     M = gamma * XtX / n_x + (1 - gamma) * XtYYtX / n_xy
#     # top-K eigenvectors (largest eigenvalues)
#     vals, vecs = eigh(M)
#     idx = np.argsort(vals)[::-1][:K]
#     W = vecs[:, idx]                                  # D x K
#     Z = Xs @ W                                        # N x K
#     return Z, W
 
def fit_pls(X_concat, Y, K, P):
    """
    PLSRegression with K components. Y has P targets; we keep all K scores
    (PLS components are mutually orthogonal). We use the first P scores as
    the "informed" factors (most aligned with Y by construction).
    """
    from sklearn.cross_decomposition import PLSRegression
    # PLS: n_components <= min(N, D, P+K)
    # For comparability, give it K components total
    n_comp = min(K, X_concat.shape[1])
    pls = PLSRegression(n_components=n_comp, scale=False)
    pls.fit(X_concat, Y)
    Z = pls.transform(X_concat)                            # N x n_comp
    # if n_comp < K (shouldn't happen for our sizes), pad with zeros
    if Z.shape[1] < K:
        Z = np.hstack([Z, np.zeros((Z.shape[0], K - Z.shape[1]))])
    return Z

# ------------------------- single run -------------------------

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
        # X = np.load("input2/"+X_name+".npz", allow_pickle=True)['X'].item()
        # Y = np.load("input2/"+Y_name+".npz", allow_pickle=True)['X']
        with open("input2/"+X_name+'.dill', "rb") as f:
            X = dill.load(f)
        with open("input2/"+Y_name+'.dill', "rb") as f:
            Y = dill.load(f)
        P = Y.shape[1]
        X_cv, Y_cv = cross_val_dataset(X, Y, fold)

        data = X_cv
        y = Y_cv
        x = [X_cv['M'+str(i)] for i in range(len(X_cv))]
        x_concat = np.hstack(x)

    out = {}

    if artificial:
        # ---------- ORACLE reference (closed-form, population only) ----------
        # Given the data-generating parameters (betas, Sigma_Y), compute Sigma_Z
        # and Sigma_{ZY} analytically, then T_lambda^* from those. Evaluate the
        # trade-off metrics directly on the resulting population covariance --
        # no sampled z, no X, no var_exp. This is the unreachable theoretical
        # reference: where would the trade-off sit if the inference were perfect
        # and the data were infinite.
        betas_arr = np.asarray(betas, dtype=float)
        Db = np.diag(betas_arr)
        Sigma_Z_pop  = Db @ sigma_y @ Db + np.diag(1.0 - betas_arr ** 2)
        Sigma_ZY_pop = Db @ sigma_y
        corr_oracle, frob_oracle = evaluate_oracle(np.eye(P), Sigma_Z_pop, Sigma_ZY_pop)
        out[f'oracle_population_no_t'] = (corr_oracle, frob_oracle,
                                    float('nan'), float('nan'))
        for lam in lam_seq:
            T = compute_T_lambda_from_cov(Sigma_Z_pop, Sigma_ZY_pop, lam)
            corr_oracle, frob_oracle = evaluate_oracle(T, Sigma_Z_pop, Sigma_ZY_pop)
            # pad with NaN to keep the 4-tuple shape used elsewhere
            out[f'oracle_population_lam{lam}'] = (corr_oracle, frob_oracle, float('nan'), float('nan'))

        # ---------- ORACLE reference (population covariances) ----------
        # Use the true betas + Sigma_Y to derive T_lambda analytically, then
        # apply it to the SAMPLED z (so finite-sample variability still shows
        # up in the metrics).
        z_inf_true = z[:, :P]
        for lam in lam_seq:
            T = compute_T_lambda_population(np.asarray(betas), sigma_y, lam)
            Z_lam_true = z_inf_true @ T.T
            out[f'oracle_T_lam{lam}'] = evaluate(Z_lam_true, y, x_concat)
    
        # ---------- ORACLE reference (sample covariances on the true z) ----------
        # Skip FA entirely: build T_lambda from sample Sigma_Z, Sigma_ZY of
        # (z_true_inf, y), then apply it to the sampled z_true_inf. This is
        # the "perfect z, sample-noisy rotation" reference.
        for lam in lam_seq:
            T = compute_T_lambda(z_inf_true, y, lam)
            Z_lam_oracle = z_inf_true @ T.T
            out[f'oracle_sample_lam{lam}'] = evaluate(Z_lam_oracle, y, x_concat)

        out[f'oracle_sample_no_t'] = evaluate(z_inf_true, y, x_concat)
    

    # ---------- our method WITH Y ----------
    t0 = time.perf_counter()
    fa_y = FAModel(X=data, K=K, Y=y, seed=seed)
    fa_y.fit(max_iter=max_iter, max_iter_pretrain=max_iter_pretrain,
             elbo_tres=elbo_tres)
    Z_inf_raw = fa_y.get_latent_factors()[:, :P]    # already paired with Y
    t1 = time.perf_counter() - t0  
    if artificial:
        diag = compute_inference_diagnostics(
            true_betas=np.asarray(betas, dtype=float),
            inferred_betas=np.asarray(fa_y.node_beta.beta, dtype=float),
            z_true_inf=z[:, :P],
            z_inf_estimated=Z_inf_raw,
            y=y,
        )
        out['ours_no_t'] = evaluate(Z_inf_raw, y, x_concat, Z_full=fa_y.get_latent_factors(), compute_dci=True) + (t1,) + (diag,)
    if real:
        out['ours_no_t'] = evaluate(Z_inf_raw, y, x_concat) + (t1,)
    print(out['ours_no_t'])

    for lam in lam_seq:
        t0 = time.perf_counter()
        fa_y.fine_tune(lambda_T=lam, max_iter=max_iter, elbo_tres=elbo_tres)
        fac_tmp = fa_y.FA_transformed[lam]['model'].get_latent_factors()
        t1 = time.perf_counter() - t0  
        print('po'+str(lam))
        out[f'ours_lam{lam}'] = evaluate(fac_tmp[:,:P], y, x_concat, Z_full=fac_tmp, compute_dci=True) + (t1,)
    print('po')

    # ---------- our method WITHOUT Y ----------
    # t0 = time.perf_counter()
    # fa_n = FAModel(X=data, K=K, Y=None, seed=seed)
    # fa_n.fit(max_iter=max_iter, max_iter_pretrain=max_iter_pretrain,
    #          elbo_tres=elbo_tres)
    # Z_n = fa_n.get_latent_factors()
    # cols, signs = hungarian_match(Z_n, y)
    # t1 = time.perf_counter() - t0 
    # out['ours_noY'] = evaluate(Z_n[:, cols] * signs, y, x_concat, Z_full=Z_n, compute_dci=True) + (t1,)

    # post-hoc rotations from build_model.py applied to the unsupervised fit
    # t0 = time.perf_counter()
    # Z_kab = kabsch_rotation(Z_n, y)
    # t2 = time.perf_counter() - t0 
    # out['ours_kabsch'] = evaluate(Z_kab[:, :P], y, x_concat, Z_full=Z_kab, compute_dci=True) + (t1+t2,)
 
    # t0 = time.perf_counter()
    # Z_trans = regression_rotation(Z_n, y)
    # t2 = time.perf_counter() - t0 
    # out['ours_transformation'] = evaluate(Z_trans[:, :P], y, x_concat, Z_full=Z_trans, compute_dci=True) + (t1+t2,)

    # ---------- PCA ----------
    t0 = time.perf_counter()
    Z_pca = PCA(n_components=K, random_state=seed).fit_transform(x_concat)
    cols, signs = hungarian_match(Z_pca, y)
    t1 = time.perf_counter() - t0 
    out['PCA'] = evaluate(Z_pca[:, cols] * signs, y, x_concat, Z_full=Z_pca, compute_dci=True)

    # ---------- regression (Y as factors) ----------
    t0 = time.perf_counter()
    Z_reg = regression_baseline(x_concat, y, K)
    t1 = time.perf_counter() - t0 
    out['regression'] = evaluate(Z_reg[:, :P], y, x_concat, Z_full=Z_reg, compute_dci=True) + (t1,)

    # ---------- PLS ----------
    t0 = time.perf_counter()
    Z_pls = fit_pls(x_concat, y, K, P)
    cols, signs = hungarian_match(Z_pls, y)
    t1 = time.perf_counter() - t0 
    out['PLS'] = evaluate(Z_pls[:, cols] * signs, y, x_concat, Z_full=Z_pls, compute_dci=True) + (t1,)
 
    # ---------- Bair Supervised PCA ----------
    t0 = time.perf_counter()
    Z_spca_b = spca_bair(x_concat, y, K)
    cols, signs = hungarian_match(Z_spca_b, y)
    t1 = time.perf_counter() - t0 
    out['SPCA_Bair'] = evaluate(Z_spca_b[:, cols] * signs, y, x_concat, Z_full=Z_spca_b, compute_dci=True) + (t1,)
 
    # ---------- Barshan HSIC Supervised PCA ----------
    t0 = time.perf_counter()
    Z_spca_h = spca_barshan(x_concat, y, K)
    cols, signs = hungarian_match(Z_spca_h, y)
    t1 = time.perf_counter() - t0 
    out['SPCA_Barshan'] = evaluate(Z_spca_h[:, cols] * signs, y, x_concat, Z_full=Z_spca_h, compute_dci=True) + (t1,)

    return out

# ------------------------- driver -------------------------

def one_param_set(params, save_path=file_name):
    n_reps = N_experiments
    seeds = list(range(n_reps))
    all_results = []
    for s in seeds:
        print(f"--- repetition {s+1}/{n_reps} (seed={s}) ---")
        r = one_run(seed=s, params=params)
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
            save_path_ = os.path.join(save_path, Sigma_Y+"_"+beta_type+"_"+scenario+'_'+str(param_ind)+".npz")
            np.savez(save_path_, **{m: agg[m] for m in methods})
        if real:
            X_name = params['X_name']
            Y_name = params['Y_name']
            K = params['K']
            save_path_ = os.path.join(save_path, X_name+"_"+Y_name+'_'+str(K)+"_"+str(param_ind)+".npz")
            np.savez(save_path_, **{m: agg[m] for m in methods})
    print('saved at: '+save_path)
    return agg


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        executor.map(one_param_set, param_list_all)
