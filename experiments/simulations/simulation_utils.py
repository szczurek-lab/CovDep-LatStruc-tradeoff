
from scipy.optimize import linear_sum_assignment
from skmultilearn.model_selection import IterativeStratification
import numpy as np
from sklearn.preprocessing import scale
import scipy.linalg
from dci import disentanglement_metrics

def evaluate(Z_inf, Y, X=None, Z_full=None, compute_dci=False, dci_alpha=0.01):
    """
    Z_inf: N x P, already matched to Y columnwise.
    Returns (avg |corr(z_p, y_p)|, ||corr(Z_inf) - I||_F, 
             avg variance explained per factor, variance explained,
             {corr, var expl per factor}).
    """
    P = Y.shape[1]
    N = Z_inf.shape[0]
    # diagonal correlations
    Zs = (Z_inf - Z_inf.mean(0)) / (Z_inf.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    diag_corr = np.mean(Zs * Ys, axis=0)
    corr_all = np.abs(diag_corr)
    avg_corr = float(np.mean(corr_all))
    # corr matrix of Z_inf
    Cz = np.corrcoef(Z_inf, rowvar=False)
    frob = float(np.linalg.norm(Cz - np.eye(P), ord='fro'))
    if X is None:
        var_exp = float('nan')
        var_exp_all = float('nan')
        var_exp_joint = float('nan')
    else:
        var_exp_all = var_exp_per_factor(Z_inf, X)
        var_exp = float(np.mean(var_exp_all))
        var_exp_joint = var_exp_full(Z_inf, X)
    corr_var_exp_per_factor = {
        'corr': corr_all,
        'var_exp': var_exp_all
    }

    if compute_dci:
        try:
            dci_dict = disentanglement_metrics(Z_inf, Y, alpha=dci_alpha)
        except Exception as e:
            print(f"  DCI failed: {e}")
            dci_dict = None
    else:
        dci_dict = None
    
    return avg_corr, frob, var_exp, var_exp_joint, corr_var_exp_per_factor, dci_dict

def evaluate_oracle(T, Sigma_Z, Sigma_ZY):
    """
    Closed-form (corr, frob) for the trade-off, given:
        T         : P x P rotation,
        Sigma_Z   : P x P latent covariance (population),
        Sigma_ZY  : P x P cross-covariance with Y (population).
 
    Returns (avg |corr(z_tilde_p, y_p)|, ||corr(Z_tilde) - I||_F)
    computed analytically from
        cov(T z) = T Sigma_Z T^T,
        cov(T z, Y) = T Sigma_ZY.
 
    Assumes Y has unit marginal variance (the simulation enforces this).
    """
    P = Sigma_Z.shape[0]
    cov_Ztilde   = T @ Sigma_Z  @ T.T               # P x P
    cov_Ztilde_Y = T @ Sigma_ZY                     # P x P
    d = np.sqrt(np.clip(np.diag(cov_Ztilde), 1e-12, None))
    # correlation matrix of T z
    corr_Z = cov_Ztilde / np.outer(d, d)
    frob = float(np.linalg.norm(corr_Z - np.eye(P), ord='fro'))
    # diag correlations with Y (Y has unit variance by assumption)
    diag_corr = np.diag(cov_Ztilde_Y) / d
    avg_corr = float(np.mean(np.abs(diag_corr)))
    return avg_corr, frob
 

def hungarian_match(Z, Y):
    """
    Match P columns of Y to P columns of Z (P <= K) via Hungarian on |corr|.
    Returns indices `cols` and signs `signs` such that
    Z_matched = Z[:, cols] * signs has Z_matched[:, p] paired with Y[:, p].
    """
    P = Y.shape[1]
    K = Z.shape[1]
    # corr matrix K x P
    Zc = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    Yc = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    C = (Zc.T @ Yc) / Z.shape[0]              # K x P
    # maximize sum of |corr| -> minimize negative
    row_ind, col_ind = linear_sum_assignment(-np.abs(C))
    # we want, for each p in 0..P-1, the row (factor in Z) it got matched to.
    # linear_sum_assignment returns (row_ind, col_ind) with len = min(K, P) = P
    # We need a mapping p -> factor-index
    cols = np.empty(P, dtype=int)
    for r, c in zip(row_ind, col_ind):
        cols[c] = r
    signs = np.sign(C[cols, np.arange(P)])
    signs[signs == 0] = 1.0
    return cols, signs

def var_exp_per_factor(Z_inf, X):
    """
    Single-factor variance explained, using OLS loadings.
 
    For each informed factor z_p, fit w_p (D-dim) by OLS:
        w_p[d] = (sum_n z_p[n] x[n, d]) / (sum_n z_p[n]^2)
    and report
        var_exp_p = 1 - ||X - z_p w_p^T||_F^2 / ||X||_F^2.
 
    Uses OLS rather than the model's fitted W so the metric is comparable
    across PCA / sklearn FA / our method / regression (none of which share
    a loading scale).
    """
    N, P = Z_inf.shape
    total_ssq = float(np.sum(X ** 2)) + 1e-12
    var_exps = np.zeros(P)
    for p in range(P):
        z = Z_inf[:, p]
        z2 = float(np.sum(z ** 2))
        if z2 < 1e-12:
            var_exps[p] = 0.0
            continue
        w = (z @ X) / z2                                     # D
        resid = X - np.outer(z, w)
        var_exps[p] = 1.0 - float(np.sum(resid ** 2)) / total_ssq
    return var_exps


def var_exp_full(Z_inf, X):
    """
    Joint (full-model) variance explained by the informed block.
 
    Fit ALL P informed factors simultaneously by multivariate OLS:
        W = argmin_W ||X - Z_inf W||_F^2,   W in R^{P x D}
    (with an intercept, since X may not be perfectly centered), then
        var_exp = 1 - ||X - Z_inf W||_F^2 / ||X - X_bar||_F^2.
 
    Unlike the per-factor metric, shared variance among correlated factors
    is counted once, so this is the honest "how much of X does the informed
    block explain together" number. This is the MOFA-style definition.
    """
    N, P = Z_inf.shape
    Xc = X - X.mean(0)                                     # center the target
    # design with intercept column
    Zd = np.hstack([Z_inf, np.ones((N, 1))])              # N x (P+1)
    # multivariate least squares  Zd @ B ~= Xc
    B, *_ = np.linalg.lstsq(Zd, Xc, rcond=None)           # (P+1) x D
    resid = Xc - Zd @ B
    total = float(np.sum(Xc ** 2)) + 1e-12
    return 1.0 - float(np.sum(resid ** 2)) / total

def per_factor_corr_with_Y(Z_full, Y):
    """Max |corr(z_k, y_p)| over p, for each k. Returns length-K vector."""
    K = Z_full.shape[1]
    Zs = (Z_full - Z_full.mean(0)) / (Z_full.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    N = Z_full.shape[0]
    C = (Zs.T @ Ys) / N
    return np.max(np.abs(C), axis=1).astype(float)

def compute_inference_diagnostics(true_betas, inferred_betas,
                                  z_true_inf, z_inf_estimated, y):
    """
    Diagnostics for how well our FA inference recovered the generative
    parameters of the simulation. Only meaningful when running on synthetic
    data where z_true and the true betas are known.
 
    Inputs
    ------
    true_betas       : length-P vector of true beta_p
    inferred_betas   : length-P vector of beta_p estimated by the model
    z_true_inf       : N x P matrix of true informed latents
    z_inf_estimated  : N x P matrix of estimated informed latents
    y                : N x P matrix of covariates (for context only)
 
    Returns a dict with:
        true_betas        : ndarray(P,)
        estimated_betas   : ndarray(P,)
        mse_beta_per      : ndarray(P,)  (beta_p_hat - beta_p)^2
        mse_beta_mean     : float        mean over p
        cosine_sim_per    : ndarray(P,)  |<z_p_hat, z_p_true>| / (||..||*||..||)
        cosine_sim_mean   : float        mean over p
    """
    true_betas = np.asarray(true_betas, dtype=float)
    inferred_betas = np.asarray(inferred_betas, dtype=float)
    P = true_betas.shape[0]
 
    mse_beta_per = (inferred_betas - true_betas) ** 2
    mse_beta_mean = float(np.mean(mse_beta_per))
 
    cosine_sim_per = np.zeros(P)
    for p in range(P):
        a = z_inf_estimated[:, p]
        b = z_true_inf[:, p]
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        # absolute value: latent sign is unidentifiable in the model
        cosine_sim_per[p] = abs(float(a @ b) / denom)
    cosine_sim_mean = float(np.mean(cosine_sim_per))
 
    return {
        'true_betas':       true_betas,
        'estimated_betas':  inferred_betas,
        'mse_beta_per':     mse_beta_per,
        'mse_beta_mean':    mse_beta_mean,
        'cosine_sim_per':   cosine_sim_per,
        'cosine_sim_mean':  cosine_sim_mean,
    }

def cross_val_dataset(X_views, y, i, scale_y=True):
    np.random.seed(i)
    cv = IterativeStratification(n_splits=5, order=1)

    X = np.hstack([X_views['M'+str(i0)] for i0 in range(len(X_views))])

    train_idx = list(cv.split(X, y))[i][0]

    
    if scale_y: 
        y_cv = scale(y[train_idx,:])
    else: 
        y_cv = y[train_idx,:]

    X_cv = {
        'M'+str(i0): scale(X_views['M'+str(i0)][train_idx,:]) for i0 in range(len(X_views))
    }

    # y_cv = y_cv + np.abs(np.min(y_cv, axis=0))



    # y_cv = y[train_idx,:]

    # X_cv = {
    #     'M'+str(i): X_views['M'+str(i)][train_idx,:] for i in range(len(X_views))
    # }

    return X_cv, y_cv


def predict_holdout_linear(W, Z_train, X_test, mu_X_train):
    """
    Point-estimate prediction for linear factor models:
        Z_test ~ (X_test - mu) W^+
        X_pred ~ Z_test @ W^T
    where W^+ is the Moore-Penrose pseudoinverse.
 
    W           : D x K loadings learned on training data.
    Z_train     : N_tr x K (used here only to align scales -- pass None to skip).
    X_test      : N_te x D, held-out features.
    mu_X_train  : D, training mean of X (subtract before projecting).
 
    Returns Z_test_pred (N_te x K) and X_test_pred (N_te x D).
    """
    Xc = X_test - mu_X_train[None, :]
    W = np.asarray(W, dtype=float)
    W_pinv = np.linalg.pinv(W)                       # K x D
    Z_test = Xc @ W_pinv.T                            # N_te x K
    X_pred = Z_test @ W.T                             # N_te x D
    return Z_test, X_pred
 
 
def holdout_metrics(W, X_train, X_test, Y_test=None):
    """
    Compute holdout metrics for a linear factor model fitted to X_train.
 
    Workflow:
      1. project: Z_test = (X_test - mu) W^+
      2. reconstruct: X_pred = Z_test W^T
      3. measure: r2_X = 1 - ||X_test - X_pred||^2 / ||X_test - mu||^2
                  r2_Y = (if Y_test provided) joint R^2 of regressing Y_test on Z_test
 
    Returns dict {'r2_X', 'mse_X', 'r2_Y' (or NaN)}.
    """
    mu = X_train.mean(0)
    Z_test, X_pred = predict_holdout_linear(W, None, X_test, mu)
    Xc = X_test - mu
    ss_tot = float(np.sum(Xc ** 2)) + 1e-12
    ss_res = float(np.sum((Xc - X_pred + (mu - mu)) ** 2))    # X_pred is in centered coords
    # X_pred is reconstruction of (X_test - mu), so residual is X_test - mu - X_pred:
    resid = Xc - X_pred
    ss_res = float(np.sum(resid ** 2))
    r2_X = 1.0 - ss_res / ss_tot
    mse_X = ss_res / Xc.size
 
    if Y_test is None:
        r2_Y = float('nan')
    else:
        # regress Y_test on Z_test
        Yc = Y_test - Y_test.mean(0)
        N_te = Z_test.shape[0]
        Zd = np.hstack([Z_test, np.ones((N_te, 1))])
        B, *_ = np.linalg.lstsq(Zd, Yc, rcond=None)
        Y_pred = Zd @ B
        ss_y_tot = float(np.sum(Yc ** 2)) + 1e-12
        ss_y_res = float(np.sum((Yc - Y_pred) ** 2))
        r2_Y = 1.0 - ss_y_res / ss_y_tot
 
    return {'r2_X': float(r2_X), 'mse_X': float(mse_X), 'r2_Y': float(r2_Y)}