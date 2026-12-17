"""Evaluation metrics: the trade-off (dependence vs structure), variance
explained, recovery diagnostics and held-out reconstruction.

Disentanglement scores (DCI, MIG, SAP) are in `toolkit.disentanglement`.
"""
import numpy as np

from .disentanglement import disentanglement_metrics

__all__ = [
    "tradeoff_point",
    "tradeoff_point_population",
    "evaluate",
    "var_exp_per_factor",
    "var_exp_full",
    "per_factor_corr_with_Y",
    "inference_diagnostics",
    "predict_holdout_linear",
    "holdout_metrics",
]


# ----------------------------------------------------------------------------
# trade-off
# ----------------------------------------------------------------------------

def tradeoff_point(Z, Y):
    """(dependence, structure) of an N x P representation paired with Y.

    dependence = mean_p |corr(z_p, y_p)|
    structure  = ||corr(Z) - I||_F
    """
    P = Y.shape[1]
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    dependence = float(np.mean(np.abs(np.mean(Zs * Ys, axis=0))))
    structure = float(np.linalg.norm(np.corrcoef(Z, rowvar=False) - np.eye(P), ord="fro"))
    return dependence, structure


def tradeoff_point_population(T, Sigma_Z, Sigma_ZY):
    """tradeoff_point computed analytically for Z_tilde = T z.

    Uses Cov(Z_tilde) = T Sigma_Z T' and Cov(Z_tilde, Y) = T Sigma_ZY;
    assumes Y has unit variance.
    """
    P = Sigma_Z.shape[0]
    cov_Zt = T @ Sigma_Z @ T.T
    d = np.sqrt(np.clip(np.diag(cov_Zt), 1e-12, None))
    corr_Zt = cov_Zt / np.outer(d, d)
    structure = float(np.linalg.norm(corr_Zt - np.eye(P), ord="fro"))
    dependence = float(np.mean(np.abs(np.diag(T @ Sigma_ZY) / d)))
    return dependence, structure


def evaluate(Z_inf, Y, X=None, Z_full=None, compute_dci=False, dci_alpha=0.01):
    """All metrics used in the simulations.

    Z_inf  : N x P, columns already paired with Y.
    X      : N x D concatenated views, for variance explained (optional).
    Z_full : N x K, unused; kept for compatibility with the experiment scripts.

    Returns (dependence, structure, mean per-factor variance explained,
             joint variance explained, {'corr', 'var_exp'} per factor, DCI dict or None).
    """
    Zs = (Z_inf - Z_inf.mean(0)) / (Z_inf.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    corr_per_factor = np.abs(np.mean(Zs * Ys, axis=0))
    dependence, structure = tradeoff_point(Z_inf, Y)

    if X is None:
        var_exp_all = var_exp = var_exp_joint = float("nan")
    else:
        var_exp_all = var_exp_per_factor(Z_inf, X)
        var_exp = float(np.mean(var_exp_all))
        var_exp_joint = var_exp_full(Z_inf, X)

    dci_dict = None
    if compute_dci:
        try:
            dci_dict = disentanglement_metrics(Z_inf, Y, alpha=dci_alpha)
        except Exception as e:  # noqa: BLE001
            print(f"  DCI failed: {e}")

    per_factor = {"corr": corr_per_factor, "var_exp": var_exp_all}
    return dependence, structure, var_exp, var_exp_joint, per_factor, dci_dict


# ----------------------------------------------------------------------------
# variance explained
# ----------------------------------------------------------------------------

def var_exp_per_factor(Z_inf, X):
    """Variance of X explained by each factor alone, with OLS loadings.

    var_exp_p = 1 - ||X - z_p w_p'||_F^2 / ||X||_F^2, w_p = X' z_p / ||z_p||^2.
    OLS loadings make the metric comparable across methods with different
    loading scales.
    """
    N, P = Z_inf.shape
    total_ssq = float(np.sum(X ** 2)) + 1e-12
    var_exps = np.zeros(P)
    for p in range(P):
        z = Z_inf[:, p]
        z2 = float(np.sum(z ** 2))
        if z2 < 1e-12:
            continue
        w = (z @ X) / z2
        var_exps[p] = 1.0 - float(np.sum((X - np.outer(z, w)) ** 2)) / total_ssq
    return var_exps


def var_exp_full(Z_inf, X):
    """Variance of X explained jointly by all P factors (multivariate OLS with intercept)."""
    N = Z_inf.shape[0]
    Xc = X - X.mean(0)
    Zd = np.hstack([Z_inf, np.ones((N, 1))])
    B, *_ = np.linalg.lstsq(Zd, Xc, rcond=None)
    total = float(np.sum(Xc ** 2)) + 1e-12
    return 1.0 - float(np.sum((Xc - Zd @ B) ** 2)) / total


def per_factor_corr_with_Y(Z_full, Y):
    """For each of the K factors, max_p |corr(z_k, y_p)|."""
    Zs = (Z_full - Z_full.mean(0)) / (Z_full.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    C = (Zs.T @ Ys) / Z_full.shape[0]
    return np.max(np.abs(C), axis=1).astype(float)


# ----------------------------------------------------------------------------
# recovery of the generative parameters (simulations only)
# ----------------------------------------------------------------------------

def inference_diagnostics(true_betas, inferred_betas, z_true_inf, z_inf_estimated):
    """Squared error of beta and |cosine similarity| of true vs estimated informed factors."""
    true_betas = np.asarray(true_betas, dtype=float)
    inferred_betas = np.asarray(inferred_betas, dtype=float)
    P = true_betas.shape[0]

    mse_beta_per = (inferred_betas - true_betas) ** 2
    cosine_sim_per = np.zeros(P)
    for p in range(P):
        a, b = z_inf_estimated[:, p], z_true_inf[:, p]
        # absolute value: the sign of a latent is not identifiable
        cosine_sim_per[p] = abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    return {
        "true_betas": true_betas,
        "estimated_betas": inferred_betas,
        "mse_beta_per": mse_beta_per,
        "mse_beta_mean": float(np.mean(mse_beta_per)),
        "cosine_sim_per": cosine_sim_per,
        "cosine_sim_mean": float(np.mean(cosine_sim_per)),
    }


# ----------------------------------------------------------------------------
# held-out reconstruction for linear factor models
# ----------------------------------------------------------------------------

def predict_holdout_linear(W, X_test, mu_X_train):
    """Z_test = (X_test - mu) W^+',  X_pred = Z_test W'  (W is D x K)."""
    W = np.asarray(W, dtype=float)
    Z_test = (X_test - mu_X_train[None, :]) @ np.linalg.pinv(W).T
    return Z_test, Z_test @ W.T


def holdout_metrics(W, X_train, X_test, Y_test=None):
    """R^2 and MSE of reconstructing X_test, and R^2 of predicting Y_test from Z_test."""
    mu = X_train.mean(0)
    Z_test, X_pred = predict_holdout_linear(W, X_test, mu)
    Xc = X_test - mu
    ss_res = float(np.sum((Xc - X_pred) ** 2))
    r2_X = 1.0 - ss_res / (float(np.sum(Xc ** 2)) + 1e-12)
    mse_X = ss_res / Xc.size

    r2_Y = float("nan")
    if Y_test is not None:
        Yc = Y_test - Y_test.mean(0)
        Zd = np.hstack([Z_test, np.ones((Z_test.shape[0], 1))])
        B, *_ = np.linalg.lstsq(Zd, Yc, rcond=None)
        r2_Y = 1.0 - float(np.sum((Yc - Zd @ B) ** 2)) / (float(np.sum(Yc ** 2)) + 1e-12)

    return {"r2_X": float(r2_X), "mse_X": float(mse_X), "r2_Y": float(r2_Y)}
