"""
Disentanglement metrics: DCI (Eastwood & Williams, ICLR 2018) and MIG
(Chen et al., NeurIPS 2018). Both take a latent representation Z and
ground-truth factors Y and return scalars in [0, 1].

These metrics are computed on the FULL K-dimensional Z (not just the
informed block). This rewards methods that achieve concentrated,
one-to-one factor-covariate mapping over a richer factor space, and
penalizes spreading information across many uninformative dimensions.

References
----------
Eastwood, Williams (2018), "A framework for the quantitative evaluation
    of disentangled representations", ICLR.
Chen, Li, Grosse, Duvenaud (2018), "Isolating sources of disentanglement
    in variational autoencoders", NeurIPS.
"""
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import scale


# --------------------------- DCI ---------------------------

def _importance_matrix(Z, Y, alpha=0.01):
    """
    Build the K x P importance matrix R[k, p] = |Lasso coef for z_k predicting y_p|.

    Lasso is the canonical choice for DCI when factors are continuous; it
    encourages each y_p to be predicted by a sparse subset of z_k's, which
    is exactly what disentanglement measures.

    Z : (N, K)
    Y : (N, P)
    alpha : Lasso regularization (higher -> sparser).
    Returns importance matrix R (K x P) and per-factor R^2 (length P).
    """
    K = Z.shape[1]
    P = Y.shape[1]
    Zs = scale(Z)
    Ys = scale(Y)
    R = np.zeros((K, P))
    r2 = np.zeros(P)
    for p in range(P):
        mod = Lasso(alpha=alpha, max_iter=2000, tol=1e-4)
        mod.fit(Zs, Ys[:, p])
        R[:, p] = np.abs(mod.coef_)
        y_pred = mod.predict(Zs)
        ss_tot = float(np.sum((Ys[:, p] - Ys[:, p].mean()) ** 2)) + 1e-12
        ss_res = float(np.sum((Ys[:, p] - y_pred) ** 2))
        r2[p] = 1.0 - ss_res / ss_tot
    return R, r2


def _entropy(p):
    """Shannon entropy of a probability vector p (treats 0*log(0) as 0)."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def dci(Z, Y, alpha=0.01):
    """
    DCI Disentanglement, Completeness, Informativeness.

    Z : (N, K) latent representation
    Y : (N, P) ground-truth factors
    alpha : Lasso regularization for the importance matrix.

    Returns dict with keys 'D', 'C', 'I' (each in [0, 1], higher = better).

    D (Disentanglement): how concentrated each z_k's importance is on a
        single y_p. Weighted by row mass.
    C (Completeness): how concentrated each y_p is on a single z_k.
        Weighted by column mass.
    I (Informativeness): mean R^2 of the Lasso regressors predicting y_p
        from Z (one regressor per p), averaged over p.
    """
    R, r2 = _importance_matrix(Z, Y, alpha=alpha)
    K, P = R.shape

    # Disentanglement: per-row entropy
    row_sums = R.sum(axis=1, keepdims=True)
    R_row = R / np.where(row_sums > 0, row_sums, 1)
    H_max_p = np.log(P) if P > 1 else 1.0
    D_k = np.array([1.0 - _entropy(R_row[k, :]) / H_max_p for k in range(K)])
    rho = R.sum(axis=1) / (R.sum() + 1e-12)
    D = float(np.sum(rho * D_k))

    # Completeness: per-column entropy
    col_sums = R.sum(axis=0, keepdims=True)
    R_col = R / np.where(col_sums > 0, col_sums, 1)
    H_max_k = np.log(K) if K > 1 else 1.0
    C_p = np.array([1.0 - _entropy(R_col[:, p]) / H_max_k for p in range(P)])
    omega = R.sum(axis=0) / (R.sum() + 1e-12)
    C = float(np.sum(omega * C_p))

    # Informativeness: mean R^2
    I = float(np.mean(np.clip(r2, 0.0, 1.0)))

    return {'D': D, 'C': C, 'I': I}


# --------------------------- MIG ---------------------------

def _mi_matrix(Z, Y, n_neighbors=3):
    """
    Build the K x P mutual-information matrix MI[k, p] using
    sklearn's continuous-continuous estimator (Kraskov 2004).
    """
    K = Z.shape[1]
    P = Y.shape[1]
    MI = np.zeros((K, P))
    for p in range(P):
        MI[:, p] = mutual_info_regression(Z, Y[:, p], n_neighbors=n_neighbors,
                                           random_state=0)
    return MI


def _entropy_continuous(y, n_neighbors=3):
    """
    Differential entropy estimate via Kraskov: H(Y) = I(Y; Y) is not what
    we want. Use a binning-free k-NN estimator instead. Here we use the
    simple normalization H(Y) ~ 0.5 log(2 pi e sigma^2) on the
    standardized variable -- a reasonable upper bound for the MIG
    denominator, sufficient for relative comparisons.
    """
    sigma = float(np.std(y))
    if sigma < 1e-12:
        return 1e-12
    return float(0.5 * np.log(2 * np.pi * np.e * sigma ** 2))


def mig(Z, Y, n_neighbors=3):
    """
    Mutual Information Gap.

    Z : (N, K)
    Y : (N, P)
    For each y_p, find the two latent dims with highest MI(z_k; y_p).
    The gap (best - second-best), normalized by H(y_p), is MIG_p.
    Final score is the mean over p.

    Returns float in [0, 1] (higher = better disentanglement).
    """
    Zs = scale(Z)
    Ys = scale(Y)
    K, P = Zs.shape[1], Ys.shape[1]
    MI = _mi_matrix(Zs, Ys, n_neighbors=n_neighbors)
    gaps = np.zeros(P)
    for p in range(P):
        sorted_mi = np.sort(MI[:, p])[::-1]
        H_yp = _entropy_continuous(Ys[:, p])
        if H_yp < 1e-12 or K < 2:
            gaps[p] = 0.0
        else:
            gaps[p] = (sorted_mi[0] - sorted_mi[1]) / H_yp
    return float(np.clip(np.mean(gaps), 0.0, 1.0))


def sap(Z, Y):
    """
    SAP Score (Kumar et al. 2018, ICLR): for each y_p, fit a univariate
    regression z_k -> y_p for every k, compute R^2, and take the gap
    between the best and second-best.

    Returns mean over p in [0, 1].
    """
    Z = np.asarray(Z, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    K, P = Z.shape[1], Y.shape[1]
    S = np.zeros((K, P))
    for k in range(K):
        for p in range(P):
            x = Z[:, k:k+1]
            y = Y[:, p]
            mod = LinearRegression().fit(x, y)
            y_hat = mod.predict(x)
            ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
            ss_res = float(np.sum((y - y_hat) ** 2))
            S[k, p] = max(0.0, 1.0 - ss_res / ss_tot)
    gaps = np.zeros(P)
    for p in range(P):
        sorted_r2 = np.sort(S[:, p])[::-1]
        gaps[p] = sorted_r2[0] - sorted_r2[1] if K >= 2 else sorted_r2[0]
    return float(np.clip(np.mean(gaps), 0.0, 1.0))

def nsap(Z, Y):
    """
    SAP Score (Kumar et al. 2018, ICLR): for each y_p, fit a univariate
    regression z_k -> y_p for every k, compute R^2, and take the gap
    between the best and second-best.

    Returns mean over p in [0, 1].
    """
    Z = np.asarray(Z, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    K, P = Z.shape[1], Y.shape[1]
    S = np.zeros((K, P))
    for k in range(K):
        for p in range(P):
            x = Z[:, k:k+1]
            y = Y[:, p]
            mod = LinearRegression().fit(x, y)
            y_hat = mod.predict(x)
            ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
            ss_res = float(np.sum((y - y_hat) ** 2))
            S[k, p] = max(0.0, 1.0 - ss_res / ss_tot)
    gaps = np.zeros(P)
    for p in range(P):
        sorted_r2 = np.sort(S[:, p])[::-1]
        gaps[p] = (sorted_r2[0] - sorted_r2[1])/sorted_r2[0] if K >= 2 else 1
    return float(np.clip(np.mean(gaps), 0.0, 1.0))



# --------------------------- combined ---------------------------

def disentanglement_metrics(Z, Y, alpha=0.01, n_neighbors=3):
    """
    Compute DCI + MIG together. Returns dict with keys
    'D', 'C', 'I', 'MIG' (all floats in [0, 1]).

    Use this on the FULL K-dim Z (not just informed block) for each method.
    """
    Z = np.asarray(Z, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    out = dci(Z, Y, alpha=alpha)
    out['MIG'] = mig(Z, Y, n_neighbors=n_neighbors)
    out['SAP'] = sap(Z, Y)
    out['nSAP'] = nsap(Z, Y)
    return out

    



# if __name__ == '__main__':
#     # Quick sanity check
#     rng = np.random.default_rng(0)
#     N = 200
#     # Case 1: perfect disentanglement -- z_p = y_p
#     Y = rng.normal(size=(N, 3))
#     Z_perfect = Y.copy()
#     print('Perfect disentanglement:', disentanglement_metrics(Z_perfect, Y))

#     # Case 2: random Z, no relation
#     Z_random = rng.normal(size=(N, 5))
#     print('Random Z:               ', disentanglement_metrics(Z_random, Y))

#     # Case 3: Z has 5 dims, first 3 match Y, last 2 are noise
#     Z_mixed = np.hstack([Y, rng.normal(size=(N, 2))])
#     print('Y + noise factors:      ', disentanglement_metrics(Z_mixed, Y))
