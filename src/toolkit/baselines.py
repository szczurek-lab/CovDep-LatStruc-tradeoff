"""Linear baseline methods compared with iFA.

Each returns an N x K representation. Unsupervised outputs need to be paired
with the covariates, e.g. with `toolkit.matching.hungarian_match`.

Methods that need extra dependencies (MOFA, SOFA, iVAE, CI-iVAE) are in
`experiments/`.
"""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA

__all__ = ["regression_baseline", "spca_bair", "spca_barshan", "fit_pls"]


def regression_baseline(X_concat, Y, K):
    """Y itself as the first P factors; PCA of the residual X - Y W_y gives the other K - P."""
    P = Y.shape[1]
    W_y, *_ = np.linalg.lstsq(Y, X_concat, rcond=None)
    extra = PCA(n_components=K - P).fit_transform(X_concat - Y @ W_y)
    return np.hstack([Y, extra])


def spca_bair(X_concat, Y, K, threshold_q=0.5):
    """Supervised PCA (Bair et al., 2006).

    Keeps features whose max_p |corr(x_d, y_p)| is above the threshold_q quantile,
    then runs PCA on them.
    """
    N, D = X_concat.shape
    Xs = (X_concat - X_concat.mean(0)) / (X_concat.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    score = np.max(np.abs((Xs.T @ Ys) / N), axis=1)
    mask = score >= np.quantile(score, threshold_q)
    if mask.sum() < K:
        keep = np.argsort(-score)[:max(K, int(0.1 * D))]
        mask = np.zeros(D, dtype=bool)
        mask[keep] = True
    return PCA(n_components=K).fit_transform(X_concat[:, mask])


def spca_barshan(X_concat, Y, K, gamma_y=None):
    """Supervised PCA via HSIC (Barshan et al., 2011).

    Top-K eigenvectors U of X'HLHX, with L an RBF kernel on Y
    (bandwidth from the median heuristic by default). Returns X U.
    """
    N = X_concat.shape[0]
    Xc = X_concat - X_concat.mean(0)
    sq = cdist(Y, Y, "sqeuclidean")
    if gamma_y is None:
        med = np.median(sq[sq > 0]) if np.any(sq > 0) else 1.0
        gamma_y = 1.0 / (2.0 * med + 1e-12)
    L = np.exp(-gamma_y * sq)
    H = np.eye(N) - np.ones((N, N)) / N
    Q = Xc.T @ H @ L @ H @ Xc
    Q = 0.5 * (Q + Q.T)
    eigvals, eigvecs = np.linalg.eigh(Q)
    U = eigvecs[:, np.argsort(-eigvals)[:K]]
    return Xc @ U


def fit_pls(X_concat, Y, K, P=None):
    """PLS regression scores with K components (zero-padded if fewer are possible)."""
    n_comp = min(K, X_concat.shape[1])
    Z = PLSRegression(n_components=n_comp, scale=False).fit(X_concat, Y).transform(X_concat)
    if Z.shape[1] < K:
        Z = np.hstack([Z, np.zeros((Z.shape[0], K - Z.shape[1]))])
    return Z
