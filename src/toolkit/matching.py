"""Pairing latent dimensions with covariates.

Unsupervised methods (PCA, FA, ...) return K factors in arbitrary order and
sign. These helpers pair P of them with the P covariates, or rotate the
latent space so that the first P dimensions align with the covariates.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LinearRegression

__all__ = ["hungarian_match", "kabsch_rotation", "regression_rotation"]


def hungarian_match(Z, Y):
    """Pair P columns of Z (N x K, K >= P) with the columns of Y by maximizing sum |corr|.

    Returns (cols, signs) such that Z[:, cols] * signs has column p paired with Y[:, p].
    """
    P = Y.shape[1]
    Zc = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    Yc = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    C = (Zc.T @ Yc) / Z.shape[0]  # K x P
    row_ind, col_ind = linear_sum_assignment(-np.abs(C))
    cols = np.empty(P, dtype=int)
    for r, c in zip(row_ind, col_ind):
        cols[c] = r
    signs = np.sign(C[cols, np.arange(P)])
    signs[signs == 0] = 1.0
    return cols, signs


def kabsch_rotation(Z_full, Y):
    """Orthogonal rotation of Z (N x K) whose first P axes best match corr(Z, Y).

    Solves the orthogonal Procrustes problem for the K x K target whose first
    P columns are corr(Z, Y) and the rest zero. Returns Z_full @ R.T.
    NaN-safe in Y.
    """
    N, K = Z_full.shape
    P = Y.shape[1]
    Zc = (Z_full - np.nanmean(Z_full, axis=0)) / (np.nanstd(Z_full, axis=0) + 1e-12)
    Yc = (Y - np.nanmean(Y, axis=0)) / (np.nanstd(Y, axis=0) + 1e-12)
    corr = np.zeros((K, P))
    for i in range(K):
        for j in range(P):
            mask = ~np.isnan(Yc[:, j]) & ~np.isnan(Zc[:, i])
            if mask.sum() >= 2:
                corr[i, j] = float(np.corrcoef(Zc[mask, i], Yc[mask, j])[0, 1])
    H = np.zeros((K, K))
    H[:, :P] = corr
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    return Z_full @ R.T


def regression_rotation(Z_full, Y):
    """Rotate Z (N x K) so that axis p is the regression direction of y_p on Z.

    Row p of R (p < P) is the normalized OLS coefficient vector of y_p on Z;
    the remaining K - P rows complete an orthonormal basis of the complement.
    The first P rows are not orthogonalized, so R is not orthogonal in general.
    This is the transformation used to initialize iFA. Returns Z_full @ R.T.
    """
    N, K = Z_full.shape
    P = Y.shape[1]
    R = np.zeros((K, K))
    for i in range(P):
        mask = ~np.isnan(Y[:, i])
        coef = LinearRegression(fit_intercept=False).fit(Z_full[mask, :], Y[mask, i]).coef_
        R[i, :] = coef / (np.linalg.norm(coef) + 1e-12)
    Q, _ = np.linalg.qr(R[:P, :].T, mode="complete")
    R[P:, :] = Q[:, P:].T
    return Z_full @ R.T
