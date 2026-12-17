"""Closed-form optimal transformations of the latent space (paper, Sec. 3.2).

All transformations act on P latent dimensions paired with P covariates.
Given Sigma_Z = Cov(Z) and Sigma_ZY = Cov(Z, Y), each function returns a
P x P matrix T so that the transformed latents are Z_tilde = T z
(for a data matrix with rows as observations: Z_tilde = Z @ T.T).

    T_0   - independent latents: whitening + Procrustes alignment (Eq. 2)
    T_1   - strongest pairwise dependence (Eq. 4)
    T_lam - interpolation, lam in [0, 1]; T_lam = T_1 at lam = 1 (Eq. 5-6)
    T_ex  - exclusive one-to-one dependence: Cov(Z_tilde, Y) diagonal (Eq. 7-8)

Theorem 3.1: J(T_ex) <= J(T_0) <= J(T_lam) <= J(T_1), with J(T) = tr(Cov(Z_tilde, Y)).
"""
import warnings

import numpy as np
import scipy.linalg

__all__ = [
    "population_covariances",
    "sample_covariances",
    "T_0",
    "T_lambda",
    "T_1",
    "T_ex",
    "compute_T",
    "compute_T_from_sample",
    "apply_T",
    "dependence",
    "structure_deviation",
]


# ----------------------------------------------------------------------------
# covariances
# ----------------------------------------------------------------------------

def population_covariances(beta, Sigma_Y):
    """Sigma_Z and Sigma_ZY implied by the iFA model, z_p | y_p ~ N(beta_p y_p, 1 - beta_p^2)."""
    beta = np.asarray(beta, dtype=float)
    Db = np.diag(beta)
    Sigma_Z = Db @ Sigma_Y @ Db + np.diag(1.0 - beta ** 2)
    Sigma_ZY = Db @ Sigma_Y
    return Sigma_Z, Sigma_ZY


def sample_covariances(Z, Y):
    """Sample Sigma_Z and Sigma_ZY of column-standardized Z (N x P) and Y (N x P)."""
    Zc = (Z - Z.mean(0)) / Z.std(0)
    Yc = (Y - Y.mean(0)) / Y.std(0)
    N = Z.shape[0]
    return (Zc.T @ Zc) / (N - 1), (Zc.T @ Yc) / (N - 1)


# ----------------------------------------------------------------------------
# transformations
# ----------------------------------------------------------------------------

def _inv_sqrtm(S):
    return np.linalg.inv(np.real(scipy.linalg.sqrtm(S)))


def _normalize_rows(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def T_0(Sigma_Z, Sigma_ZY):
    """Independent latents: max tr(T Sigma_ZY) s.t. T Sigma_Z T' = I.

    T_0 = Q* Sigma_Z^{-1/2}, Q* = V U' where Sigma_Z^{-1/2} Sigma_ZY = U D V'.
    """
    S_inv_half = _inv_sqrtm(Sigma_Z)
    U, _, Vt = np.linalg.svd(S_inv_half @ Sigma_ZY)
    Q = Vt.T @ U.T
    return Q @ S_inv_half


def T_lambda(Sigma_Z, Sigma_ZY, lam):
    """Trade-off between independence (lam = 0) and dependence (lam = 1).

    Row p of the whitened-space map is lam * (Sigma_{Z0 Y})_{.p} + (1 - lam) e_p,
    normalized to unit length; the result is composed with T_0.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1].")
    T0 = T_0(Sigma_Z, Sigma_ZY)
    S0 = T0 @ Sigma_ZY
    P = S0.shape[0]
    T_white = _normalize_rows((lam * S0 + (1 - lam) * np.eye(P)).T)
    return T_white @ T0


def T_1(Sigma_Z, Sigma_ZY):
    """Strongest pairwise latent-covariate dependence."""
    return T_lambda(Sigma_Z, Sigma_ZY, 1.0)


def T_ex(Sigma_Z, Sigma_ZY):
    """Exclusive dependence: Cov(Z_tilde, Y) is diagonal.

    Row p of the whitened-space map is row p of Sigma_{Z0 Y}^{-1}, normalized.
    Requires Sigma_ZY to be invertible; if it is (numerically) singular, the
    pseudo-inverse is used and a warning is raised.
    """
    T0 = T_0(Sigma_Z, Sigma_ZY)
    S0 = T0 @ Sigma_ZY
    if np.linalg.cond(S0) > 1e10:
        warnings.warn("Sigma_ZY is (nearly) singular; T_ex uses the pseudo-inverse.")
    S0_inv = np.linalg.pinv(S0)
    return _normalize_rows(S0_inv) @ T0


def compute_T(Sigma_Z, Sigma_ZY, kind="lambda", lam=None):
    """Dispatch: kind in {'0', '1', 'lambda', 'ex'}."""
    kind = str(kind)
    if kind == "0":
        return T_0(Sigma_Z, Sigma_ZY)
    if kind == "1":
        return T_1(Sigma_Z, Sigma_ZY)
    if kind == "lambda":
        if lam is None:
            raise ValueError("kind='lambda' needs lam.")
        return T_lambda(Sigma_Z, Sigma_ZY, lam)
    if kind == "ex":
        return T_ex(Sigma_Z, Sigma_ZY)
    raise ValueError(f"Unknown kind {kind!r}.")


def compute_T_from_sample(Z, Y, kind="lambda", lam=None):
    """compute_T on the sample covariances of standardized (Z, Y)."""
    return compute_T(*sample_covariances(Z, Y), kind=kind, lam=lam)


def apply_T(Z, T):
    """Transform the rows of Z (N x P): Z_tilde = Z @ T.T."""
    return Z @ T.T


# ----------------------------------------------------------------------------
# objectives
# ----------------------------------------------------------------------------

def dependence(T, Sigma_ZY):
    """J(T) = tr(T Sigma_ZY): total pairwise latent-covariate covariance."""
    return float(np.trace(T @ Sigma_ZY))


def structure_deviation(T, Sigma_Z):
    """F(T) = ||T Sigma_Z T' - I||_F: distance from independent unit-variance latents."""
    return float(np.linalg.norm(T @ Sigma_Z @ T.T - np.eye(T.shape[0])))
