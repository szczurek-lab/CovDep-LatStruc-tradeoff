"""Simulated data from the iFA generative model (paper, Appendix C).

Scenarios for the covariate covariance Sigma_Y (P = 5):
    'PN' - positive and negative correlations        (scenario 1)
    'AR' - autoregressive, (Sigma_Y)_ij = 0.6^|i-j|  (scenario 2)
    'P'  - positive, all off-diagonals 0.25          (scenario 3)
    'N'  - negative, all off-diagonals -0.25         (scenario 4)

In the earlier experiment code these were called 'pos_neg_strong4',
'AR_strong3', 'strong_same4' and 'neg_same'; beta corresponds to beta_type 'M'.
"""
import numpy as np
from sklearn.preprocessing import scale

__all__ = [
    "SCENARIOS",
    "sigma_y",
    "default_params",
    "generate_data",
    "vary_alpha",
    "vary_beta",
    "vary_N",
    "vary_noise",
]

SCENARIOS = ("PN", "AR", "P", "N")

_SIGMA_Y_PN = np.array([
    [ 1.0,  0.6, -0.5, -0.5,  0.4],
    [ 0.6,  1.0, -0.6, -0.6,  0.6],
    [-0.5, -0.6,  1.0,  0.5, -0.5],
    [-0.5, -0.6,  0.5,  1.0, -0.5],
    [ 0.4,  0.6, -0.5, -0.5,  1.0],
])


def sigma_y(scenario, alpha=1.0):
    """Covariate covariance for a scenario.

    alpha in [0, 1] moves Sigma_Y towards the identity:
    (1 - alpha) * I + alpha * Sigma_Y.
    """
    P = 5
    if scenario == "PN":
        S = _SIGMA_Y_PN.copy()
    elif scenario == "AR":
        idx = np.arange(P)
        S = 0.6 ** np.abs(np.subtract.outer(idx, idx))
    elif scenario == "P":
        S = 0.25 * np.ones((P, P)) + 0.75 * np.eye(P)
    elif scenario == "N":
        S = -0.25 * np.ones((P, P)) + 1.25 * np.eye(P)
    else:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIOS}.")
    return (1 - alpha) * np.eye(P) + alpha * S


def default_params(scenario="PN", alpha=1.0):
    """Fixed simulation settings used in the paper."""
    return {
        "N": 500,
        "D": 100,
        "M": 1,
        "K": 10,
        "beta": np.array([0.9, 0.75, 0.6, 0.45, 0.3]),
        "Sigma_Y": sigma_y(scenario, alpha),
        "noise_to_signal_ratio": 0.1,
    }


def generate_data(N, D, M, K, beta, Sigma_Y, noise_to_signal_ratio, seed=None):
    """Sample covariates Y, factors Z, loadings W and views X.

    The first P = len(beta) factors are informed:
        z_p | y_p ~ N(beta_p * y_p, 1 - beta_p^2),
    the remaining K - P factors are N(0, 1).

    Uses the global NumPy seed, in the same order as the paper's experiments,
    so a given seed reproduces the datasets behind the results.

    Returns a dict with
        'X'      - {'M0': ..., 'M1': ...} standardized views, the iFA input
        'Y'      - N x P standardized covariates
        'Z'      - N x K true factors
        'W'      - list of K x D loadings
        'X_raw'  - list of unstandardized views
    """
    if seed is not None:
        np.random.seed(seed)
    P = len(beta)

    y = scale(np.random.multivariate_normal(mean=np.zeros(P), cov=Sigma_Y, size=N))

    z = np.random.normal(size=(N, K))
    for p in range(P):
        z[:, p] = np.random.normal(beta[p] * y[:, p], np.sqrt(1 - beta[p] ** 2))

    noise_sd = np.sqrt(noise_to_signal_ratio * K)
    w, x = [], []
    for m in range(M):
        w_m = np.random.normal(size=(K, D)) * np.random.binomial(n=1, p=0.9, size=(K, D))
        x_m = z @ w_m + noise_sd * np.random.normal(size=(N, D))
        w.append(w_m)
        x.append(x_m)

    return {
        "X": {f"M{m}": scale(x[m]) for m in range(M)},
        "Y": y,
        "Z": z,
        "W": w,
        "X_raw": x,
    }


# ----------------------------------------------------------------------------
# parameter sweeps
# ----------------------------------------------------------------------------

def vary_alpha(scenario, n_params=5):
    """alpha = 0, 1/(n-1), ..., 1: from independent to fully correlated covariates."""
    return [default_params(scenario, alpha=i / (n_params - 1)) for i in range(n_params)]


def vary_beta(scenario, n_params=5):
    """Scale beta by b from 0.1 / min(beta) to 1; entries are kept >= 0.1."""
    base = default_params(scenario)["beta"]
    out = []
    for b in np.linspace(0.1 / np.min(base), 1, n_params):
        params = default_params(scenario)
        params["beta"] = np.maximum(base * b, 0.1)
        out.append(params)
    return out


def vary_N(scenario, values=(50, 100, 250, 500, 750, 1000, 1500, 2000)):
    out = []
    for n in values:
        params = default_params(scenario)
        params["N"] = n
        out.append(params)
    return out


def vary_noise(scenario, values=(0.01, 0.05, 0.1, 0.15, 0.2)):
    out = []
    for v in values:
        params = default_params(scenario)
        params["noise_to_signal_ratio"] = v
        out.append(params)
    return out
