"""
Fit the regression baseline (Y as the first P factors, PCA the residual for
the remaining K-P factors) on a list of (X, Y) datasets for varying K, and
plot the variance explained of X by the resulting K-factor model vs K.
 
The regression baseline:
    Z = [Y | PCA_{K-P}(X - Y W_y)]
where W_y = (Y'Y)^-1 Y'X is the OLS regression of X on Y.
 
Variance explained =
    1 - || X - Z B ||_F^2 / || X - X_bar ||_F^2
where B is the OLS regression of (centered) X on Z. This is the
joint variance explained of X by the K-factor representation Z.
 
USAGE
-----
    from variance_sweep import variance_explained_vs_k, plot_var_exp_vs_k
 
    datasets = {
        'breastTCGA':  (X_breast, Y_breast),
        'ovarianTCGA': (X_ov, Y_ov),
        'simulated':   (X_sim, Y_sim),
    }
    results = variance_explained_vs_k(datasets, k_max=20)
    plot_var_exp_vs_k(results, save_path='var_exp_vs_k.png')
"""
 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import scale
 
 
def regression_baseline(X_concat, Y, K):
    """
    Z = [Y | PCA_{K-P}(X - Y W_y)].
 
    Identical to the simulation.py version. Returns Z (N x K) with the first
    P columns equal to Y and the next K-P columns from PCA on the residual.
    """
    N, _ = X_concat.shape
    P = Y.shape[1]
    W_y, *_ = np.linalg.lstsq(Y, X_concat, rcond=None)
    R = X_concat - Y @ W_y
    n_extra = K - P
    if n_extra <= 0:
        return np.asarray(Y, dtype=float)
    extra = PCA(n_components=n_extra).fit_transform(R)
    return np.hstack([Y, extra])
 
 
def var_exp_full(Z, X):
    """
    Joint variance explained of X by the K-factor matrix Z via multivariate
    OLS:  1 - ||X_c - Z_d B||_F^2 / ||X_c||_F^2,  with intercept in Z_d.
 
    Matches the var_exp_full metric in simulation.py.
    """
    N = Z.shape[0]
    Xc = X - X.mean(0)
    Zd = np.hstack([Z, np.ones((N, 1))])
    B, *_ = np.linalg.lstsq(Zd, Xc, rcond=None)
    resid = Xc - Zd @ B
    total = float(np.sum(Xc ** 2)) + 1e-12
    return 1.0 - float(np.sum(resid ** 2)) / total
 
 
def variance_explained_vs_k(datasets, k_max=None, k_min=None):
    """
    Sweep K from k_min to k_max for each dataset and return a results dict.
 
    Parameters
    ----------
    datasets : dict[name] -> (X, Y).  X shape (N, D), Y shape (N, P).
               Y must be 2D (use Y[:, None] for single-target).
    k_max    : max K; auto-capped at min(N-1, D).  Default min(20, cap).
    k_min    : min K; defaults to P (the number of Y columns).  K < P is
               not meaningful for this baseline (the first P slots are Y).
 
    Returns
    -------
    dict[name] -> dict with keys:
        'k'     : array of K values evaluated
        'mean'  : array of variance-explained values (one per K)
        'k_min' : P used as lower bound
        'k_max' : cap used for this dataset
    """
    results = {}
    for name, (X, Y) in datasets.items():
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y[:, None]
        N, D = X.shape
        P = Y.shape[1]
        # per-feature standardize as the simulation does
        X_std = scale(X)
        Y_std = Y
        cap = min(N - 1, D)
        kmax_eff = cap if k_max is None else min(k_max, cap)
        kmin_eff = P if k_min is None else max(k_min, P)
        if kmax_eff < kmin_eff:
            print(f"  skipping '{name}' (cap={kmax_eff} < k_min={kmin_eff})")
            continue
        ks = np.arange(kmin_eff, kmax_eff + 1)
        means = np.zeros(len(ks))
        print(f"  '{name}': N={N}, D={D}, P={P}; "
              f"sweeping K={kmin_eff}..{kmax_eff}")
        for i, K in enumerate(ks):
            Z = regression_baseline(X_std, Y_std, int(K))
            means[i] = var_exp_full(Z, X_std)
        results[name] = {
            'k': ks, 'mean': means, 'k_min': kmin_eff, 'k_max': kmax_eff,
        }
    return results
 
 
def plot_var_exp_vs_k(results, save_path=None, figsize=(8.5, 5.5),
                      title='Variance explained vs K (regression baseline)',
                      ylabel=r'joint variance explained in $X$',
                      xlabel='number of factors $K$'):
    """
    One line per dataset; x = K, y = variance explained of X.
    """
    fig, ax = plt.subplots(figsize=figsize)
    cmap = plt.get_cmap('tab10')
    for i, (name, r) in enumerate(results.items()):
        color = cmap(i % 10)
        ax.plot(r['k'], r['mean'],
                marker='o', linewidth=2, markersize=6,
                color=color, label=name, zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=9, framealpha=0.9)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=140, bbox_inches='tight')
        print(f"saved {save_path}")
    return fig, ax