import numpy as np

def log_eps(x, eps=1e-20):
    return np.log(np.maximum(x, eps))

def xlogx(x, eps0=1e-20, eps1=1e-20):
    # x in (0,1)
    return x*log_eps(np.minimum(x, 1 - eps1), eps0)

def zscore(x, center=True, scale=True, eps=1e-12):
    """Per-feature z-score, ignoring NaNs. Constant columns become 0."""
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0, ddof=0)
    sd = np.where(sd > eps, sd, 1.0)
    
    if not center:
        return x / sd
    if not scale:
        return x - mu

    return (x - mu) / sd

def pairwise_nan_cov(X):
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    C = np.empty((p, p))

    for i in range(p):
        for j in range(p):
            mask = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
            if mask.sum() < 2:
                C[i, j] = np.nan
            else:
                C[i, j] = np.cov(X[mask, i], X[mask, j], ddof=1)[0, 1]
    return C

def pairwise_nan_corr(X):
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    C = np.empty((p, p))

    for i in range(p):
        for j in range(p):
            mask = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
            if mask.sum() < 2:
                C[i, j] = np.nan
            else:
                C[i, j] = np.corrcoef(X[mask, i], X[mask, j])[0, 1]
    return C

def pairwise_nan_cov_2(Z, Y):
    """
    Compute pairwise covariance between columns of Z and Y, ignoring NaNs.
    
    Parameters
    ----------
    Z : array-like, shape (n_samples, n_features_Z)
    Y : array-like, shape (n_samples, n_features_Y)
    
    Returns
    -------
    C : ndarray, shape (n_features_Z, n_features_Y)
        Covariance matrix.
    """
    if (Y is not None) and (Z is not None):
        Z = np.asarray(Z, dtype=float)
        Y = np.asarray(Y, dtype=float)
        nZ = Z.shape[1]
        nY = Y.shape[1]
        
        C = np.empty((nZ, nY))
        
        for i in range(nZ):
            for j in range(nY):
                mask = ~np.isnan(Z[:, i]) & ~np.isnan(Y[:, j])
                n_obs = np.sum(mask)
                if n_obs < 2:
                    C[i, j] = np.nan
                else:
                    zi = Z[mask, i]
                    yj = Y[mask, j]
                    C[i, j] = np.cov(zi, yj, ddof=1)[0, 1]
    else:
        C=None
    return C

def pairwise_nan_corr_2(Z, Y):
    if (Y is not None) and (Z is not None):
        Z = np.asarray(Z, dtype=float)
        Y = np.asarray(Y, dtype=float)
        nZ = Z.shape[1]
        nY = Y.shape[1]
        C = np.empty((nZ, nY))
        
        for i in range(nZ):
            for j in range(nY):
                mask = ~np.isnan(Z[:, i]) & ~np.isnan(Y[:, j])
                if np.sum(mask) < 2:
                    C[i, j] = np.nan
                else:
                    zi = Z[mask, i]
                    yj = Y[mask, j]
                    C[i, j] = np.corrcoef(zi, yj)[0, 1]
    else:
        C=None
    return C