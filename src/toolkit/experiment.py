"""One simulation replicate: generate data, fit iFA and the linear baselines,
evaluate every method.

The output has the format used by the plotting functions in `toolkit.plotting`:
    {method_key: evaluate-tuple}
and several replicates are collected as
    {method_key: [evaluate-tuple per replicate]}.

Method keys: 'ours_no_t', 'ours_lam{lam}', 'PCA', 'PLS', 'SPCA_Bair',
'SPCA_Barshan', 'regression' (Y as factors), and 'oracle_population_no_t'.
"""
import time
import warnings

import numpy as np
from sklearn.decomposition import PCA

from . import baselines, matching, metrics, simulation, transformations

__all__ = ["PAPER_LAMBDAS", "PAPER_IFA_SETTINGS", "run_replicate", "run_replicates", "collect"]

PAPER_LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PAPER_IFA_SETTINGS = {"max_iter": 2000, "max_iter_pretrain": 250, "elbo_tres": 5e-7}


def run_replicate(params, seed, lambdas=PAPER_LAMBDAS, ifa_settings=None,
                  methods=("iFA", "PCA", "PLS", "SPCA_Bair", "SPCA_Barshan", "regression"),
                  compute_dci=True, verbose=False):
    """Run all methods on one dataset drawn from `params` with `seed`."""
    from iFA import FAModel
    import contextlib, io

    ifa_settings = {**PAPER_IFA_SETTINGS, **(ifa_settings or {})}
    data = simulation.generate_data(**params, seed=seed)
    X, Y, Z = data["X"], data["Y"], data["Z"]
    x_concat = np.hstack(data["X_raw"])
    K, P = Z.shape[1], Y.shape[1]
    out = {}

    def ev(Z_inf, **kw):
        return metrics.evaluate(Z_inf, Y, x_concat, compute_dci=compute_dci, **kw)

    # population reference
    Sigma_Z, Sigma_ZY = transformations.population_covariances(params["beta"], params["Sigma_Y"])
    out["oracle_population_no_t"] = metrics.tradeoff_point_population(np.eye(P), Sigma_Z, Sigma_ZY) + (np.nan, np.nan)

    quiet = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with quiet, warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if "iFA" in methods:
            t0 = time.perf_counter()
            model = FAModel(X=X, K=K, Y=Y, seed=seed)
            model.fit(max_iter=ifa_settings["max_iter"],
                      max_iter_pretrain=ifa_settings["max_iter_pretrain"],
                      elbo_tres=ifa_settings["elbo_tres"])
            out["ours_no_t"] = ev(model.get_latent_factors()[:, :P]) + (time.perf_counter() - t0,)
            for lam in lambdas:
                t0 = time.perf_counter()
                model.fine_tune(lambda_T=lam, max_iter=ifa_settings["max_iter"],
                                elbo_tres=ifa_settings["elbo_tres"])
                Z_lam = model.FA_transformed[float(np.round(lam, 2))]["model"].get_latent_factors()
                out[f"ours_lam{float(lam)}"] = ev(Z_lam[:, :P]) + (time.perf_counter() - t0,)

        def unsupervised(name, Z_full):
            cols, signs = matching.hungarian_match(Z_full, Y)
            out[name] = ev(Z_full[:, cols] * signs)

        if "PCA" in methods:
            unsupervised("PCA", PCA(n_components=K, random_state=seed).fit_transform(x_concat))
        if "PLS" in methods:
            unsupervised("PLS", baselines.fit_pls(x_concat, Y, K))
        if "SPCA_Bair" in methods:
            unsupervised("SPCA_Bair", baselines.spca_bair(x_concat, Y, K))
        if "SPCA_Barshan" in methods:
            unsupervised("SPCA_Barshan", baselines.spca_barshan(x_concat, Y, K))
        if "regression" in methods:
            out["regression"] = ev(baselines.regression_baseline(x_concat, Y, K)[:, :P])

    return out


def collect(replicates):
    """[{method: tuple}, ...] -> {method: [tuple, ...]}."""
    agg = {}
    for rep in replicates:
        for k, v in rep.items():
            agg.setdefault(k, []).append(v)
    return agg


def _job(args):
    params, seed, kwargs = args
    return run_replicate(params, seed, **kwargs)


def run_replicates(params, seeds, n_jobs=1, **kwargs):
    """Run `run_replicate` for each seed (in parallel if n_jobs > 1) and collect."""
    jobs = [(params, s, kwargs) for s in seeds]
    if n_jobs == 1:
        reps = [_job(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            reps = list(ex.map(_job, jobs))
    return collect(reps)
