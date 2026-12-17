"""Read the result tables in `results/` into the in-memory format used by `toolkit.plotting`.

The csv files are in long format (one row per method x replicate or fold). The plotting
functions take
    agg = {method: [evaluate-tuple per replicate]}
with evaluate-tuple = (dependence, structure, var_exp, var_exp_joint, per_factor, dci, time),
as returned by `toolkit.metrics.evaluate`.
"""
import numpy as np
import pandas as pd

DCI_COLUMNS = ["D", "C", "I", "MIG", "SAP", "nSAP"]


def _tuple(row):
    dci = None
    if all(np.isfinite(row[k]) for k in ("D", "C", "I", "MIG")):
        dci = {k: row[k] for k in DCI_COLUMNS}
    return (row["dependence"], row["structure"], row["var_exp"], row["var_exp_joint"], None, dci,
            row["time_s"])


def to_agg(df, order_by=("rep",)):
    """{method: [evaluate-tuple per row]} for the rows of `df` (one setting)."""
    order = [c for c in order_by if c in df.columns]
    if order:
        df = df.sort_values(order)
    return {m: [_tuple(r) for _, r in g.iterrows()] for m, g in df.groupby("method", sort=False)}


def load_simulations(path):
    return pd.read_csv(path)


def simulation_agg(df, scenario, sweep, param_index):
    """agg of one simulation setting, e.g. simulation_agg(df, 'PN', 'vary_alpha', 4)."""
    sub = df[(df.scenario == scenario) & (df.sweep == sweep) & (df.param_index == param_index)]
    if sub.empty:
        raise ValueError(f"no results for {scenario}, {sweep}, {param_index}")
    return to_agg(sub)


def sweep_aggs(df, scenario, sweep, value_column):
    """{parameter value: agg} along a sweep, e.g. sweep_aggs(df, 'PN', 'vary_alpha', 'alpha')."""
    sub = df[(df.scenario == scenario) & (df.sweep == sweep)]
    return {v: to_agg(g) for v, g in sorted(sub.groupby(value_column), key=lambda t: t[0])}


def real_data_agg(df, K):
    """agg of the real-data results for K factors (folds play the role of replicates)."""
    return to_agg(df[df.K == K], order_by=("fold",))
