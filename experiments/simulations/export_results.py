"""
Convert simulation results (.npz from the run scripts) to one long-format csv.

One row per (scenario, sweep, parameter value, method, replicate) with columns
    scenario, scenario_name, beta_type, sweep, param_index, alpha, b, N, noise,
    method, rep, dependence, structure, var_exp, var_exp_joint, time_s,
    D, C, I, MIG, SAP, nSAP

    dependence    avg_p |corr(z_p, y_p)|
    structure     ||corr(Z_inf) - I||_F       (the paper's figures plot its square root)
    var_exp       avg_p R^2(z_p, X)           (variance explained by individual factors)
    var_exp_joint R^2(Z_inf, X)               (variance explained by all informed factors)
    D, C, I, MIG, SAP, nSAP                   disentanglement metrics (NaN if not computed)

Entries 'oracle_*_lam*' are left out: they were computed with an earlier version of T_0.

With --consistency-out, the inference diagnostics of iFA (no T) along the vary_N sweep
(Fig. S18) are also written, one row per (scenario, N, replicate, factor p):
    true_beta, estimated_beta   beta_p and its estimate
    mse_beta                    (estimated_beta - true_beta)^2
    cosine_sim                  |cos(z_hat_p, z_p^*)| between estimated and true informed factor
Averages over p give the 'mse_beta_mean' and 'cosine_sim_mean' of the run scripts.
--scenarios restricts both outputs to some scenarios (PN, AR, P, N).

Usage (from experiments/simulations):
    python export_results.py output --out ../../results/simulations/simulations.csv
    python export_results.py output --out simulations.csv \
        --consistency-out ../../results/simulations/consistency.csv --scenarios PN
Several input folders can be given; for files present in more than one, the last one wins.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

SCENARIOS = {"pos_neg_strong4": "PN", "AR_strong3": "AR", "strong_same4": "P", "neg_same": "N"}
N_VALUES = [50, 100, 250, 500, 750, 1000, 1500, 2000]
NOISE_VALUES = [0.01, 0.05, 0.1, 0.15, 0.2]
B_VALUES = np.linspace(0.1 / 0.3, 1, 5)          # beta_type 'M': min(beta) = 0.3
FILE_RE = re.compile(r"^(?P<scenario>.+)_(?P<beta>[A-Z]\d?)_(?P<sweep>vary_[A-Za-z]+)_(?P<idx>\d+)(?:_(?P<method>[a-z]+))?\.npz$")
DCI_KEYS = ["D", "C", "I", "MIG", "SAP", "nSAP"]


def param_values(sweep, i):
    v = dict(alpha=1.0, b=1.0, N=500, noise=0.1)
    if sweep == "vary_alpha":
        v["alpha"] = i / 4
    elif sweep == "vary_beta":
        v["b"] = float(B_VALUES[i])
    elif sweep == "vary_N":
        v["N"] = N_VALUES[i]
    elif sweep == "vary_noise":
        v["noise"] = NOISE_VALUES[i]
    return v


def parse_record(rec):
    """Evaluate-tuple -> dict of scalar metrics."""
    out = dict(dependence=np.nan, structure=np.nan, var_exp=np.nan, var_exp_joint=np.nan, time_s=np.nan)
    out.update({k: np.nan for k in DCI_KEYS})
    if rec is None:                      # failed run
        return out
    rec = list(rec)
    for name, x in zip(["dependence", "structure", "var_exp", "var_exp_joint"], rec[:4]):
        out[name] = float(x)
    for x in rec[4:]:
        if isinstance(x, dict) and "D" in x:
            out.update({k: float(x[k]) for k in DCI_KEYS if k in x})
        elif isinstance(x, (float, int, np.floating, np.integer)) and np.isnan(out["time_s"]):
            out["time_s"] = float(x)
    return out


def consistency_rows(scenario, idx, res, method="ours_no_t"):
    rows = []
    for rep, rec in enumerate(res[method]):
        diag = next((x for x in (rec or ())[4:] if isinstance(x, dict) and "estimated_betas" in x), None)
        if diag is None:
            continue
        for p, (tb, eb, mse, cs) in enumerate(zip(diag["true_betas"], diag["estimated_betas"],
                                                  diag["mse_beta_per"], diag["cosine_sim_per"])):
            rows.append(dict(scenario=scenario, method=method, N=N_VALUES[idx], rep=rep, factor=p + 1,
                             true_beta=float(tb), estimated_beta=float(eb), mse_beta=float(mse),
                             cosine_sim=float(cs)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="folders with .npz result files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta-type", default="M")
    ap.add_argument("--consistency-out", default=None, help="also write the Fig. S18 diagnostics here")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS.values()))
    args = ap.parse_args()

    files = {}
    for d in args.inputs:
        for f in os.listdir(d):
            m = FILE_RE.match(f)
            if (m and m["scenario"] in SCENARIOS and SCENARIOS[m["scenario"]] in args.scenarios
                    and m["beta"] == args.beta_type):
                files[f] = os.path.join(d, f)

    rows, cons = [], []
    for f, path in sorted(files.items()):
        m = FILE_RE.match(f)
        sweep, idx = m["sweep"], int(m["idx"])
        res = np.load(path, allow_pickle=True)
        if sweep == "vary_N" and m["method"] is None and "ours_no_t" in res.files:
            cons += consistency_rows(SCENARIOS[m["scenario"]], idx, res)
        for method in res.files:
            if method.startswith("oracle_") and "_lam" in method:
                continue
            for rep, rec in enumerate(res[method]):
                rows.append(dict(scenario=SCENARIOS[m["scenario"]], scenario_name=m["scenario"], beta_type=m["beta"],
                                 sweep=sweep, param_index=idx, **param_values(sweep, idx),
                                 method=method, rep=rep, **parse_record(rec)))

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.6g")
    print(f"{len(files)} files, {len(df)} rows -> {args.out}")
    print(df.groupby(["scenario", "sweep"]).method.nunique().unstack().to_string())

    if args.consistency_out:
        c = pd.DataFrame(cons)
        c.to_csv(args.consistency_out, index=False, float_format="%.6g")
        print(f"{len(c)} rows -> {args.consistency_out}")
        print(c.groupby(["scenario", "N"]).rep.nunique().unstack().to_string())


if __name__ == "__main__":
    main()
