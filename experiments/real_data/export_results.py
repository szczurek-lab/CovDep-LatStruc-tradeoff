"""
Convert real-data results (.npz from the run scripts) to one long-format csv.

One row per (dataset, K, fold, method) with columns
    X_name, Y_name, K, fold, method, dependence, structure, var_exp, var_exp_joint, time_s,
    D, C, I, MIG, SAP, nSAP
(see experiments/simulations/export_results.py for the metric definitions).

Usage (from experiments/real_data):
    python export_results.py output --out ../../results/real_data/breastTCGA.csv
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

FILE_RE = re.compile(r"^(?P<X>.+?)_(?P<Y>[^_]+_ys?)_(?P<K>\d+)_(?P<fold>\d+)(?:_(?P<method>[a-z]+))?\.npz$")
DCI_KEYS = ["D", "C", "I", "MIG", "SAP", "nSAP"]


def parse_record(rec):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="folders with .npz result files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="breastTCGA", help="X_name to keep")
    args = ap.parse_args()

    files = {}
    for d in args.inputs:
        for f in os.listdir(d):
            m = FILE_RE.match(f)
            if m and m["X"] == args.dataset:
                files[f] = os.path.join(d, f)

    rows = []
    for f, path in sorted(files.items()):
        m = FILE_RE.match(f)
        res = np.load(path, allow_pickle=True)
        for method in res.files:
            for rec in res[method]:
                rows.append(dict(X_name=m["X"], Y_name=m["Y"], K=int(m["K"]), fold=int(m["fold"]),
                                 method=method, **parse_record(rec)))

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.6g")
    print(f"{len(files)} files, {len(df)} rows -> {args.out}")
    print(df.groupby(["K", "method"]).fold.count().unstack(0).to_string())


if __name__ == "__main__":
    main()
