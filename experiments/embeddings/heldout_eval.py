#!/usr/bin/env python
"""
Out-of-sample version of the emb.ipynb metrics.

Stratified k-fold cross-validation (default k=5: 1600 fit / 400 held-out, i.e. 40 / 10
images per class). Every image is held out exactly once. In each fold everything is
estimated on the FIT part only and then frozen:
    feature scaling -> Kabsch rotation R -> rescaling -> Hungarian columns/signs -> T_lambda, T_ex (T_ex only when
    the class indicators are linearly independent, i.e. not with all classes, --first-class 0)
The frozen pipeline is applied to the HELD-OUT set, and the notebook's evaluate()
metrics are reported on both sets:
    align = avg_p |corr(z_p, y_p)|          (alignment with class indicators)
    indep = ||corr(Z) - I||_F               (0 = perfectly decorrelated)

Usage:
    python heldout_eval.py --npz embeddings_out/embeddings_dinov2.npz
    python heldout_eval.py --npz ... --folds 5 --seed 0
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from generate_and_classify import hungarian_match, compute_T_lambda
from utils import compute_T_from_sample


def evaluate(Z, Y):
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    align = float(np.mean(np.abs(np.mean(Zs * Ys, axis=0))))
    indep = float(np.linalg.norm(np.corrcoef(Z, rowvar=False) - np.eye(Z.shape[1]), "fro"))
    return align, indep


def kabsch_R(Z, Y):
    N, K = Z.shape
    P = Y.shape[1]
    Zc = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    Yc = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    H = np.zeros((K, K))
    H[:, :P] = (Zc.T @ Yc) / N
    U, _, Vt = np.linalg.svd(H)
    return Vt.T @ U.T


def run(X, y, idx_fit, idx_te, fold, lambdas, model="", first_class=0):
    classes = np.unique(y)
    onehot = (y[:, None] == classes[None, :]).astype(float)[:, first_class:]
    Xf, Xt, Yf_raw, Yt = X[idx_fit], X[idx_te], onehot[idx_fit], onehot[idx_te]
    Yf = (Yf_raw - Yf_raw.mean(0)) / Yf_raw.std(0)

    # ---- fit on FIT set only ----
    mu, sd = Xf.mean(0), Xf.std(0)
    zf, zt = (Xf - mu) / sd, (Xt - mu) / sd
    R = kabsch_R(zf, Yf)
    rf, rt = zf @ R.T, zt @ R.T
    mu2, sd2 = rf.mean(0), rf.std(0)
    rf, rt = (rf - mu2) / sd2, (rt - mu2) / sd2
    cols, signs = hungarian_match(rf, Yf)
    inf_f, inf_t = rf[:, cols] * signs, rt[:, cols] * signs
    cols0, signs0 = hungarian_match(zf, Yf)          # baseline: raw coordinates with max corr

    out = []
    def add(name, Zf_, Zt_):
        a_f, i_f = evaluate(Zf_, Yf_raw)
        a_t, i_t = evaluate(Zt_, Yt)
        out.append(dict(model=model, fold=fold, n_fit=len(idx_fit), n_heldout=len(idx_te), representation=name, align_fit=a_f, align_heldout=a_t,
                        indep_fit=i_f, indep_heldout=i_t))
    add("original coords (max corr)", zf[:, cols0] * signs0, zt[:, cols0] * signs0)
    add("Procrustes rotation", inf_f, inf_t)
    for lam in lambdas:
        T = compute_T_lambda(inf_f, Yf, lam)
        add(f"T_{lam:g}", inf_f @ T.T, inf_t @ T.T)
    # T_ex inverts Sigma_ZY after T_0. With all classes the one-hot Y has rank P - 1, so that
    # matrix is singular and T_ex is not defined: it is left out.
    if np.linalg.matrix_rank(Yf) == Yf.shape[1]:
        T = compute_T_from_sample(inf_f, Yf, -1)
        add("T_ex", inf_f @ T.T, inf_t @ T.T)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="embeddings_out/embeddings_dinov2.npz")
    ap.add_argument("--folds", type=int, default=5, help="k for stratified k-fold CV")
    ap.add_argument("--seed", type=int, default=0, help="shuffle seed for the fold assignment")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--model", default=None,
                    help="model name for the output (default: taken from the npz name, embeddings_<model>.npz)")
    ap.add_argument("--first-class", type=int, default=0,
                    help="use only the class indicators from this index on as covariates, all images "
                         "kept (20 = the 20 animal classes of Fig. 2; default 0 = all 40 classes, Fig. S8)")
    ap.add_argument("--out", default=None,
                    help="output csv (default: heldout_metrics_<number of classes>classes.csv)")
    args = ap.parse_args()

    model = args.model or {"clip": "CLIP", "dinov2": "DINOv2", "vit": "ViT"}.get(
        Path(args.npz).stem.removeprefix("embeddings_"), Path(args.npz).stem)
    d = np.load(args.npz, allow_pickle=True)
    X, y = d["embeddings"].astype(np.float64), d["y_fine"]
    X, y = X[y >= 0], y[y >= 0]
    args.out = args.out or f"heldout_metrics_{len(np.unique(y)) - args.first_class}classes.csv"
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    rows = [r for k, (i_fit, i_te) in enumerate(skf.split(X, y))
            for r in run(X, y, i_fit, i_te, k, args.lambdas, model, args.first_class)]
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    order = df["representation"].drop_duplicates().tolist()
    g = df.drop(columns=["model", "fold", "n_fit", "n_heldout"]).groupby("representation")
    print(f"{args.folds}-fold stratified CV: fit N={df.n_fit.iloc[0]}, held-out N={df.n_heldout.iloc[0]} per fold\n")
    print("mean over folds:\n", g.mean().loc[order].round(3).to_string(), "\n")
    print("std over folds:\n", g.std().loc[order].round(3).to_string())
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
