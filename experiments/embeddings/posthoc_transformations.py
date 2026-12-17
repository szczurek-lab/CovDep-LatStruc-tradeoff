#!/usr/bin/env python
"""
Post-hoc transformations of pretrained image embeddings, fitted on all images (previous
version of Fig. 2; the paper now shows the train/held-out version, see heldout_eval.py).
The computation of get_results() in 02_embeddings.ipynb.

For each model (CLIP, DINOv2, ViT):
    X (N x D embeddings) -> scale
    Y = standardized one-hot class indicators of the last 20 classes (animal classes)
    representations:
        'original coords (max corr)'  Hungarian matching of embedding coordinates to classes
        'Procrustes rotation'         Kabsch rotation towards corr(Z, Y), then Hungarian matching
        'T_lambda'                    T_lambda (lambda = 0, .25, .5, .75, 1) applied to the rotated coordinates
        'T_ex'                        exclusive transformation applied to the rotated coordinates
    metrics:
        dependence = avg_p |corr(z_p, y_p)|,  structure = ||corr(Z) - I||_F

With --corr-out it also saves the correlation matrices of Fig. S9 (the computation of
cells 9-16 of 02_embeddings.ipynb): corr(Y, Z) and corr(Z) for the original coordinates,
the Procrustes rotation, T_ex, T_0 and T_1, in long format. --class-names takes a file of
"<wnid><TAB><name>, <synonyms>" lines (node_names.txt of the BREEDS benchmark) to label
the classes; without it the classes are labelled by wnid.

Usage:
    python posthoc_transformations.py --emb-dir embeddings_out \
        --out ../../results/embeddings/posthoc_transformations.csv \
        --corr-out ../../results/embeddings/posthoc_correlations.csv \
        --class-names breeds_info/node_names.txt
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import scale

from utils import compute_T_from_sample, evaluate, hungarian_match, kabsch_rotation

MODELS = {"CLIP": "clip", "DINOv2": "dinov2", "ViT": "vit"}
LAM_SEQ = [0, 0.25, 0.5, 0.75, 1.0]


def get_results(npz_path, first_class=20):
    d = np.load(npz_path, allow_pickle=True)
    X = d["embeddings"]
    y, names = d["y_fine"], d["names_fine"]
    mask = y >= 0
    X_sub, y_sub = X[mask], y[mask]

    y = np.array(pd.get_dummies(y_sub))[:, first_class:]
    z = scale(X_sub)
    y = scale(y)

    rows = []
    # coordinate selection
    cols, signs = hungarian_match(z, y)
    rows.append(("original coords (max corr)", np.nan, *evaluate(z[:, cols] * signs, y)))

    # rotation
    z_kabsch = scale(kabsch_rotation(z, y))
    cols, signs = hungarian_match(z_kabsch, y)
    z_kabsch = z_kabsch[:, cols] * signs
    rows.append(("Procrustes rotation", np.nan, *evaluate(z_kabsch, y)))

    # transformations
    for lam in LAM_SEQ:
        T = compute_T_from_sample(z_kabsch, y, lam)
        rows.append(("T_lambda", lam, *evaluate(z_kabsch @ T.T, y)))
    T = compute_T_from_sample(z_kabsch, y, -1)
    rows.append(("T_ex", np.nan, *evaluate(z_kabsch @ T.T, y)))

    return rows, X_sub.shape[0], y.shape[1]


S7_REPRESENTATIONS = ["original coords (max corr)", "Procrustes rotation", "T_ex", "T_0", "T_1"]


def get_correlations(npz_path, first_class=20, names_map=None):
    """corr(Y, Z) (P x P) and corr(Z) (P x P) for the representations of Fig. S9, long format."""
    d = np.load(npz_path, allow_pickle=True)
    X, y, names = d["embeddings"], d["y_fine"], d["names_fine"]
    mask = y >= 0
    X_sub, y_sub = X[mask], y[mask]
    wnids = list(np.asarray(names)[np.unique(y_sub)][first_class:])
    labels = [names_map.get(w, w) if names_map else w for w in wnids]

    y = scale(np.array(pd.get_dummies(y_sub))[:, first_class:])
    z = scale(X_sub)
    P = y.shape[1]

    cols, signs = hungarian_match(z, y)
    z_dim = z[:, cols] * signs
    z_kabsch = scale(kabsch_rotation(z, y))
    cols, signs = hungarian_match(z_kabsch, y)
    z_kabsch = scale(z_kabsch[:, cols] * signs)
    reps = [z_dim, z_kabsch] + [scale(z_kabsch @ compute_T_from_sample(z_kabsch, y, lam).T) for lam in (-1, 0, 1)]

    rows = []
    for rep, zr in zip(S7_REPRESENTATIONS, reps):
        for matrix, M in (("corr_YZ", np.corrcoef(y.T, zr.T)[:P, P:]), ("corr_Z", np.corrcoef(zr.T))):
            for i in range(P):
                for j in range(P):
                    rows.append(dict(representation=rep, matrix=matrix, row=i, col=j,
                                     **{"class": labels[i] if matrix == "corr_YZ" else ""}, value=M[i, j]))
    return rows


def read_class_names(path):
    out = {}
    with open(path) as f:
        for line in f:
            if "\t" in line:
                wnid, name = line.rstrip("\n").split("\t", 1)
                out[wnid] = name.split(",")[0].strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default="embeddings_out", help="folder with embeddings_<model>.npz")
    ap.add_argument("--out", default="posthoc_transformations.csv")
    ap.add_argument("--corr-out", default=None, help="also save the Fig. S9 correlation matrices here")
    ap.add_argument("--class-names", default=None, help="wnid -> name file (BREEDS node_names.txt)")
    args = ap.parse_args()

    out = []
    for model, key in MODELS.items():
        rows, N, P = get_results(os.path.join(args.emb_dir, f"embeddings_{key}.npz"))
        print(f"{model}: N={N}, P={P}")
        out += [dict(model=model, representation=r, **{"lambda": lam}, dependence=dep, structure=struct)
                for r, lam, dep, struct in rows]

    df = pd.DataFrame(out)
    df.to_csv(args.out, index=False)
    print(df.round(3).to_string(index=False))
    print(f"saved -> {args.out}")

    if args.corr_out:
        names_map = read_class_names(args.class_names) if args.class_names else None
        corr = []
        for model, key in MODELS.items():
            corr += [dict(model=model, **r) for r in
                     get_correlations(os.path.join(args.emb_dir, f"embeddings_{key}.npz"), names_map=names_map)]
        pd.DataFrame(corr).to_csv(args.corr_out, index=False)
        print(f"saved -> {args.corr_out}")


if __name__ == "__main__":
    main()
