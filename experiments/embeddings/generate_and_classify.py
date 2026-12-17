#!/usr/bin/env python
"""
Generate synthetic latent observations of two classes (A, B; used in the paper: tabby vs
Egyptian cat) in the T_lambda latent spaces of pretrained embeddings, then classify them with
one-vs-rest classifiers trained on the ORIGINAL latents. Reports 3-way contingency tables
(A / B / other) for each transformation.

Pipeline (identical to emb.ipynb, get_results()), fitted on all images and all classes:
    X (N x d) -> scale -> kabsch_rotation(z, y) -> scale
              -> hungarian_match -> z_inf (N x 40, column p aligned with class p)
    Z_lam = z_inf @ T_lambda.T  for each lambda in --lambdas (0 = T_0, 1 = T_1)

Generation for a target class c in a given latent space:
    dim c        ~ uniform draw from observed values in the top --q tail of dim c
    with --suppress pair/all, the dims of competing classes are drawn from their bottom tail
    other dims   ~ independent empirical marginals (--other-mode marginal) or the Gaussian
                   fitted to Z conditioned on the fixed dims (--other-mode gauss_cond)
  With --suppress none --per-class n, n samples are generated for EVERY class; the classes
  other than A and B form the 'other' row.

Classifiers: two logistic regressions (A-vs-rest, B-vs-rest) trained on the latents of the real
images with class_weight='balanced'. --classifier-space lambda (default): trained separately in
each T_lambda space, and the generated vectors are classified there. --classifier-space original:
trained once in the z_inf space (before T_lambda); the generated vectors are mapped back with
the inverse of T_lambda and classified by these fixed classifiers (a lambda whose T_lambda is
singular, i.e. lambda = 1 with all classes, is skipped); features: all latent dims (--features all) or only the class's
own dim (--features own). 3-way prediction: argmax of (p_A, p_B) if >= 0.5, else 'other'.

The pipeline and the classifiers are fitted once; --n-seeds k repeats only the generation
with seeds --seed, ..., --seed + k - 1 (column `seed`; the 'original (train)' rows are
written once, for the first seed).

Usage (paper settings):
    python generate_and_classify.py --npz embeddings_out/embeddings_dinov2.npz \
        --class-a n02123045 --name-a tabby --class-b n02124075 --name-b Egyptian_cat \
        --suppress none --other-mode gauss_cond --per-class 100 --q 0.05 [--n-seeds 20]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.linalg
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, scale

CLASS_A, CLASS_B = "n02124075", "n02125311"   # Egyptian cat, cougar (tabby = n02123045)
A, B = "Egyptian cat", "cougar"
LABELS = [A, B, "other"]


# ----------------------------------------------------------------------------- #
# Transformations (copied from emb.ipynb; unused lam == -1 branch removed)
# ----------------------------------------------------------------------------- #
def kabsch_rotation(Z_full, Y):
    N, K = Z_full.shape
    P = Y.shape[1]
    Zc = (Z_full - Z_full.mean(0)) / (Z_full.std(0) + 1e-12)
    Yc = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    corr = (Zc.T @ Yc) / N                      # K x P Pearson corr (no NaNs here)
    H = np.zeros((K, K))
    H[:, :P] = corr
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    return Z_full @ R.T


def hungarian_match(Z, Y):
    P = Y.shape[1]
    Zc = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    Yc = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    C = (Zc.T @ Yc) / Z.shape[0]
    row_ind, col_ind = linear_sum_assignment(-np.abs(C))
    cols = np.empty(P, dtype=int)
    for r, c in zip(row_ind, col_ind):
        cols[c] = r
    signs = np.sign(C[cols, np.arange(P)])
    signs[signs == 0] = 1.0
    return cols, signs


def compute_T_lambda_from_cov(Sigma_Z, Sigma_ZY, lam):
    P = Sigma_Z.shape[0]
    Sigma_Z_inv_half = np.linalg.inv(np.real(scipy.linalg.sqrtm(Sigma_Z)))
    M = Sigma_Z_inv_half @ Sigma_ZY
    U, _, Vt = np.linalg.svd(M)
    Q = U @ Vt
    T0 = Q.T @ Sigma_Z_inv_half
    if lam <= 1e-9:
        return T0
    Sigma_tZY = T0 @ Sigma_ZY
    T_lam = np.zeros((P, P))
    eye = np.eye(P)
    for p in range(P):
        v = lam * Sigma_tZY[:, p] + (1 - lam) * eye[:, p]
        T_lam[p, :] = v / np.linalg.norm(v)
    return T_lam @ T0


def compute_T_lambda(Z_inf, Y, lam):
    Z_c = (Z_inf - Z_inf.mean(0)) / Z_inf.std(0)
    Y_c = (Y - Y.mean(0)) / Y.std(0)
    N = Z_inf.shape[0]
    return compute_T_lambda_from_cov(Z_c.T @ Z_c / (N - 1), Z_c.T @ Y_c / (N - 1), lam)


def build_latents(npz_path, label_key="y_fine", names_key="names_fine", lambdas=(0, 1), first_class=0):
    """first_class > 0: only the class indicators from this index on are covariates (all
    images kept, as in posthoc_transformations.py); the other images have y_idx < 0."""
    d = np.load(npz_path, allow_pickle=True)
    X, y, names = d["embeddings"].astype(np.float64), d[label_key], d[names_key]
    mask = y >= 0
    X, y = X[mask], y[mask]
    classes = np.unique(y)                         # pd.get_dummies column order
    wnids = np.asarray(names)[classes][first_class:]
    Y = scale(np.array(pd.get_dummies(y), dtype=float)[:, first_class:])
    z = scale(X)
    z_new = scale(kabsch_rotation(z, Y))
    cols, signs = hungarian_match(z_new, Y)
    z_inf = z_new[:, cols] * signs
    lat, maps = {}, {}
    for lam in lambdas:
        tag = f"T_{lam:g}"
        M = compute_T_lambda(z_inf, Y, lam).T
        Z = z_inf @ M
        # safety: make every column positively correlated with its class
        c = np.array([np.corrcoef(Z[:, p], Y[:, p])[0, 1] for p in range(Z.shape[1])])
        s = np.where(c < 0, -1.0, 1.0)
        lat[tag], maps[tag] = Z * s, M * s       # Z_lam = z_inf @ maps[tag]
    y_idx = np.searchsorted(classes, y) - first_class   # 0..P-1, aligned with latent columns
    return lat, y_idx, list(wnids), z_inf, maps


# ----------------------------------------------------------------------------- #
# Generation
# ----------------------------------------------------------------------------- #
def generate(Z, high, low, n, q, rng, q_low=None, other_mode="marginal"):
    """high: dims drawn from top-q tail; low: dims from bottom-q_low tail.
    Remaining dims:
      other_mode='marginal'   -> independent draw from each dim's empirical marginal
      other_mode='gauss_cond' -> joint draw from the Gaussian fitted to Z (mean, full
                                 covariance), conditioned on the fixed tail values."""
    q_low = q if q_low is None else q_low
    N, P = Z.shape
    G = Z[rng.integers(0, N, size=(n, P)), np.arange(P)]    # independent marginals
    for p in high:
        pool = Z[Z[:, p] >= np.quantile(Z[:, p], 1 - q), p]
        G[:, p] = rng.choice(pool, n)
    for p in low:
        pool = Z[Z[:, p] <= np.quantile(Z[:, p], q_low), p]
        G[:, p] = rng.choice(pool, n)
    fixed = list(high) + list(low)
    rest = [p for p in range(P) if p not in fixed]
    if other_mode == "gauss_cond" and rest:
        mu, S = Z.mean(0), np.cov(Z, rowvar=False)
        S_ff = S[np.ix_(fixed, fixed)]
        S_rf = S[np.ix_(rest, fixed)]
        K = np.linalg.solve(S_ff, S_rf.T).T                  # S_rf S_ff^-1
        cond_mean = mu[rest] + (G[:, fixed] - mu[fixed]) @ K.T
        cond_cov = S[np.ix_(rest, rest)] - K @ S_rf.T
        L = np.linalg.cholesky(cond_cov + 1e-10 * np.eye(len(rest)))
        G[:, rest] = cond_mean + rng.standard_normal((n, len(rest))) @ L.T
    return G


def make_test_set(Z, t, c, n, q, suppress, rng, q_low=None, other_mode="marginal", n_other=None, per_class=None):
    """n samples for class A and for class B, n_other samples for 'other'.
    suppress='none': only the target dim is fixed (top tail). The 'other' group is built the
    same way from the remaining classes: each sample picks one of the P-2 other classes
    uniformly at random and fixes THAT class's dim from its top tail."""
    P = Z.shape[1]
    others = lambda keep: [p for p in range(P) if p != keep]
    Xs, ys = [], []
    if per_class is not None:        # exactly per_class samples from every class
        if suppress != "none":
            raise ValueError("--per-class requires --suppress none")
        n, n_other = per_class, per_class * (P - 2)
    if suppress == "none":
        n_other = 0 if n_other is None else n_other
        spec = {A: ([t], []), B: ([c], [])}
    else:
        n_other = n if n_other is None else n_other
        if suppress == "pair":
            spec = {A: ([t], [c]), B: ([c], [t])}
        else:  # all class-aligned dims other than the target -> bottom tail
            spec = {A: ([t], others(t)), B: ([c], others(c))}
    for lab, (hi, lo) in spec.items():
        Xs.append(generate(Z, hi, lo, n, q, rng, q_low, other_mode))
        ys += [lab] * n
    if n_other > 0:
        if suppress == "none":
            rest = [p for p in range(P) if p not in (t, c)]
            picks = rng.choice(rest, n_other) if per_class is None else np.repeat(rest, per_class)
            for p in rest:
                k = int((picks == p).sum())
                if k:
                    Xs.append(generate(Z, [p], [], k, q, rng, q_low, other_mode))
        else:
            Xs.append(generate(Z, [], [t, c], n_other, q, rng, q_low, other_mode))
        ys += ["other"] * n_other
    return np.vstack(Xs), np.array(ys)


# ----------------------------------------------------------------------------- #
# Classifiers
# ----------------------------------------------------------------------------- #
def fit_ovr(Z, y_bin, dims):
    sc = StandardScaler().fit(Z[:, dims])
    clf = LogisticRegression(class_weight="balanced", max_iter=5000, C=1.0)
    clf.fit(sc.transform(Z[:, dims]), y_bin)
    return lambda A: clf.predict_proba(sc.transform(A[:, dims]))[:, 1]


def predict3(pt, pc):
    out = np.full(len(pt), "other", dtype=object)
    out[(pt >= 0.5) & (pt >= pc)] = A
    out[(pc >= 0.5) & (pc > pt)] = B
    return out


def table(y_true, y_pred):
    tab = pd.crosstab(pd.Categorical(y_true, LABELS), pd.Categorical(y_pred, LABELS),
                      rownames=["true"], colnames=["pred"], dropna=False)
    return tab


def main():
    global CLASS_A, CLASS_B, A, B, LABELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="embeddings_out/embeddings_dinov2.npz")
    ap.add_argument("--n-gen", type=int, default=500, help="generated samples per group")
    ap.add_argument("--n-other", type=int, default=None,
                    help="generated 'other' samples (default: n-gen for pair/all, 0 for none)")
    ap.add_argument("--per-class", type=int, default=None,
                    help="with --suppress none: generate exactly this many samples for EVERY class "
                         "(overrides --n-gen / --n-other); non-target classes form the 'other' row")
    ap.add_argument("--q", type=float, default=0.10, help="top-tail quantile for the target dim (0.10 = top decile)")
    ap.add_argument("--q-low", type=float, default=None, help="bottom-tail quantile for suppressed dims (default: same as --q)")
    ap.add_argument("--suppress", choices=["pair", "all", "none"], default="pair",
                    help="none = fix only the target dim (top tail); no generated 'other' group")
    ap.add_argument("--features", choices=["all", "own"], default="all")
    ap.add_argument("--other-mode", choices=["marginal", "gauss_cond"], default="marginal",
                    help="how non-tail dims are sampled: independent marginals, or conditional Gaussian (joint)")
    ap.add_argument("--class-a", default=CLASS_A, help="wnid of class A")
    ap.add_argument("--name-a", default=A)
    ap.add_argument("--class-b", default=CLASS_B, help="wnid of class B")
    ap.add_argument("--name-b", default=B)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1.0],
                    help="lambda values for T_lambda (0 = T_0, 1 = T_1), each in [0, 1]")
    ap.add_argument("--seed", type=int, default=0, help="seed of the (first) generation")
    ap.add_argument("--n-seeds", type=int, default=1,
                    help="repeat the generation with seeds seed, ..., seed + n_seeds - 1")
    ap.add_argument("--classifier-space", choices=["lambda", "original"], default="lambda",
                    help="lambda: classifiers trained in each T_lambda space on the real latents; original: "
                         "one pair of classifiers trained once on the real latents before T_lambda, and the "
                         "generated vectors mapped back with the inverse of T_lambda before classification")
    ap.add_argument("--first-class", type=int, default=0,
                    help="use only the class indicators from this index on as covariates, all images kept "
                         "(20 = the 20 animal classes of Fig. 2); the 'other' row then holds the other "
                         "covariate classes")
    ap.add_argument("--model", default=None,
                    help="model name for the output (default: taken from the npz name, embeddings_<model>.npz)")
    ap.add_argument("--out", default="contingency_tables.csv")
    args = ap.parse_args()
    CLASS_A, CLASS_B, A, B = args.class_a, args.class_b, args.name_a, args.name_b
    LABELS = [A, B, "other"]
    model = args.model or {"clip": "CLIP", "dinov2": "DINOv2", "vit": "ViT"}.get(
        Path(args.npz).stem.removeprefix("embeddings_"), Path(args.npz).stem)

    if any(l < 0 or l > 1 for l in args.lambdas):
        ap.error("--lambdas must lie in [0, 1]")
    lat, y_idx, wnids, z_inf, maps = build_latents(args.npz, lambdas=args.lambdas, first_class=args.first_class)
    summary = []
    t, c = wnids.index(CLASS_A), wnids.index(CLASS_B)
    y_true_orig = np.where(y_idx == t, A, np.where(y_idx == c, B, "other"))
    print(f"N={len(y_idx)}, P={len(wnids)}; {A}->dim {t}, {B}->dim {c}; "
          f"suppress={args.suppress}, other={args.other_mode}, features={args.features}, n_gen={args.n_gen}/class, n_other={args.n_other}, per_class={args.per_class}\n")

    rows = []
    seeds = range(args.seed, args.seed + args.n_seeds)
    P = z_inf.shape[1]
    dims_t = list(range(P)) if args.features == "all" else [t]
    dims_c = list(range(P)) if args.features == "all" else [c]
    if args.classifier_space == "original":      # one pair of classifiers for all lambdas
        f_t0, f_c0 = fit_ovr(z_inf, y_idx == t, dims_t), fit_ovr(z_inf, y_idx == c, dims_c)
    for tag, Z in lat.items():
        if args.classifier_space == "original":
            # with all classes Y has rank P - 1, so T_1 is singular and cannot be inverted: skip it
            if np.linalg.matrix_rank(maps[tag]) < P:
                print(f"=== {tag}: T_lambda is singular, no back-transformation; skipped\n")
                continue
            M_inv = np.linalg.inv(maps[tag])
            back = lambda G, M_inv=M_inv: G @ M_inv          # T_lambda space -> z_inf space
            f_t = lambda G, back=back: f_t0(back(G))
            f_c = lambda G, back=back: f_c0(back(G))
        else:
            f_t = fit_ovr(Z, y_idx == t, dims_t)
            f_c = fit_ovr(Z, y_idx == c, dims_c)
        pred_o = predict3(f_t(Z), f_c(Z))

        for seed in seeds:
            rng = np.random.default_rng(seed)
            Xg, yg = make_test_set(Z, t, c, args.n_gen, args.q, args.suppress, rng, args.q_low, args.other_mode,
                                   args.n_other, args.per_class)
            pred_g = predict3(f_t(Xg), f_c(Xg))
            splits = [("generated (test)", yg, pred_g)]
            if seed == args.seed:
                splits.append(("original (train)", y_true_orig, pred_o))
            for split, yt, yp in splits:
                tab = table(yt, yp)
                acc = np.trace(tab.values) / tab.values.sum()
                if args.n_seeds == 1:
                    print(f"=== {tag} | {split} | accuracy {acc:.3f}")
                    print(tab.to_string(), "\n")
                if split.startswith("generated"):
                    summary.append({"transformation": tag, "seed": seed, "accuracy": round(acc, 3),
                                    **{f"{tr}->{pr}": int(tab.loc[tr, pr]) for tr in LABELS for pr in LABELS
                                       if tab.loc[tr].sum() > 0}})
                for tr in LABELS:
                    for pr in LABELS:
                        rows.append(dict(model=model, seed=seed, transformation=tag, **{"lambda": float(tag[2:])},
                                         split=split, true=tr, pred=pr, count=int(tab.loc[tr, pr])))
    print("=== summary: generated (test), true->pred counts")
    summary = pd.DataFrame(summary)
    if args.n_seeds > 1:
        summary = summary.drop(columns="seed").groupby("transformation", sort=False).mean().round(2)
        print(f"(mean over {args.n_seeds} seeds)")
    print(summary.to_string(), "\n")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
