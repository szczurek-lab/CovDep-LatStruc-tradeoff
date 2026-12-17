"""Plotting in the style of the paper's figures.

    plot_generative_covariances   - Fig. S10A: Sigma_YZ and Sigma_Z of the model
    plot_transformed_covariances  - Fig. S10B: the same after T_ex, T_0, T_1/2, T_1
    plot_frontier                 - Fig. S10C: frontier of T_lambda (and T_ex)
    plot_method_scatter           - Fig. 4, S10D: methods in the trade-off plane
    plot_method_scatter_row       - Fig. 6: the same for one setting, in one row
    band_panel                    - Fig. S14: metrics along a parameter sweep
    plot_dci_population           - Fig. 5: population DCI / SAP metrics of T_lambda and T_ex
    plot_posthoc_tradeoff         - post-hoc transformations of CLIP / DINOv2 / ViT embeddings
    plot_embedding_correlations   - Fig. S9: correlation matrices of the embeddings
    plot_runtime                  - Fig. S19: runtime of the methods
    plot_beta_recovery            - Fig. S18A: estimated beta_p along N
    plot_consistency_metric       - Fig. S18B, C: MSE of beta and cosine similarity along N

Results are passed in memory as
    agg = {method_key: [evaluate-tuple per replicate]}
(see `toolkit.experiment`, or `toolkit.results` to read them from results/*.csv);
method keys follow STYLE below.
Requires matplotlib and seaborn (`pip install -e ".[notebooks]"`).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import transformations as tr

# =============================================================================
# styles
# =============================================================================

colors_ifa = [to_hex(c) for c in sns.color_palette("Oranges", 11)[1:10:2]]
colors_sofa = [to_hex(c) for c in sns.color_palette("Blues", 6)]
colors_sofa_line = to_hex(sns.color_palette("Blues", 11)[3])
colors_pca_like = [to_hex(c) for c in sns.color_palette("summer", 4)]
gray_palette = sns.color_palette("Greys", n_colors=13)

STYLE = {
    "ours_no_t":    dict(color="maroon", marker="o", s=50, label="iFA (no T)"),
    "ours_lam0.0":  dict(color=colors_ifa[0], marker="o", s=50, label=r"iFA$_\lambda$ $(\lambda=0)$"),
    "ours_lam0.25": dict(color=colors_ifa[1], marker="o", s=50, label=r"iFA$_\lambda$ $(\lambda=0.25)$"),
    "ours_lam0.5":  dict(color=colors_ifa[2], marker="o", s=50, label=r"iFA$_\lambda$ $(\lambda=0.5)$"),
    "ours_lam0.75": dict(color=colors_ifa[3], marker="o", s=50, label=r"iFA$_\lambda$ $(\lambda=0.75)$"),
    "ours_lam1.0":  dict(color=colors_ifa[4], marker="o", s=50, label=r"iFA$_\lambda$ $(\lambda=1)$"),
    "ours_lam0.9":  dict(color=colors_ifa[4], marker="o", s=50, label=r"iFA$_\lambda$ $(\lambda=0.9)$"),
    "PCA":          dict(color=colors_pca_like[0], marker="^", s=60, label="PCA"),
    "regression":   dict(color="dimgray", marker="s", s=50, label="Y as factors"),
    "PLS":          dict(color=colors_pca_like[1], marker="v", s=60, label="PLS"),
    "SPCA_Bair":    dict(color=colors_pca_like[2], marker=">", s=60, label="SPCA (Bair)"),
    "SPCA_Barshan": dict(color=colors_pca_like[3], marker="<", s=60, label="SPCA (Barshan)"),
    "MOFA":         dict(color="mediumpurple", marker="X", s=60, label="MOFA"),
    "iVAE":         dict(color="violet", marker="d", s=50, label="iVAE"),
    "CI_iVAE":      dict(color="pink", marker="d", s=50, label="CI-iVAE"),
}
SOFA_SF = [0.01, 0.02, 0.03, 0.04, 0.05, 0.1]
for _i, _sf in enumerate(SOFA_SF):
    STYLE[f"SOFA_sf{_sf}"] = dict(color=colors_sofa[_i], marker="P", s=60, label=f"SOFA$_{' '}$ sf={_sf}")

LAM_KEYS = ["ours_lam0.0", "ours_lam0.25", "ours_lam0.5", "ours_lam0.75", "ours_lam0.9", "ours_lam1.0"]
SOFA_SF_KEYS = [f"SOFA_sf{sf}" for sf in SOFA_SF]

LEGEND_GROUPS = {
    "Unsupervised": ["PCA", "MOFA"],
    "Supervised (not paired)": ["PLS", "SPCA (Bair)", "SPCA (Barshan)", "iVAE", "CI-iVAE"],
    " ": [STYLE[k]["label"] for k in ["ours_no_t"] + LAM_KEYS],
    "Supervised (paired)": [STYLE[k]["label"] for k in SOFA_SF_KEYS],
    "  ": ["Y as factors"],
}

LABEL_CORR = r"avg $|\mathrm{corr}(z_p, y_p)|$ over $p$" + "\nAssociations factor-covariate"
LABEL_FROB_SQRT = "Factor independence\n" + r"$\|\mathrm{corr}(Z_{\mathrm{inf}}) - I\|_F^{1/2}$"
LABEL_VEXP = "Data explained by individual factors\n" + r"avg $R^2(z_p, X)$ over $p$"


# =============================================================================
# reading results
# =============================================================================

def _scalar_matrix(agg, idx, trans_sqrt=False):
    """{method: array over replicates of agg[method][r][idx]} (NaN where missing)."""
    out = {}
    for m, arr in agg.items():
        vals = np.full(len(arr), np.nan, dtype=float)
        for i, row in enumerate(arr):
            try:
                v = float(row[idx])
            except (IndexError, TypeError, KeyError, ValueError):
                continue
            vals[i] = np.sqrt(v) if trans_sqrt else v
        if not np.all(np.isnan(vals)):
            out[m] = vals
    return out


_DCI_KEYS = {"D", "C", "I", "MIG"}


def _dci_scalar(agg, key):
    out = {}
    for m, arr in agg.items():
        vals = np.full(len(arr), np.nan, dtype=float)
        for i, row in enumerate(arr):
            d = next((x for x in (row or ()) if isinstance(x, dict) and _DCI_KEYS.issubset(x)), None)
            if d is not None:
                vals[i] = float(d[key])
        if not np.all(np.isnan(vals)):
            out[m] = vals
    return out


METRIC_CORR = {"extractor": lambda agg: _scalar_matrix(agg, 0),
               "ylabel": "Alignment with covariates\n" + r"avg $|\mathrm{corr}(z_p, y_p)|$ over $p$"}
METRIC_FROB_SQRT = {"extractor": lambda agg: _scalar_matrix(agg, 1, trans_sqrt=True), "ylabel": LABEL_FROB_SQRT}
METRIC_VEXP = {"extractor": lambda agg: _scalar_matrix(agg, 2), "ylabel": LABEL_VEXP}
METRIC_VEXP_JOINT = {"extractor": lambda agg: _scalar_matrix(agg, 3),
                     "ylabel": "Data explained by all the factors\n" + r"avg $R^2(z, X)$"}
METRIC_DCI_D = {"extractor": lambda agg: _dci_scalar(agg, "D"), "ylabel": "Disentanglement (D)"}
METRIC_DCI_C = {"extractor": lambda agg: _dci_scalar(agg, "C"), "ylabel": "Completeness (C)"}
METRIC_DCI_I = {"extractor": lambda agg: _dci_scalar(agg, "I"), "ylabel": "Informativeness (I)"}
METRIC_MIG = {"extractor": lambda agg: _dci_scalar(agg, "MIG"), "ylabel": "MIG\n(Mutual Information Gap)"}
METRIC_SAP = {"extractor": lambda agg: _dci_scalar(agg, "SAP"), "ylabel": "Separated Attribute Predictability (SAP)"}
METRIC_nSAP = {"extractor": lambda agg: _dci_scalar(agg, "nSAP"), "ylabel": "Normalised SAP"}


# =============================================================================
# Fig. S10A, S10B: covariance heatmaps
# =============================================================================

def _cov_matrices(beta, Sigma_Y, T):
    """(Sigma_{Y Z_tilde}, Sigma_{Z_tilde}) rounded to 2 decimals, for Z_tilde = T z."""
    Sigma_Z, Sigma_ZY = tr.population_covariances(beta, Sigma_Y)
    return (T @ Sigma_ZY).T.round(2), (T @ Sigma_Z @ T.T).round(2)


def _heatmap_pair(ax1, ax2, mat_yz, mat_z, labels_z, title, show_y, z_axis_name):
    P = mat_yz.shape[0]
    labels_y = [rf"$Y_{{{i}}}$" for i in range(1, P + 1)]

    mat_yz = mat_yz.copy(); mat_yz[np.isclose(mat_yz, 0)] = 0.0
    color_yz = (3.5 * np.diag(np.diag(mat_yz)) + 1.5 * mat_yz) / 5
    sns.heatmap(color_yz, cmap="coolwarm", vmin=-0.81, vmax=0.81, center=0, annot=mat_yz, fmt=".2f",
                xticklabels=labels_z, yticklabels=labels_y, cbar=False, ax=ax1)
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.set_yticklabels(labels_y, rotation=0)
    ax1.hlines(range(P + 1), *ax1.get_xlim(), colors="white", linewidth=2)
    ax1.vlines(range(P + 1), *ax1.get_ylim(), colors="white", linewidth=2)
    ax1.set_title(title)

    mat_z = mat_z.copy(); mat_z[np.isclose(mat_z, 0)] = 0.0
    color_z = mat_z.copy(); np.fill_diagonal(color_z, 0.9)
    sns.heatmap(color_z, cmap="coolwarm", vmin=-0.9, vmax=0.9, annot=mat_z, fmt=".2f",
                xticklabels=labels_z, yticklabels=labels_z, cbar=False, ax=ax2)
    ax2.set_xticklabels(labels_z, rotation=0)
    ax2.set_yticklabels(labels_z, rotation=0)
    ax2.set_xlabel(z_axis_name)
    ax2.hlines(range(P), *ax2.get_xlim(), colors="white", linewidth=2)
    ax2.vlines(range(P), *ax2.get_ylim(), colors="white", linewidth=2)

    if show_y:
        ax1.set_ylabel("Covariates")
        ax2.set_ylabel(z_axis_name)
    else:
        ax1.tick_params(axis="y", labelleft=False)
        ax2.tick_params(axis="y", labelleft=False)


def plot_generative_covariances(beta, Sigma_Y):
    """Fig. S10A: Sigma_YZ (top) and Sigma_Z (bottom) of the generative model."""
    P = len(beta)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(2.8, 5), gridspec_kw=dict(hspace=0.08))
    mat_yz, mat_z = _cov_matrices(beta, Sigma_Y, np.eye(P))
    _heatmap_pair(ax1, ax2, mat_yz, mat_z, [rf"$Z_{{{i}}}$" for i in range(1, P + 1)],
                  "Generative model", True, "Factors")
    return fig


def plot_transformed_covariances(beta, Sigma_Y, include_ex=True):
    """Fig. S10B: Sigma_{Y Z_tilde} and Sigma_{Z_tilde} after T_ex, T_0, T_1/2 and T_1."""
    P = len(beta)
    Sigma_Z, Sigma_ZY = tr.population_covariances(beta, Sigma_Y)
    Ts = [(r"$T_0$", tr.T_0(Sigma_Z, Sigma_ZY)),
          (r"$T_{1/2}$", tr.T_lambda(Sigma_Z, Sigma_ZY, 0.5)),
          (r"$T_1$", tr.T_1(Sigma_Z, Sigma_ZY))]
    if include_ex:
        Ts = [(r"$T_{ex}$", tr.T_ex(Sigma_Z, Sigma_ZY))] + Ts
        fig = plt.figure(figsize=(10, 5))
        gs = fig.add_gridspec(2, 5, width_ratios=[1, 0.3, 1, 1, 1], wspace=0.1, hspace=0.08)
        cols = [0, 2, 3, 4]
        show_y = [True, True, False, False]
    else:
        fig = plt.figure(figsize=(7.5, 5))
        gs = fig.add_gridspec(2, 3, wspace=0.1, hspace=0.08)
        cols = [0, 1, 2]
        show_y = [True, False, False]

    labels = [rf"$\tilde{{Z}}_{{{i}}}$" for i in range(1, P + 1)]
    for (title, T), c, sy in zip(Ts, cols, show_y):
        mat_yz, mat_z = _cov_matrices(beta, Sigma_Y, T)
        _heatmap_pair(fig.add_subplot(gs[0, c]), fig.add_subplot(gs[1, c]),
                      mat_yz, mat_z, labels, title, sy, "Latent dims")
    fig.subplots_adjust(top=0.88, bottom=0.10, left=0.08, right=0.98)
    return fig


# =============================================================================
# Fig. S10C: frontier of the transformations
# =============================================================================

def plot_frontier(beta, Sigma_Y, plot_t_ex=True, ax=None):
    """Fig. S10C: population (dependence, structure^{1/2}) of T_lambda, lambda = 0, 0.1, ..., 1, and T_ex."""
    Sigma_Z, Sigma_ZY = tr.population_covariances(beta, Sigma_Y)
    P = len(beta)

    def point(T):
        return np.mean(np.diag(T @ Sigma_ZY)), np.sqrt(np.linalg.norm(T @ Sigma_Z @ T.T - np.eye(P), "fro"))

    lambdas = np.arange(11) / 10
    pts = np.array([point(tr.T_lambda(Sigma_Z, Sigma_ZY, lam)) for lam in lambdas])

    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 4) if plot_t_ex else (4.5, 4))
    else:
        fig = ax.figure
    ax.scatter(pts[:, 0], pts[:, 1], c=[gray_palette[i] for i in range(11)], s=40, edgecolors="none")

    if plot_t_ex:
        x_ex, y_ex = point(tr.T_ex(Sigma_Z, Sigma_ZY))
        ax.scatter([x_ex], [y_ex], color="black", s=40, marker="D")
        ax.annotate(r"$T_{ex}$", (x_ex, y_ex), xytext=(8, 0), textcoords="offset points",
                    fontsize=9, color="black", ha="left", va="center")

    ax.set_xlabel(LABEL_CORR)
    ax.set_ylabel(LABEL_FROB_SQRT)
    ax.tick_params(axis="both", length=0, pad=6)

    cmap = mpl.colors.ListedColormap(gray_palette)
    norm = mpl.colors.BoundaryNorm(boundaries=np.linspace(0, 1, 12), ncolors=cmap.N)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.05, format="%.1f")
    cbar.set_label(r"$\lambda$", rotation=0)
    cbar.ax.tick_params(labelsize=8)
    return fig


# =============================================================================
# Fig. S10D: methods in the trade-off plane
# =============================================================================

def scatter_panel(corr_dict, y_dict, ax, ylabel="", title="", draw_lam_path=True, draw_sofa_path=True,
                  oracle=None):
    """One cloud per method (replicates) with a large outlined marker at the mean."""
    for m, st in STYLE.items():
        if m not in corr_dict or m not in y_dict or np.all(np.isnan(y_dict[m])):
            continue
        xs, ys = corr_dict[m], y_dict[m]
        ax.scatter(xs, ys, alpha=0.45, edgecolors="none", **st)
        ax.scatter([np.nanmean(xs)], [np.nanmean(ys)], facecolors=st["color"], edgecolors="black",
                   marker=st["marker"], s=st["s"] * 2.2, zorder=3)

    def _means(keys):
        pts = [(np.nanmean(corr_dict[k]), np.nanmean(y_dict[k]))
               for k in keys if k in corr_dict and k in y_dict and not np.all(np.isnan(y_dict[k]))]
        return np.array(pts) if len(pts) >= 2 else None

    if draw_lam_path and (m := _means(LAM_KEYS)) is not None:
        ax.plot(m[:, 0], m[:, 1], color="darkred", linestyle="dashed", alpha=0.5, zorder=2,
                label=r"ours: $\lambda$ path (means)")
    if draw_sofa_path and (m := _means(SOFA_SF_KEYS)) is not None:
        ax.plot(m[:, 0], m[:, 1], color=colors_sofa_line, linestyle="dashed", alpha=0.7, zorder=2,
                label="SOFA: scaling-factor path")
    if oracle is not None:
        ax.axhline(oracle[1], linestyle="dotted", color="gray")
        ax.axvline(oracle[0], linestyle="dotted", color="gray")

    ax.set_xlabel(LABEL_CORR)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)


def plot_method_scatter(aggs, titles=None, figsize=None, legend_xs=(0.1, 0.35, 0.6, 0.75, 0.9),
                        sharey=False):
    """Fig. S10D: for each setting, factor independence (top) and variance explained
    (bottom) against factor-covariate association.

    aggs   : list of {method: [evaluate-tuple per replicate]}, one per column.
    titles : column titles.
    sharey : passed to plt.subplots; "row" gives the panels of a row a common y axis.
    """
    n = len(aggs)
    fig, axes = plt.subplots(2, n, figsize=figsize or (4.5 * n, 7.5), sharex=True, sharey=sharey,
                             squeeze=False)
    for i, agg in enumerate(aggs):
        corr = _scalar_matrix(agg, 0)
        scatter_panel(corr, _scalar_matrix(agg, 1, trans_sqrt=True), axes[0, i], ylabel=LABEL_FROB_SQRT)
        scatter_panel(corr, _scalar_matrix(agg, 2), axes[1, i], ylabel=LABEL_VEXP)
        if sharey and i > 0:
            for ax in axes[:, i]:
                ax.set_ylabel("")
        axes[0, i].set_xlabel(" ")
        if i > 0:
            axes[0, i].set_ylabel(" ")
            axes[1, i].set_ylabel(" ")
        if titles is not None:
            axes[0, i].set_title(titles[i])

    _group_legends(fig, axes[0], legend_xs)
    plt.tight_layout()
    return fig


def _group_legends(fig, axes, legend_xs):
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    for x, (gname, gmethods) in zip(legend_xs, LEGEND_GROUPS.items()):
        gh = [h for h, l in zip(handles, labels) if l in gmethods]
        gl = [l for l in labels if l in gmethods]
        if gh:
            fig.add_artist(fig.legend(gh, gl, loc="upper center", bbox_to_anchor=(x, 0.02), title=gname,
                                      title_fontsize=10, fontsize=9, ncol=1, frameon=False, markerscale=1.5))


def plot_method_scatter_row(agg, figsize=(9, 4), legend_xs=(0.1, 0.35, 0.6, 0.75, 0.9)):
    """Fig. 6: one setting, factor independence (left) and variance explained (right)
    against factor-covariate association."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    corr = _scalar_matrix(agg, 0)
    scatter_panel(corr, _scalar_matrix(agg, 1, trans_sqrt=True), axes[0], ylabel=LABEL_FROB_SQRT, title=" ")
    scatter_panel(corr, _scalar_matrix(agg, 2), axes[1], ylabel=LABEL_VEXP, title=" ")
    _group_legends(fig, axes, legend_xs)
    plt.tight_layout()
    return fig


# =============================================================================
# Fig. S14: metrics along a parameter sweep
# =============================================================================

_BAND_STYLE = {
    "ours": {"face": colors_ifa[1], "edge": colors_ifa[4],
             "low": {"key": "ours_lam0.0", "label": r"iFA $T_\lambda$, $\lambda=0$", "dash": (3, 3)},
             "high": {"key": "ours_lam1.0", "label": r"iFA $T_\lambda$, $\lambda=1$", "dash": None},
             "zorder": 4},
    "sofa": {"face": colors_sofa[2], "edge": colors_sofa[4],
             "low": {"key": "SOFA_sf0.01", "label": r"SOFA, sf$=0.01$", "dash": (3, 3)},
             "high": {"key": "SOFA_sf0.1", "label": r"SOFA, sf$=0.1$", "dash": None},
             "zorder": 2},
}
_BASELINE_STYLE = {
    "PCA": {"color": colors_pca_like[0], "label": "PCA", "marker": "^"},
    "regression": {"color": "dimgray", "label": "Y as factors", "marker": "s"},
}


def _method_mean_per_x(per_x, key):
    out = np.full(len(per_x), np.nan)
    for i, d in enumerate(per_x):
        if key in d:
            v = np.asarray(d[key], dtype=float)
            v = v[np.isfinite(v)]
            if v.size:
                out[i] = v.mean()
    return out


def _draw_band(ax, xs, low, high, face, edge, low_label, high_label, low_dash, high_dash, zorder,
               band_alpha=0.18, lw=1.8):
    xs = np.asarray(xs, dtype=float)
    bottom, top = np.minimum(low, high), np.maximum(low, high)
    ok = np.isfinite(bottom) & np.isfinite(top)
    if ok.sum() >= 2:
        ax.fill_between(xs[ok], bottom[ok], top[ok], color=face, alpha=band_alpha, linewidth=0, zorder=zorder)
    for curve, label, dash in ((low, low_label, low_dash), (high, high_label, high_dash)):
        ok = np.isfinite(curve)
        if ok.sum() < 2:
            continue
        kw = dict(color=edge, linewidth=lw, zorder=zorder + 1, marker="o", markersize=4.5, label=label)
        if dash is not None:
            kw["dashes"] = dash
        ax.plot(xs[ok], curve[ok], **kw)


def _draw_band_cell(ax, xs, per_x):
    for name in ("sofa", "ours"):
        st = _BAND_STYLE[name]
        _draw_band(ax, xs, _method_mean_per_x(per_x, st["low"]["key"]), _method_mean_per_x(per_x, st["high"]["key"]),
                   st["face"], st["edge"], st["low"]["label"], st["high"]["label"],
                   st["low"]["dash"], st["high"]["dash"], st["zorder"])
    for key, st in _BASELINE_STYLE.items():
        curve = _method_mean_per_x(per_x, key)
        ok = np.isfinite(curve)
        if ok.sum() >= 2:
            ax.plot(np.asarray(xs)[ok], curve[ok], color=st["color"], linewidth=1.6, marker=st["marker"],
                    markersize=5, label=st["label"], zorder=5)


def _render_legend(ax, groups, fontsize):
    ax.axis("off")
    handles, labels = [], []
    for j, (gname, entries) in enumerate(groups):
        if j:
            handles.append(Line2D([0], [0], color="none")); labels.append(" ")
        handles.append(Line2D([0], [0], color="none")); labels.append(r"$\bf{" + gname.replace(" ", r"\ ") + "}$")
        for h, l in entries:
            handles.append(h); labels.append(l)
    if handles:
        ax.legend(handles, labels, loc="center left", fontsize=fontsize, frameon=False,
                  handlelength=2.5, handletextpad=0.6, labelspacing=0.35)


def band_panel(layout, figsize=(14, 6), legend_split=None, legend_fontsize=9, title_fontsize=11):
    """Fig. S14: rows are sweeps, columns are metrics; iFA (and SOFA) drawn as bands
    between lambda = 0 and lambda = 1, PCA and Y as factors as lines.

    layout : list of row specs
        {'param_name': str,
         'results_by_value': {param_value: {method: [evaluate-tuple per replicate]}},
         'metrics': [METRIC_*, ... or None for an empty cell],
         'legend': bool}
    legend_split : {group_name: column} to place the legend groups ('iFA', 'SOFA',
        'Baselines') in given columns of a legend row.
    """
    n_cols = len(layout[0]["metrics"]) + (1 if layout[0].get("legend") else 0)
    fig, axes = plt.subplots(len(layout), n_cols, figsize=figsize, sharex="col", squeeze=False)

    for r, spec in enumerate(layout):
        xs = list(spec["results_by_value"].keys())
        aggs = list(spec["results_by_value"].values())
        for c, metric in enumerate(spec["metrics"]):
            ax = axes[r, c]
            if metric is None:
                ax.axis("off")
                continue
            _draw_band_cell(ax, xs, [metric["extractor"](agg) for agg in aggs])
            ax.grid(alpha=0.25)
            ax.set_title(metric["ylabel"], fontsize=title_fontsize)
            ax.set_xlabel(spec["param_name"])

        if not spec.get("legend"):
            continue
        hmap = {}
        for c in range(len(spec["metrics"])):
            for h, l in zip(*axes[r, c].get_legend_handles_labels()):
                hmap.setdefault(l, h)
        groups = []
        for gname, key, between in (("iFA", "ours", "Between iFA models"), ("SOFA", "sofa", "Between SOFA models")):
            st = _BAND_STYLE[key]
            entries = [(hmap[l], l) for l in (st["low"]["label"], st["high"]["label"]) if l in hmap]
            if entries:
                entries.append((Patch(facecolor=st["face"], alpha=0.15, edgecolor=st["edge"]), between))
                groups.append((gname, entries))
        base = [(hmap[s["label"]], s["label"]) for s in _BASELINE_STYLE.values() if s["label"] in hmap]
        if base:
            groups.append(("Baselines", base))

        if legend_split:
            by_col = {}
            for g in groups:
                by_col.setdefault(legend_split.get(g[0], n_cols - 1), []).append(g)
            for c, gl in by_col.items():
                _render_legend(axes[r, c], gl, legend_fontsize)
        else:
            _render_legend(axes[r, -1], groups, legend_fontsize)

    plt.tight_layout()
    return fig


# =============================================================================
# Fig. 5: population disentanglement metrics along a sweep
# =============================================================================

DCI_REGIMES = [  # (lambda or 'ex', label, line colour, marker face colour, line style)
    (0.0, r"$T_\lambda,\ \lambda=0$", "#FCA9A5", "#FCA9A5", "-"),
    (0.25, r"$T_\lambda,\ \lambda=0.25$", "#F27065", "#F27065", "-"),
    (0.5, r"$T_\lambda,\ \lambda=0.5$", "#DC3D33", "#DC3D33", "-"),
    (0.75, r"$T_\lambda,\ \lambda=0.75$", "#A11B15", "#A11B15", "-"),
    (1.0, r"$T_\lambda,\ \lambda=1$", "#5C0904", "#5C0904", "-"),
    ("ex", r"$T_\mathrm{ex}$", "gold", "none", "-."),
]
DCI_LABELS = {"D": "Disentanglement (D)", "C": "Completeness (C)", "I": "Informativeness (I)",
              "SAP": "Separated Attribute \nPredictability (SAP)", "nSAP": "Normalised SAP"}


def dci_population_sweep(beta, Sigma_Y_by_x, include_ex=True):
    """{regime: {metric: array over x}} of the population DCI metrics of T_lambda and T_ex."""
    from .disentanglement import dci_population
    regimes = [r[0] for r in DCI_REGIMES if include_ex or r[0] != "ex"]
    out = {r: {k: np.zeros(len(Sigma_Y_by_x)) for k in DCI_LABELS} for r in regimes}
    for i, Sigma_Y in enumerate(Sigma_Y_by_x):
        Sigma_Z, Sigma_ZY = tr.population_covariances(beta, Sigma_Y)
        for r in regimes:
            T = tr.T_ex(Sigma_Z, Sigma_ZY) if r == "ex" else tr.T_lambda(Sigma_Z, Sigma_ZY, r)
            m = dci_population(T @ Sigma_Z @ T.T, T @ Sigma_ZY, Sigma_Y)
            for k in DCI_LABELS:
                out[r][k][i] = m[k]
    return out


def plot_dci_population(xs, sweep, xlabel=r"$\alpha$", metrics=("D", "C", "I", "SAP", "nSAP"), figsize=(15, 3)):
    """Fig. 5: one panel per metric, one line per transformation (output of dci_population_sweep)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize, sharey="row", squeeze=False)
    for ax, k in zip(axes[0], metrics):
        for r, label, color, face, ls in DCI_REGIMES:
            if r in sweep:
                ax.plot(xs, sweep[r][k], color=color, linestyle=ls, linewidth=1.6, marker="o",
                        markersize=4.5, markerfacecolor=face, label=label)
        ax.set_title(DCI_LABELS[k], fontsize=11)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.05, 1.05)
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, frameon=False, handlelength=2.5)
    plt.tight_layout(rect=(0, 0, 0.88, 1))
    return fig


# =============================================================================
# Post-hoc transformations of pretrained embeddings
# =============================================================================

EMBEDDING_COLORS = {"CLIP": "tab:blue", "DINOv2": "tab:orange", "ViT": "tab:green"}


def plot_posthoc_tradeoff(df, figsize=(6.5, 4.5), xlims=((0.27, 0.31), (0.6, 0.82))):
    """Trade-off plane for CLIP, DINOv2 and ViT (posthoc_transformations.csv): coordinates
    with max corr (star), Procrustes rotation (diamond), T_lambda (dots, darker = larger
    lambda) and T_ex (open circle). The x axis is broken between the two ranges in xlims."""
    lams = sorted(df.loc[df.representation == "T_lambda", "lambda"].unique())
    lam_alpha = {l: 0.15 + 0.85 * (l - lams[0]) / (lams[-1] - lams[0]) for l in lams}
    xl, xr = xlims

    fig, (a1, a2) = plt.subplots(1, 2, sharey=True, figsize=figsize,
                                 gridspec_kw=dict(width_ratios=[xl[1] - xl[0], xr[1] - xr[0]], wspace=0.1))
    for model, color in EMBEDDING_COLORS.items():
        d = df[df.model == model]
        for ax in (a1, a2):
            for _, r in d[d.representation == "T_lambda"].iterrows():
                ax.scatter(r.dependence, np.sqrt(r.structure), color=color, alpha=lam_alpha[r["lambda"]], s=60)
            for rep, kw in (("original coords (max corr)", dict(marker="*", s=100)),
                            ("Procrustes rotation", dict(marker="D", s=70))):
                r = d[d.representation == rep].iloc[0]
                ax.scatter(r.dependence, np.sqrt(r.structure), color=color, zorder=10, **kw)
            r = d[d.representation == "T_ex"].iloc[0]
            ax.scatter(r.dependence, np.sqrt(r.structure), marker="o", facecolors="none", edgecolors=color, s=55)
    a1.set_xlim(*xl); a2.set_xlim(*xr)
    a1.set_xticks([round((xl[0] + xl[1]) / 2, 2)])   # one tick on the narrow left segment
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", left=False)
    a1.axvline(xl[1] - 0.001, color="gray", ls="--", lw=1)
    a2.axvline(xr[0] + 0.001, color="gray", ls="--", lw=1)
    d = 0.02  # break marks on the x axis
    for ax, x0 in ((a1, 1.0), (a2, 0.0)):
        w = d * (a2.get_position().width / ax.get_position().width) if ax is a1 else d
        ax.plot((x0 - w, x0 + w), (-d, d), transform=ax.transAxes, color="k", clip_on=False, lw=1)
    a1.set_ylabel("Factor independence: " + r"$\|\mathrm{corr}(Z_{\mathrm{inf}}) - I\|_F^{1/2}$")
    fig.supxlabel("Alignment with covariates: " + r"avg $|\mathrm{corr}(z_p, y_p)|$ over $p$", fontsize=10, y=0.0)

    header = lambda text: Line2D([], [], linestyle="", label=text)
    handles = [header("Models")]
    handles += [Line2D([0], [0], marker="s", linestyle="", color=c, markersize=9, label=m)
                for m, c in EMBEDDING_COLORS.items()]
    handles += [header("Standard methods"),
                Line2D([0], [0], marker="*", linestyle="", color="gray", markersize=12, label="Coordinates\nwith max corr"),
                Line2D([0], [0], marker="D", linestyle="", color="gray", markersize=9,
                       label="Procrustes \northogonal \nrotation"),
                header("Transformations")]
    handles += [Line2D([0], [0], marker="o", linestyle="", color="gray", alpha=lam_alpha[l], markersize=8,
                       label=rf"$T_\lambda (\lambda={l:.2f})$") for l in lams]
    handles += [Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none", markeredgecolor="gray",
                       markersize=8, label=r"$T_{ex}$")]
    leg = fig.legend(handles=handles, bbox_to_anchor=(1.0, 0.5), loc="center left", frameon=False,
                     handlelength=0, handletextpad=0.8, labelspacing=0.7)
    for text, h in zip(leg.get_texts(), leg.legend_handles):
        if text.get_text() in {"Models", "Standard methods", "Transformations"}:
            text.set_weight("bold"); h.set_visible(False)
    return fig


def plot_heldout_tradeoff(held, figsize=(14, 4.5), xlims=((0.26, 0.30), (0.60, 0.86))):
    """Fig. 2 (20 classes) and Fig. S8 (40 classes): held-out evaluation (heldout_metrics*.csv), for CLIP, DINOv2 and
    ViT: left the training part of each fold (where everything is fitted), right the held-out
    part. Mean over folds with +-1 sd bars in both directions (in a darker shade of the model
    colour, on top of the markers, so the small training sds stay visible); star = coordinates with max corr,
    diamond = Procrustes rotation, dots = T_lambda (darker = larger lambda), open circle =
    T_ex (if present). As in plot_posthoc_tradeoff the y axis is the square root of ||corr(Z) - I||_F (taken
    per fold, then averaged). The x axis of each panel is broken between the two ranges in xlims."""
    import matplotlib.gridspec as gridspec

    held = held.assign(indep_fit=np.sqrt(held.indep_fit), indep_heldout=np.sqrt(held.indep_heldout))
    stats = held.drop(columns=["fold", "n_fit", "n_heldout"]).groupby(
        ["model", "representation"], sort=False).agg(["mean", "std"])
    reps = held["representation"].drop_duplicates().tolist()
    lam_reps = [r for r in reps if r.startswith("T_") and r != "T_ex"]
    lams = [float(r[2:]) for r in lam_reps]
    lam_alpha = {r: 0.15 + 0.85 * (l - min(lams)) / (max(lams) - min(lams)) for r, l in zip(lam_reps, lams)}
    models = [m for m in EMBEDDING_COLORS if m in set(held["model"])]
    xl, xr = xlims

    fig = plt.figure(figsize=figsize)
    outer = gridspec.GridSpec(1, 2, figure=fig, wspace=0.2, bottom=0.14)
    first = None
    for k, (split, title) in enumerate((("fit", "Train"), ("heldout", "Held-out"))):
        inner = outer[k].subgridspec(1, 2, width_ratios=[xl[1] - xl[0], xr[1] - xr[0]], wspace=0.1)
        a1 = fig.add_subplot(inner[0], sharey=first)
        first = first or a1
        a2 = fig.add_subplot(inner[1], sharey=a1)
        for model in models:
            color = EMBEDDING_COLORS[model]
            bar_color = tuple(0.6 * c for c in to_rgb(color))  # darker shade, visible on the marker
            x, y = stats.loc[model, f"align_{split}"], stats.loc[model, f"indep_{split}"]
            for ax in (a1, a2):
                for rep in reps:
                    if rep in lam_reps:
                        kw = dict(marker="o", s=60, alpha=lam_alpha[rep])
                    elif rep == "T_ex":
                        kw = dict(marker="o", s=55, facecolors="none", edgecolors=color, zorder=10)
                    elif rep.startswith("original"):
                        kw = dict(marker="*", s=100, zorder=10)
                    else:
                        kw = dict(marker="D", s=70, zorder=10)
                    if rep != "T_ex":
                        kw["color"] = color
                    ax.scatter(x.loc[rep, "mean"], y.loc[rep, "mean"], **kw)
                    ax.errorbar(x.loc[rep, "mean"], y.loc[rep, "mean"], xerr=x.loc[rep, "std"],
                                yerr=y.loc[rep, "std"], fmt="none", ecolor=bar_color, elinewidth=0.9,
                                capsize=2, capthick=0.9, zorder=20)
        for ax in (a1, a2):
            ax.spines[["top", "right"]].set_visible(False)
        a1.set_xlim(*xl); a2.set_xlim(*xr)
        a1.set_xticks([round((xl[0] + xl[1]) / 2, 2)])
        a2.spines["left"].set_visible(False)
        a2.tick_params(axis="y", left=False, labelleft=False)
        a1.axvline(xl[1] - 0.001, color="gray", ls="--", lw=1)
        a2.axvline(xr[0] + 0.001, color="gray", ls="--", lw=1)
        d = 0.02
        for ax, x0 in ((a1, 1.0), (a2, 0.0)):
            w = d * (a2.get_position().width / ax.get_position().width) if ax is a1 else d
            ax.plot((x0 - w, x0 + w), (-d, d), transform=ax.transAxes, color="k", clip_on=False, lw=1)
        pos1, pos2 = a1.get_position(), a2.get_position()
        fig.text((pos1.x0 + pos2.x1) / 2, pos1.y1 + 0.03, title, ha="center", fontsize=12)
        if k == 0:
            a1.set_ylabel("Factor independence: " + r"$\|\mathrm{corr}(Z) - I\|_F^{1/2}$")
        else:
            a1.tick_params(axis="y", labelleft=False)
    fig.supxlabel("Alignment with covariates: " + r"avg $|\mathrm{corr}(z_p, y_p)|$ over $p$", fontsize=10, y=0.0)

    # legend below the panels in 4 columns: models | standard methods | transformations (2 columns)
    header = lambda text: Line2D([], [], linestyle="", label=text)
    blank = lambda: Line2D([], [], linestyle="", label=" ")
    col_models = [header("Models")] + [
        Line2D([0], [0], marker="s", linestyle="", color=EMBEDDING_COLORS[m], markersize=9, label=m) for m in models]
    col_standard = [header("Standard methods"),
                    Line2D([0], [0], marker="*", linestyle="", color="gray", markersize=12,
                           label="Coordinates with max corr"),
                    Line2D([0], [0], marker="D", linestyle="", color="gray", markersize=9,
                           label="Procrustes orthogonal rotation")]
    trans = [Line2D([0], [0], marker="o", linestyle="", color="gray", alpha=lam_alpha[r], markersize=8,
                    label=rf"$T_\lambda (\lambda={l:.2f})$") for r, l in zip(lam_reps, lams)]
    if "T_ex" in reps:
        trans += [Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none", markeredgecolor="gray",
                         markersize=8, label=r"$T_{ex}$")]
    half = (len(trans) + 1) // 2
    cols = [col_models, col_standard, [header("Transformations")] + trans[:half], [blank()] + trans[half:]]
    n_rows = max(len(c) for c in cols)
    handles = [h for c in cols for h in c + [blank() for _ in range(n_rows - len(c))]]  # filled column-wise
    leg = fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.04), frameon=False,
                     handlelength=1.0, handletextpad=0.6, labelspacing=0.6, columnspacing=2.5)
    for text, h in zip(leg.get_texts(), leg.legend_handles):
        if text.get_text() in {"Models", "Standard methods", "Transformations"}:
            text.set_weight("bold")
        if text.get_text() in {"Models", "Standard methods", "Transformations", " "}:
            h.set_visible(False)
    return fig


def plot_generated_classification(cont, a="tabby", b="Egyptian_cat", figsize=(9, 3.6)):
    """Generated latents of classes a and b (contingency_tables[_seeds].csv) classified by
    the classifiers trained on the original latents, as a function of lambda. Left: share
    classified correctly, (a->a + b->b) / (n_a + n_b); right: share mixed up between the two,
    (a->b + b->a) / (n_a + n_b). Fig. 3. One line per model (EMBEDDING_COLORS); with several seeds,
    mean +- 1 sd over seeds."""
    d = cont[(cont.split == "generated (test)") & cont["true"].isin([a, b])]
    key = ["model", "seed", "lambda"]
    n = d.groupby(key)["count"].sum()
    correct = d[d["true"] == d["pred"]].groupby(key)["count"].sum() / n
    mixed = d[d["pred"].isin([a, b]) & (d["true"] != d["pred"])].groupby(key)["count"].sum() / n
    panels = ((correct, "Recall between the two cats"), (mixed, "Confusion of the two cats"))

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True)
    for ax, (share, title) in zip(axes, panels):
        for k, (model, color) in enumerate(EMBEDDING_COLORS.items()):
            if model not in share.index.get_level_values("model"):
                continue
            s = share.loc[model].groupby("lambda").agg(["mean", "std"]).fillna(0)
            ax.errorbar(s.index + 0.012 * (k - 1), s["mean"], yerr=s["std"], color=color, marker="o", ms=5, lw=1.5,
                        capsize=3, label=model)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(r"$\lambda$")
        ax.set_xticks(sorted(d["lambda"].unique()))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"Share of the {int(n.iloc[0])} generated cat latents")
    axes[1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


S7_TITLES = {"original coords (max corr)": "Coordinates with max corr",
             "Procrustes rotation": "Procrustes orthogonal rotation",
             "T_ex": r"$T_{ex}$", "T_0": r"$T_0$", "T_1": r"$T_1$"}


def plot_embedding_correlations(df, model, figsize=(25, 10)):
    """Fig. S9: corr(Y, Z) (top) and corr(Z) (bottom) per representation for one model
    (posthoc_correlations.csv)."""
    d = df[df.model == model]
    reps = list(S7_TITLES)

    def mat(rep, m):
        s = d[(d.representation == rep) & (d.matrix == m)]
        return s.pivot(index="row", columns="col", values="value").values

    yz = [mat(r, "corr_YZ") for r in reps]
    zz = [mat(r, "corr_Z") for r in reps]
    names = d[(d.matrix == "corr_YZ") & (d.col == 0) & (d.representation == reps[0])].sort_values("row")["class"].tolist()
    lo_yz, hi_yz = min(m.min() for m in yz), max(m.max() for m in yz)
    lo_z = min(m.min() for m in zz)

    fig, axes = plt.subplots(2, len(reps), figsize=figsize, sharey="row", sharex=True)
    for i, rep in enumerate(reps):
        sns.heatmap(yz[i], yticklabels=names, cmap="coolwarm", center=0, vmin=lo_yz, vmax=hi_yz, ax=axes[0, i], cbar=False)
        axes[0, i].set_title(S7_TITLES[rep], fontsize=18)
        sns.heatmap(zz[i], cmap="coolwarm", center=0, vmin=lo_z, vmax=1, ax=axes[1, i], cbar=False)
        axes[1, i].set_xlabel("Latent dimensions", fontsize=16)
        axes[1, i].tick_params(axis="x", rotation=0)
        axes[1, i].tick_params(axis="y", rotation=0)
    axes[0, 0].set_ylabel("Classes", fontsize=16)
    axes[1, 0].set_ylabel("Latent dimensions", fontsize=16)
    plt.tight_layout(rect=[0, 0, 0.92, 1])
    fig.colorbar(axes[0, -1].collections[0], cax=fig.add_axes([0.935, 0.58, 0.008, 0.22]))
    fig.colorbar(axes[1, -1].collections[0], cax=fig.add_axes([0.935, 0.16, 0.008, 0.22]))
    return fig


# =============================================================================
# Fig. S19: runtime
# =============================================================================

def plot_runtime(runtime, figsize=(10, 5.8)):
    """Fig. S19: mean runtime per method (log scale), from runtime.csv (columns method, time_s).

    As in the manuscript:
        iFA + T_lambda   = iFA (no T) + mean time of one T_lambda
        iFA 5 x T_lambda = iFA (no T) + total time of the five T_lambda
        SOFA             = SOFA with scaling factor 1.0
        SOFA 5 x sf      = 5/6 of the summed mean times of the SOFA_sf* runs
    """
    t = runtime.groupby("method").time_s.mean().dropna().to_dict()
    display = {"regression": "Y as factors", "PLS": "PLS", "PCA": "PCA", "MOFA": "MOFA",
               "SPCA_Bair": "SPCA (Bair)", "SPCA_Barshan": "SPCA (Barshan)", "iVAE": "iVAE",
               "ours_no_t": "iFA (no T)", "SOFA_sf1.0": "SOFA"}
    rows = [(label, t[m]) for m, label in display.items() if m in t]
    lam = [v for k, v in t.items() if k.startswith("ours_lam")]
    sofa = [v for k, v in t.items() if k.startswith("SOFA_sf")]
    if "ours_no_t" in t and lam:
        rows += [(r"iFA $+\ T_\lambda$", t["ours_no_t"] + np.mean(lam)),
                 (r"iFA $ \ 5{\times}T_\lambda$", t["ours_no_t"] + np.sum(lam))]
    if sofa:
        rows.append((r"SOFA $\ 5{\times}sf$", np.sum(sofa) * 5.0 / 6.0))
    rows.sort(key=lambda r: r[1])
    labels, times = zip(*rows)

    with sns.axes_style("whitegrid"), sns.plotting_context("talk"):
        fig, ax = plt.subplots(figsize=figsize)
        ours = ["iFA" in l for l in labels]
        bars = ax.bar(labels, times, color=["#d9534f" if o else "#bdbdbd" for o in ours],
                      edgecolor=["#7f1d1d" if o else "#5e5e5e" for o in ours], linewidth=0.8)
        ax.set_yscale("log")
        ax.set_ylabel("Time [s, log scale]")
        ax.set_xlabel("")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor", fontsize=11)
        for p, v in zip(bars, times):
            ax.annotate(f"{v:.3g}" if v >= 0.01 else f"{v:.1e}", (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
        ax.grid(axis="y", which="both", alpha=0.3)
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)
        plt.tight_layout()
    return fig


# =============================================================================
# Fig. S18: consistency of iFA (no T) as N grows
# =============================================================================

def plot_beta_recovery(cons, figsize=(6, 5), title=r"Recovery of $\beta_p$", xlabel=r"$N$"):
    """Fig. S18A: estimated beta_p along N (mean +- sd band over replicates, replicate dots),
    true beta_p dashed. `cons`: rows of consistency.csv for one scenario."""
    fig, ax = plt.subplots(figsize=figsize)
    cmap = plt.get_cmap("tab10")
    for p, g in cons.groupby("factor"):
        color = cmap((p - 1) % 10)
        s = g.groupby("N").estimated_beta.agg(["mean"])
        sd = g.groupby("N").estimated_beta.std(ddof=0)            # np.std, as in the original figure
        x = s.index.values.astype(float)
        ax.plot(x, s["mean"], color=color, marker="o", linewidth=2, markersize=6, zorder=3,
                label=rf"$\hat\beta_{{{p}}}$ (mean)")
        ax.fill_between(x, s["mean"] - sd, s["mean"] + sd, color=color, alpha=0.15, zorder=1)
        ax.scatter(g.N, g.estimated_beta, color=color, alpha=0.22, s=18, zorder=2)
        ax.axhline(g.true_beta.iloc[0], color=color, linestyle="--", linewidth=1.0, alpha=0.55, zorder=1)
    ax.plot([], [], color="gray", linestyle="--", alpha=0.7, label=r"$\beta_p^*$ (true)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\beta_p$ and $\hat\beta_p$")
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8, ncol=2, framealpha=0.9)
    plt.tight_layout()
    return fig


CONSISTENCY_METRICS = {
    "mse_beta": dict(ylabel=r"avg MSE$\hat\beta_p$ over $p$", title=r"Averaged estimation error of $\beta_p$",
                     color="#d62728"),
    "cosine_sim": dict(ylabel=r"$avg |\cos(\hat z_p, z_p^*)|$ over $p$", title="Latent factor recovery",
                       color="#1b7837"),
}


def plot_consistency_metric(cons, metric, figsize=(6, 5), xlabel=r"$N$"):
    """Fig. S18B (metric='mse_beta') and S18C (metric='cosine_sim'): the per-replicate
    average over p along N, mean +- sd band and replicate dots."""
    st = CONSISTENCY_METRICS[metric]
    per_rep = cons.groupby(["N", "rep"])[metric].mean().reset_index()
    s = per_rep.groupby("N")[metric]
    mean, sd = s.mean(), s.std(ddof=0)
    x = mean.index.values.astype(float)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(per_rep.N, per_rep[metric], color=st["color"], alpha=0.25, s=24, zorder=2)
    ax.plot(x, mean, color=st["color"], linewidth=2, marker="o", markersize=7, zorder=3)
    ax.fill_between(x, mean - sd, mean + sd, color=st["color"], alpha=0.18, zorder=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(st["ylabel"])
    ax.set_title(st["title"])
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig
