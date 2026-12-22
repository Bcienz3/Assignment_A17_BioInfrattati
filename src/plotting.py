"""Publication-quality figures for Assignment A17 (Geometry of bacterial compartments)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats

from .data_loader import CLASS_ORDER, CONTINUOUS_FEATURE_NAMES, FEATURE_NAMES

# Clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Colorblind-safe Okabe-Ito inspired palette for the 8 E. coli classes
CLASS_COLORS = {
    "cp": "#0072B2",   # blue
    "im": "#D55E00",   # vermilion
    "pp": "#009E73",   # bluish green
    "imU": "#E69F00",  # orange
    "om": "#CC79A7",   # reddish purple
    "omL": "#56B4E9",  # sky blue
    "imL": "#000000",  # black
    "imS": "#7F7F7F",  # neutral gray
}

CLASS_MARKERS = {
    "cp": "o",
    "im": "s",
    "pp": "^",
    "imU": "D",
    "om": "v",
    "omL": "P",
    "imL": "X",
    "imS": "*",
}


def _draw_cov_ellipse(ax, x: np.ndarray, y: np.ndarray, color: str, n_std: float = 1.5) -> None:
    """Draw a covariance confidence ellipse (n_std) for visual reference."""
    if len(x) < 5:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 1e-12))
    ell = Ellipse(
        xy=(float(x.mean()), float(y.mean())),
        width=width,
        height=height,
        angle=theta,
        edgecolor=color,
        facecolor=color,
        alpha=0.10,
        lw=1.2,
        ls="--",
    )
    ax.add_patch(ell)


def plot_fig1_eda_overview(class_rows: list[dict], X: np.ndarray, out_path: Path) -> None:
    """Fig 1: Class imbalance (proteins vs intra-class pair share) & descriptor correlation matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), gridspec_kw={"width_ratios": [1.18, 1.0]})

    classes = [r["class"] for r in class_rows]
    pct_prot = [r["pct_proteins"] for r in class_rows]
    pct_pair = [r["pct_of_intra_pairs"] for r in class_rows]
    n_prot = [r["n_proteins"] for r in class_rows]
    y_pos = np.arange(len(classes))
    h = 0.36

    bars1 = ax1.barh(y_pos - h / 2, pct_prot, height=h, color="#4C78A8", label="% proteine (N = 336)")
    bars2 = ax1.barh(y_pos + h / 2, pct_pair, height=h, color="#E45756", label="% coppie intra-classe (15.202)")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{c} (n={n})" for c, n in zip(classes, n_prot)])
    ax1.invert_yaxis()
    ax1.set_xlabel("Quota percentuale (%)")
    ax1.set_title("A. Sbilanciamento: proteine vs coppie intra-classe")
    ax1.set_xlim(0, 78)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    for b, val in zip(bars1, pct_prot):
        ax1.text(val + 0.9, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.6, color="#264566")
    for b, val in zip(bars2, pct_pair):
        ax1.text(val + 0.9, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.6, color="#8F1D1C")

    # Panel B: Pearson correlation heatmap
    corr = np.corrcoef(X, rowvar=False)
    im = ax2.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
    ax2.grid(False)
    ax2.set_xticks(range(len(FEATURE_NAMES)))
    ax2.set_yticks(range(len(FEATURE_NAMES)))
    ax2.set_xticklabels(FEATURE_NAMES, rotation=35, ha="right")
    ax2.set_yticklabels(FEATURE_NAMES)
    ax2.set_title("B. Correlazione di Pearson tra i 7 descrittori")

    for i in range(len(FEATURE_NAMES)):
        for j in range(len(FEATURE_NAMES)):
            val = corr[i, j]
            txt_color = "white" if abs(val) > 0.55 else "black"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.0, color=txt_color)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("r di Pearson", fontsize=8.5)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_pca_compartments(
    pca_all: dict,
    pca_cont: dict,
    y: np.ndarray,
    ids: np.ndarray,
    out_path: Path,
) -> None:
    """Fig 2: Unsupervised PCA (7 std descriptors vs 5 continuous descriptors + scree plot)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1.18, 1.18, 0.85]})
    ax1, ax2, ax3 = axes

    scores7 = pca_all["scores"]
    ev7 = pca_all["explained_ratio"] * 100.0
    scores5 = pca_cont["scores"]
    ev5 = pca_cont["explained_ratio"] * 100.0
    load5 = pca_cont["loadings"]

    # Panel A: PCA on 7 std features (zoomed to bulk with explicit callout to NLPA_ECOLI)
    nlpa_idx = int(np.where(ids == "NLPA_ECOLI")[0][0])
    nlpa_x, nlpa_y = float(scores7[nlpa_idx, 0]), float(scores7[nlpa_idx, 1])

    for cls in CLASS_ORDER:
        m = y == cls
        sz = 26 if cls in ("cp", "im", "pp", "imU", "om") else 62
        alpha = 0.72 if cls in ("cp", "im", "pp", "imU", "om") else 0.95
        ax1.scatter(
            scores7[m, 0], scores7[m, 1],
            s=sz, c=CLASS_COLORS[cls], marker=CLASS_MARKERS[cls],
            alpha=alpha, edgecolors="white", linewidths=0.4,
            label=f"{cls} ({int(m.sum())})", zorder=4 if sz > 40 else 3,
        )
    ax1.annotate(
        f"NLPA_ECOLI (imL)\nchg=1.0 (z=+18.3)\n({nlpa_x:.1f}, {nlpa_y:.1f})",
        xy=(nlpa_x, nlpa_y),
        xytext=(nlpa_x - 2.9, nlpa_y - 2.3),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5D6", ec="#B07D00", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        zorder=6,
    )
    ax1.set_xlabel(f"PC1 ({ev7[0]:.1f}% varianza)")
    ax1.set_ylabel(f"PC2 ({ev7[1]:.1f}% varianza)")
    ax1.set_title("A. PCA sui 7 descrittori standardizzati")

    # Panel B: PCA on 5 continuous features with 1.5-SD ellipses for major classes + loadings biplot
    for cls in CLASS_ORDER:
        m = y == cls
        sz = 26 if cls in ("cp", "im", "pp", "imU", "om") else 60
        alpha = 0.72 if cls in ("cp", "im", "pp", "imU", "om") else 0.95
        ax2.scatter(
            scores5[m, 0], scores5[m, 1],
            s=sz, c=CLASS_COLORS[cls], marker=CLASS_MARKERS[cls],
            alpha=alpha, edgecolors="white", linewidths=0.4,
            zorder=4 if sz > 40 else 3,
        )
        if m.sum() >= 20:
            _draw_cov_ellipse(ax2, scores5[m, 0], scores5[m, 1], CLASS_COLORS[cls], n_std=1.5)

    # Biplot arrows (scaled for visual readability)
    scale = 2.8
    for j, fname in enumerate(CONTINUOUS_FEATURE_NAMES):
        lx, ly = float(load5[0, j] * scale), float(load5[1, j] * scale)
        ax2.annotate(
            "", xy=(lx, ly), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="#222222", lw=1.1, alpha=0.8),
            zorder=5,
        )
        offset_x = 0.12 if lx >= 0 else -0.45
        offset_y = 0.10 if ly >= 0 else -0.18
        ax2.text(lx + offset_x, ly + offset_y, fname, fontsize=8.0, fontweight="bold", color="#111111", zorder=6)

    ax2.set_xlabel(f"PC1 ({ev5[0]:.1f}% varianza)")
    ax2.set_ylabel(f"PC2 ({ev5[1]:.1f}% varianza)")
    ax2.set_title("B. PCA sui 5 descrittori continui (biplot)")

    # Panel C: Cumulative explained variance scree plot
    k7 = np.arange(1, len(ev7) + 1)
    k5 = np.arange(1, len(ev5) + 1)
    ax3.plot(k7, np.cumsum(ev7), "o-", color="#0072B2", lw=1.8, ms=5, label="7 descrittori (tutti)")
    ax3.plot(k5, np.cumsum(ev5), "s--", color="#D55E00", lw=1.8, ms=5, label="5 continui (no lip/chg)")
    ax3.axhline(80, color="#666666", ls=":", lw=1.0)
    ax3.text(5.2, 81.5, "80%", fontsize=7.8, color="#555555")
    ax3.set_xticks(k7)
    ax3.set_ylim(20, 105)
    ax3.set_xlabel("Numero di componenti principali")
    ax3.set_ylabel("Varianza spiegata cumulativa (%)")
    ax3.set_title("C. Varianza spiegata")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.9)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=8,
        bbox_to_anchor=(0.5, -0.06), frameon=True, framealpha=0.95,
        columnspacing=1.0, handletextpad=0.35,
    )
    fig.tight_layout(w_pad=1.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_distance_distributions(pw_summary: dict, out_path: Path) -> None:
    """Fig 3: Intra-class vs inter-class pairwise Euclidean distance distributions & ECDFs."""
    d_in = pw_summary["d_intra"]
    d_out = pw_summary["d_inter"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel A: Density histogram + KDE (bulk up to 8.5, plus annotation on high-distance tail)
    bins = np.linspace(0, 8.5, 52)
    ax1.hist(d_in, bins=bins, density=True, alpha=0.45, color="#0072B2", edgecolor="none",
             label=f"Intra-classe (n = {len(d_in):,})")
    ax1.hist(d_out, bins=bins, density=True, alpha=0.40, color="#D55E00", edgecolor="none",
             label=f"Inter-classe (n = {len(d_out):,})")

    x_grid = np.linspace(0, 8.5, 400)
    kde_in = stats.gaussian_kde(d_in[d_in <= 8.5])
    kde_out = stats.gaussian_kde(d_out[d_out <= 8.5])
    ax1.plot(x_grid, kde_in(x_grid), color="#004C77", lw=2.0)
    ax1.plot(x_grid, kde_out(x_grid), color="#993F00", lw=2.0)

    ax1.axvline(pw_summary["intra_mean"], color="#004C77", ls="--", lw=1.4,
                label=f"Media intra = {pw_summary['intra_mean']:.2f}")
    ax1.axvline(pw_summary["inter_mean"], color="#993F00", ls="--", lw=1.4,
                label=f"Media inter = {pw_summary['inter_mean']:.2f}")

    n_tail_in = int(np.sum(d_in > 8.5))
    n_tail_out = int(np.sum(d_out > 8.5))
    info_txt = (
        f"Δ media = {pw_summary['delta_mean']:.2f}\n"
        f"Δ mediana = {pw_summary['delta_median']:.2f}\n"
        f"Rapporto = {pw_summary['ratio_mean']:.2f}\n"
        f"P(d_inter > d_intra) = {pw_summary['prob_inter_gt_intra']:.3f}\n"
        f"Coda d > 8.5: {n_tail_in} intra, {n_tail_out} inter"
    )
    ax1.text(
        0.97, 0.56, info_txt, transform=ax1.transAxes,
        ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#BBBBBB", alpha=0.92),
    )
    ax1.set_xlim(0, 8.5)
    ax1.set_xlabel("Distanza euclidea nello spazio standardizzato (7 descrittori)")
    ax1.set_ylabel("Densità")
    ax1.set_title("A. Distribuzione delle distanze (intervallo 0–8,5)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Full ECDF (with log-like or broken focus up to 20 showing the NLPA_ECOLI step!)
    xs_in = np.sort(d_in)
    ys_in = np.arange(1, len(xs_in) + 1) / len(xs_in)
    xs_out = np.sort(d_out)
    ys_out = np.arange(1, len(xs_out) + 1) / len(xs_out)

    # Subsample evenly for light crisp plotting while keeping tail exact
    idx_in = np.unique(np.concatenate([np.linspace(0, len(xs_in) - 1, 1200, dtype=int), [len(xs_in) - 1]]))
    idx_out = np.unique(np.concatenate([np.linspace(0, len(xs_out) - 1, 1200, dtype=int), [len(xs_out) - 1]]))

    ax2.plot(xs_in[idx_in], ys_in[idx_in], color="#0072B2", lw=2.0, label="ECDF intra-classe")
    ax2.plot(xs_out[idx_out], ys_out[idx_out], color="#D55E00", lw=2.0, label="ECDF inter-classe")
    ax2.axhline(0.5, color="#666666", ls=":", lw=1.0)
    ax2.annotate(
        f"Mediane:\nintra = {pw_summary['intra_median']:.2f}\ninter = {pw_summary['inter_median']:.2f}",
        xy=(pw_summary["intra_median"], 0.5),
        xytext=(4.4, 0.34),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
    )
    ax2.set_xlim(0, 8.5)
    ax2.set_ylim(0, 1.02)
    ax2.set_xlabel("Distanza euclidea nello spazio standardizzato")
    ax2.set_ylabel("Probabilità cumulata F(d)")
    ax2.set_title("B. Funzioni di ripartizione empiriche (ECDF)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_permutation_test(perm_res: dict, out_path: Path) -> None:
    """Fig 4: Protein-level permutation null distributions (micro & class-balanced macro)."""
    nulls = perm_res["null_distributions"]
    g = perm_res["global"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    panels = [
        (
            ax1,
            nulls["delta_mean_micro"],
            g["delta_mean_micro"],
            "Δ globale micro-mediata (d̄_inter − d̄_intra)",
            "A. Test di permutazione globale (micro, B = 10.000)",
        ),
        (
            ax2,
            nulls["delta_macro_major5"],
            g["delta_macro_major5"],
            "Δ macro-mediata sulle 5 classi principali (n ≥ 20)",
            "B. Test bilanciato per classe (macro, 5 classi)",
        ),
    ]

    for ax, null_arr, stat, xlabel, title in panels:
        obs = stat["observed"]
        ci_lo, ci_hi = stat["null_ci95_low"], stat["null_ci95_high"]
        ax.hist(null_arr, bins=48, density=True, color="#7A9BB8", alpha=0.82, edgecolor="white", lw=0.4,
                label="Distribuzione nulla (H₀)")
        ax.axvspan(ci_lo, ci_hi, color="#B0C4DE", alpha=0.35, label=f"IC 95% nullo [{ci_lo:.2f}, {ci_hi:.2f}]")
        ax.axvline(obs, color="#C0292B", lw=2.2, ls="-", label=f"Osservato = {obs:.3f}")
        ax.axvline(0.0, color="#333333", lw=1.0, ls=":")

        txt = (
            f"Media nulla = {stat['null_mean']:.4f}\n"
            f"SD nulla = {stat['null_sd']:.4f}\n"
            f"Max nullo = {stat['null_max']:.3f}\n"
            f"z vs H₀ = {stat['z_vs_null']:.1f}\n"
            f"p = {stat['p_value']:.4g}"
        )
        ax.text(
            0.52, 0.72, txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#BBBBBB", alpha=0.94),
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Densità")
        ax.set_title(title)
        ax.set_xlim(min(null_arr.min() - 0.15, -0.5), obs + 0.35)
        ax.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_compartment_geometry(
    per_class: list[dict],
    comp_classes: list[str],
    comp_mean_mat: np.ndarray,
    out_path: Path,
) -> None:
    """Fig 5: Per-class separation (delta vs null CI) & 8x8 inter-compartment mean distance heatmap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.08, 1.05]})

    y_pos = np.arange(len(per_class))
    labels = [f"{r['class']} (n={r['n_proteins']})" for r in per_class]
    obs_vals = [r["delta_mean"] for r in per_class]
    ci_los = [r["null_ci95_low"] for r in per_class]
    ci_his = [r["null_ci95_high"] for r in per_class]
    q_vals = [r["q_value_bh"] for r in per_class]

    # Plot 95% null intervals as horizontal gray bars
    for i, (lo, hi) in enumerate(zip(ci_los, ci_his)):
        ax1.plot([lo, hi], [i, i], color="#999999", lw=5.5, solid_capstyle="round", alpha=0.65,
                 label="IC 95% nullo" if i == 0 else None)

    ax1.axvline(0.0, color="#333333", ls="--", lw=1.0)
    for i, (r, obs, q) in enumerate(zip(per_class, obs_vals, q_vals)):
        col = "#0072B2" if (obs > 0 and q < 0.05) else ("#D55E00" if obs < 0 else "#666666")
        ax1.scatter([obs], [i], s=68, color=col, zorder=5, edgecolors="white", lw=0.6)
        q_str = "q<0.001" if q < 0.001 else f"q={q:.3f}"
        if obs >= 0:
            ax1.text(max(obs, ci_his[i]) + 0.25, i, f"{obs:+.2f} ({q_str})", va="center", ha="left", fontsize=7.7)
        else:
            ax1.text(obs + 0.25, i - 0.28, f"{obs:+.2f} ({q_str}, outlier chg)", va="bottom", ha="left", fontsize=7.6, color="#B22222")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(-6.8, 7.6)
    ax1.set_xlabel("Δ_c = d̄_inter,c − d̄_intra,c (spazio 7D standardizzato)")
    ax1.set_title("A. Coesione geometrica per compartimento")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: 8x8 inter-compartment mean distance heatmap (clipped colormap at 7.5 so bulk structure is clear)
    im = ax2.imshow(np.minimum(comp_mean_mat, 7.5), cmap="YlGnBu", vmin=1.3, vmax=7.5, aspect="equal")
    ax2.grid(False)
    ax2.set_xticks(range(len(comp_classes)))
    ax2.set_yticks(range(len(comp_classes)))
    ax2.set_xticklabels(comp_classes, rotation=35, ha="right")
    ax2.set_yticklabels(comp_classes)
    ax2.set_title("B. Distanza media tra compartimenti (diagonale = intra)")

    for i in range(len(comp_classes)):
        for j in range(len(comp_classes)):
            val = comp_mean_mat[i, j]
            txt_col = "white" if min(val, 7.5) > 4.8 else "black"
            fw = "bold" if i == j else "normal"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.7, color=txt_col, fontweight=fw)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Distanza euclidea media (scala satura a 7,5)", fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig6_sensitivity_and_dependence(
    sens_rows: list[dict],
    dep_sim: dict,
    out_path: Path,
) -> None:
    """Fig 6: Metric/feature sensitivity & empirical Type I error inflation under pairwise dependence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # Panel A: Sensitivity across metrics & representations (ANOSIM R and PERMANOVA R2)
    short_labels = [
        "Euclidea\n(7 std, princ.)",
        "Manhattan L1\n(7 std)",
        "Coseno\n(7 std)",
        "Euclidea\n(5 continui std)",
        "Euclidea\n(7 grezzi)",
    ]
    anosim_vals = [r["anosim_R"] for r in sens_rows]
    r2_vals = [r["permanova_R2"] for r in sens_rows]
    red_vals = [1.0 - r["ratio_intra_inter"] for r in sens_rows]
    x = np.arange(len(short_labels))
    w = 0.25

    b1 = ax1.bar(x - w, anosim_vals, width=w, color="#0072B2", label="ANOSIM R (= δ Cliff)")
    b2 = ax1.bar(x, r2_vals, width=w, color="#009E73", label="PERMANOVA R²")
    b3 = ax1.bar(x + w, red_vals, width=w, color="#E69F00", label="1 − (d̄_intra / d̄_inter)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.8)
    ax1.set_ylim(0, 1.04)
    ax1.set_ylabel("Indice di separazione (tutti p < 10⁻³)")
    ax1.set_title("A. Robustezza rispetto a metrica e rappresentazione")
    ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.3, columnspacing=0.8)

    # Panel B: Empirical Type I error at alpha=0.05 under H0 (R = 2,000 random protein labelings)
    methods = [
        "Welch t-test\nnaïve (coppie)",
        "Mann-Whitney U\nnaïve (coppie)",
        "Permutazione\nproteine (valido)",
    ]
    fpr_two = [
        dep_sim["type1_welch_two_05"] * 100.0,
        dep_sim["type1_mw_two_05"] * 100.0,
        dep_sim["type1_perm_two_05"] * 100.0,
    ]
    fpr_one = [
        dep_sim["type1_welch_one_05"] * 100.0,
        dep_sim["type1_mw_one_05"] * 100.0,
        dep_sim["type1_perm_one_05"] * 100.0,
    ]
    xm = np.arange(len(methods))
    wm = 0.34
    mb1 = ax2.bar(xm - wm / 2, fpr_two, width=wm, color="#D55E00", label="Test bilaterale (α = 5%)")
    mb2 = ax2.bar(xm + wm / 2, fpr_one, width=wm, color="#CC79A7", label="Test unilaterale (α = 5%)")
    ax2.axhline(5.0, color="#111111", ls="--", lw=1.2, label="Livello nominale α = 5%")

    for bars in (mb1, mb2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.text(
        0.97, 0.62,
        f"Sotto H₀ (R = {dep_sim['n_sim']:,}):\n"
        f"SD reale(Δ) / SE naïve = {dep_sim['se_underestimation_ratio']:.2f}×\n"
        f"Inflazione varianza = {dep_sim['variance_inflation_factor']:.1f}×",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF5F5", ec="#D55E00", alpha=0.94),
    )
    ax2.set_xticks(xm)
    ax2.set_xticklabels(methods, fontsize=8.2)
    ax2.set_ylim(0, max(max(fpr_two), max(fpr_one)) + 16)
    ax2.set_ylabel("Tasso empirico di falsi positivi sotto H₀ (%)")
    ax2.set_title("B. Effetto della dipendenza tra coppie (errore di I tipo)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.7)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
