"""Master reproducible pipeline for Assignment A17: Geometry of bacterial compartments (Ecoli).

Usage:
    python -m src.run_all
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from .data_loader import (
    CONTINUOUS_FEATURE_INDICES,
    FEATURE_NAMES,
    build_class_table,
    build_feature_table,
    compute_quality_checks,
    load_ecoli,
    save_csv,
)
from .geometry_analysis import (
    compute_distance_matrix,
    compute_inter_compartment_matrix,
    compute_pairwise_summary,
    run_pca,
    run_permutation_tests,
    run_sensitivity_suite,
    simulate_pairwise_dependence_type1,
    standardize,
)
from .plotting import (
    plot_fig1_eda_overview,
    plot_fig2_pca_compartments,
    plot_fig3_distance_distributions,
    plot_fig4_permutation_test,
    plot_fig5_compartment_geometry,
    plot_fig6_sensitivity_and_dependence,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "ecoli.data"
RESULTS_DIR = PROJECT_ROOT / "results"

PRIMARY_SEED = 42
N_PERM_PRIMARY = 10_000
N_PERM_SENSITIVITY = 5_000
N_SIM_DEPENDENCE = 2_000
DEPENDENCE_SEED = 123


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading and validating Ecoli dataset...")
    ds = load_ecoli(DATA_PATH)
    qc = compute_quality_checks(ds)
    class_rows = build_class_table(ds)
    feature_rows = build_feature_table(ds)
    save_csv(class_rows, RESULTS_DIR / "table1_dataset_classes.csv")
    save_csv(feature_rows, RESULTS_DIR / "table2_feature_stats.csv")

    print("2. Standardizing descriptors (IDs and labels excluded) and running PCA...")
    Z_all = standardize(ds.X)
    Z_cont = standardize(ds.X[:, list(CONTINUOUS_FEATURE_INDICES)])
    pca_all = run_pca(Z_all)
    pca_cont = run_pca(Z_cont)

    pca_rows = []
    for k in range(len(FEATURE_NAMES)):
        row = {
            "component": f"PC{k + 1}",
            "eigenvalue": round(float(pca_all["eigenvalues"][k]), 4),
            "explained_var_pct": round(float(pca_all["explained_ratio"][k] * 100.0), 2),
            "cumulative_var_pct": round(float(pca_all["cumulative_ratio"][k] * 100.0), 2),
        }
        for j, fname in enumerate(FEATURE_NAMES):
            row[f"loading_{fname}"] = round(float(pca_all["loadings"][k, j]), 4)
        pca_rows.append(row)
    save_csv(pca_rows, RESULTS_DIR / "table3_pca_summary.csv")

    print("3. Computing pairwise Euclidean distances and running permutation tests (B = 10,000)...")
    D_primary = compute_distance_matrix(Z_all, metric="euclidean")
    pw_summary = compute_pairwise_summary(D_primary, ds.y)
    perm_res = run_permutation_tests(
        D_primary, ds.y, n_perm=N_PERM_PRIMARY, seed=PRIMARY_SEED, compute_median_perm=True
    )

    global_rows = []
    label_map = {
        "delta_mean_micro": "Delta media globale (micro)",
        "delta_median_micro": "Delta mediana globale (micro)",
        "delta_macro_all8": "Delta macro (tutte 8 classi)",
        "delta_macro_major5": "Delta macro (5 classi principali, n>=20)",
        "anosim_R": "ANOSIM R",
        "permanova_F": "PERMANOVA pseudo-F",
    }
    for key, label in label_map.items():
        s = perm_res["global"][key]
        global_rows.append({
            "statistic": key,
            "label": label,
            "observed": round(s["observed"], 4),
            "null_mean": round(s["null_mean"], 4),
            "null_sd": round(s["null_sd"], 4),
            "null_ci95_low": round(s["null_ci95_low"], 4),
            "null_ci95_high": round(s["null_ci95_high"], 4),
            "null_max": round(s["null_max"], 4),
            "z_vs_null": round(s["z_vs_null"], 2),
            "n_exceedances": s["n_exceedances"],
            "p_value": s["p_value"],
        })
    save_csv(global_rows, RESULTS_DIR / "table4_global_permutation.csv")

    per_class_csv = []
    for r in perm_res["per_class"]:
        per_class_csv.append({
            "class": r["class"],
            "n_proteins": r["n_proteins"],
            "n_intra_pairs": r["n_intra_pairs"],
            "n_inter_pairs": r["n_inter_pairs"],
            "intra_mean": round(r["intra_mean"], 4),
            "intra_median": round(r["intra_median"], 4),
            "inter_mean": round(r["inter_mean"], 4),
            "inter_median": round(r["inter_median"], 4),
            "delta_mean": round(r["delta_mean"], 4),
            "ratio_mean": round(r["ratio_mean"], 4),
            "null_ci95_low": round(r["null_ci95_low"], 4),
            "null_ci95_high": round(r["null_ci95_high"], 4),
            "z_vs_null": round(r["z_vs_null"], 2),
            "p_value": r["p_value"],
            "q_value_bh": round(r["q_value_bh"], 6),
        })
    save_csv(per_class_csv, RESULTS_DIR / "table5_per_class_permutation.csv")

    print("4. Computing 8x8 inter-compartment distance matrix...")
    comp_classes, comp_mean_mat, comp_med_mat = compute_inter_compartment_matrix(D_primary, ds.y)
    mat_rows = []
    for i, c1 in enumerate(comp_classes):
        row = {"class": c1}
        for j, c2 in enumerate(comp_classes):
            row[c2] = round(float(comp_mean_mat[i, j]), 4)
        mat_rows.append(row)
    save_csv(mat_rows, RESULTS_DIR / "table6_inter_compartment_distances.csv")

    print("5. Running sensitivity suite (metrics & feature representations)...")
    sens_rows = run_sensitivity_suite(ds, n_perm=N_PERM_SENSITIVITY, seed=PRIMARY_SEED)
    save_csv(sens_rows, RESULTS_DIR / "table7_sensitivity_metrics.csv")

    print("6. Running pairwise-dependence Type I error simulation under H0 (R = 2,000)...")
    dep_sim = simulate_pairwise_dependence_type1(
        D_primary, ds.y,
        null_perm_delta=perm_res["null_distributions"]["delta_mean_micro"],
        n_sim=N_SIM_DEPENDENCE,
        seed=DEPENDENCE_SEED,
    )
    dep_rows = [
        {
            "method": "Naive pair-level Welch t-test",
            "type1_two_sided_05": round(dep_sim["type1_welch_two_05"], 4),
            "type1_two_sided_01": round(dep_sim["type1_welch_two_01"], 4),
            "type1_one_sided_05": round(dep_sim["type1_welch_one_05"], 4),
        },
        {
            "method": "Naive pair-level Mann-Whitney U",
            "type1_two_sided_05": round(dep_sim["type1_mw_two_05"], 4),
            "type1_two_sided_01": round(dep_sim["type1_mw_two_01"], 4),
            "type1_one_sided_05": round(dep_sim["type1_mw_one_05"], 4),
        },
        {
            "method": "Protein-level permutation test (valid)",
            "type1_two_sided_05": round(dep_sim["type1_perm_two_05"], 4),
            "type1_two_sided_01": round(dep_sim["type1_perm_two_01"], 4),
            "type1_one_sided_05": round(dep_sim["type1_perm_one_05"], 4),
        },
    ]
    save_csv(dep_rows, RESULTS_DIR / "table8_dependence_type1_sim.csv")

    # Save machine-readable master JSON summary (excluding large arrays)
    summary_json = {
        "quality_checks": qc,
        "pca_7std_explained_pct": [round(float(x * 100.0), 2) for x in pca_all["explained_ratio"]],
        "pca_5cont_explained_pct": [round(float(x * 100.0), 2) for x in pca_cont["explained_ratio"]],
        "pairwise_primary": {k: v for k, v in pw_summary.items() if k not in ("d_intra", "d_inter")},
        "global_permutation": perm_res["global"],
        "per_class_permutation": perm_res["per_class"],
        "sensitivity": sens_rows,
        "dependence_simulation": {
            k: v for k, v in dep_sim.items()
            if k not in ("p_welch_two", "p_mw_two", "p_perm_two", "sim_deltas")
        },
    }
    with open(RESULTS_DIR / "summary_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary_json, fh, indent=2)

    print("7. Generating publication-quality figures...")
    plot_fig1_eda_overview(class_rows, ds.X, RESULTS_DIR / "fig1_eda_overview.png")
    plot_fig2_pca_compartments(pca_all, pca_cont, ds.y, ds.ids, RESULTS_DIR / "fig2_pca_compartments.png")
    plot_fig3_distance_distributions(pw_summary, RESULTS_DIR / "fig3_distance_distributions.png")
    plot_fig4_permutation_test(perm_res, RESULTS_DIR / "fig4_permutation_test.png")
    plot_fig5_compartment_geometry(perm_res["per_class"], comp_classes, comp_mean_mat, RESULTS_DIR / "fig5_compartment_geometry.png")
    plot_fig6_sensitivity_and_dependence(sens_rows, dep_sim, RESULTS_DIR / "fig6_sensitivity_and_dependence.png")

    elapsed = time.perf_counter() - t0
    print(f"All analyses and figures completed in {elapsed:.2f}s -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
