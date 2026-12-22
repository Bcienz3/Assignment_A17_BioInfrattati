"""Geometric, distance, permutation-test, and methodological validation analyses for Task A17."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy import stats

from .data_loader import (
    CLASS_ORDER,
    CONTINUOUS_FEATURE_INDICES,
    EcoliDataset,
)


def standardize(X: np.ndarray) -> np.ndarray:
    """Z-score standardization (zero mean, unit population standard deviation)."""
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    return (X - mean) / std


def run_pca(Z: np.ndarray) -> dict:
    """Compute PCA via SVD on standardized matrix Z with deterministic sign convention."""
    Z_centered = Z - Z.mean(axis=0)
    U, S, Vt = np.linalg.svd(Z_centered, full_matrices=False)
    # Deterministic sign convention: largest absolute loading per PC is positive
    for k in range(Vt.shape[0]):
        max_idx = int(np.argmax(np.abs(Vt[k])))
        if Vt[k, max_idx] < 0:
            Vt[k] *= -1.0
            U[:, k] *= -1.0

    scores = U * S
    eigenvalues = (S ** 2) / Z.shape[0]
    explained_ratio = (S ** 2) / np.sum(S ** 2)
    cumulative_ratio = np.cumsum(explained_ratio)
    return {
        "scores": scores,
        "loadings": Vt,  # shape (p, p), rows are PCs
        "eigenvalues": eigenvalues,
        "explained_ratio": explained_ratio,
        "cumulative_ratio": cumulative_ratio,
    }


def compute_distance_matrix(X_repr: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Compute symmetric N x N pairwise distance matrix."""
    return squareform(pdist(X_repr, metric=metric))


def _rank_matrix(D: np.ndarray) -> np.ndarray:
    """Return symmetric N x N matrix of average ranks over the M = N(N-1)/2 off-diagonal pairs."""
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    ranks_1d = stats.rankdata(D[iu], method="average")
    R = np.zeros((n, n), dtype=np.float64)
    R[iu] = ranks_1d
    R[(iu[1], iu[0])] = ranks_1d
    return R


def compute_pairwise_summary(D: np.ndarray, y: np.ndarray) -> dict:
    """Summarize intra-class and inter-class pairwise distances."""
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    d_vec = D[iu]
    same = y[iu[0]] == y[iu[1]]
    d_intra = d_vec[same]
    d_inter = d_vec[~same]

    q1_in, med_in, q3_in = np.percentile(d_intra, [25, 50, 75])
    q1_out, med_out, q3_out = np.percentile(d_inter, [25, 50, 75])

    # Overlap metric: P(d_inter <= d_intra) via rank sum (1 - AUROC of distance)
    # Using exact Mann-Whitney U statistic (strictly as a descriptive overlap index, NOT an independent p-value!)
    u_stat, _ = stats.mannwhitneyu(d_inter, d_intra, alternative="greater")
    prob_inter_gt_intra = float(u_stat / (len(d_inter) * len(d_intra)))
    cliffs_delta = 2.0 * prob_inter_gt_intra - 1.0

    return {
        "n_pairs_total": int(len(d_vec)),
        "n_pairs_intra": int(len(d_intra)),
        "n_pairs_inter": int(len(d_inter)),
        "intra_mean": float(d_intra.mean()),
        "intra_sd": float(d_intra.std(ddof=1)),
        "intra_median": float(med_in),
        "intra_q1": float(q1_in),
        "intra_q3": float(q3_in),
        "intra_iqr": float(q3_in - q1_in),
        "inter_mean": float(d_inter.mean()),
        "inter_sd": float(d_inter.std(ddof=1)),
        "inter_median": float(med_out),
        "inter_q1": float(q1_out),
        "inter_q3": float(q3_out),
        "inter_iqr": float(q3_out - q1_out),
        "delta_mean": float(d_inter.mean() - d_intra.mean()),
        "delta_median": float(med_out - med_in),
        "ratio_mean": float(d_intra.mean() / d_inter.mean()),
        "prob_inter_gt_intra": prob_inter_gt_intra,
        "cliffs_delta": float(cliffs_delta),
        "d_intra": d_intra,
        "d_inter": d_inter,
    }


def _fast_median(arr: np.ndarray) -> float:
    """Fast O(n) exact median using np.partition."""
    m = len(arr)
    mid = m // 2
    if m % 2 == 1:
        return float(np.partition(arr, mid)[mid])
    part = np.partition(arr, [mid - 1, mid])
    return 0.5 * float(part[mid - 1] + part[mid])


def _compute_stats_from_indicator(
    D: np.ndarray,
    D2: np.ndarray,
    R_mat: np.ndarray,
    row_sums_D: np.ndarray,
    total_sum_D: float,
    total_sum_D2: float,
    total_sum_R: float,
    G: np.ndarray,
    sizes_arr: np.ndarray,
    pairs_arr: np.ndarray,
    inter_pairs_arr: np.ndarray,
    n_intra_pairs: int,
    n_inter_pairs: int,
    major_mask: np.ndarray,
) -> tuple[float, float, float, float, float, float, np.ndarray]:
    """Vectorized computation of global & per-class statistics via indicator matrix G (N x K)."""
    n, k_classes = G.shape
    total_pairs = n_intra_pairs + n_inter_pairs

    # Diagonal of G^T @ M @ G equals 2 * sum_{i<j in C_c} M_ij for every class c simultaneously
    two_in_D = np.einsum("ij,ij->j", D @ G, G)
    two_in_D2 = np.einsum("ij,ij->j", D2 @ G, G)
    two_in_R = np.einsum("ij,ij->j", R_mat @ G, G)

    s_in_D = 0.5 * two_in_D
    sum_intra_D = float(s_in_D.sum())
    sum_intra_R = 0.5 * float(two_in_R.sum())
    ss_w = float((0.5 * two_in_D2 / sizes_arr).sum())

    intra_means_c = s_in_D / pairs_arr
    class_row_sums = row_sums_D @ G
    inter_means_c = (class_row_sums - two_in_D) / inter_pairs_arr
    per_class_delta = inter_means_c - intra_means_c

    intra_mean = sum_intra_D / n_intra_pairs
    inter_mean = (total_sum_D - sum_intra_D) / n_inter_pairs
    delta_mean = inter_mean - intra_mean

    r_intra = sum_intra_R / n_intra_pairs
    r_inter = (total_sum_R - sum_intra_R) / n_inter_pairs
    anosim_R = (r_inter - r_intra) / (total_pairs / 2.0)

    ss_t = total_sum_D2 / n
    ss_a = ss_t - ss_w
    permanova_F = (ss_a / (k_classes - 1)) / (ss_w / (n - k_classes))
    permanova_R2 = ss_a / ss_t

    delta_macro_all = float(per_class_delta.mean())
    delta_macro_major = float(per_class_delta[major_mask].mean())

    return (
        float(delta_mean),
        delta_macro_all,
        delta_macro_major,
        float(anosim_R),
        float(permanova_F),
        float(permanova_R2),
        per_class_delta,
    )


def run_permutation_tests(
    D: np.ndarray,
    y: np.ndarray,
    n_perm: int = 10_000,
    seed: int = 42,
    compute_median_perm: bool = True,
) -> dict:
    """Run exact protein-level label permutation tests (preserving class sizes & pairwise dependence)."""
    n = D.shape[0]
    classes = [c for c in CLASS_ORDER if np.any(y == c)]
    k_classes = len(classes)

    obs_groups = [np.where(y == c)[0] for c in classes]
    sizes = [len(g) for g in obs_groups]
    sizes_arr = np.asarray(sizes, dtype=np.float64)
    pairs_arr = sizes_arr * (sizes_arr - 1.0) / 2.0
    inter_pairs_arr = sizes_arr * (n - sizes_arr)
    n_intra_pairs = int(pairs_arr.sum())
    n_inter_pairs = n * (n - 1) // 2 - n_intra_pairs
    major_mask = sizes_arr >= 20

    D2 = D ** 2
    R_mat = _rank_matrix(D)
    row_sums_D = D.sum(axis=1)
    total_sum_D = 0.5 * float(row_sums_D.sum())
    total_sum_D2 = 0.5 * float(D2.sum())
    total_sum_R = 0.5 * float(R_mat.sum())

    # Base indicator matrix G_obs (N x K)
    G_obs = np.zeros((n, k_classes), dtype=np.float64)
    y_int_obs = np.empty(n, dtype=np.int16)
    for c_idx, idx in enumerate(obs_groups):
        G_obs[idx, c_idx] = 1.0
        y_int_obs[idx] = c_idx

    (
        obs_delta_mean,
        obs_macro_all,
        obs_macro_major,
        obs_anosim_R,
        obs_perm_F,
        obs_perm_R2,
        obs_per_class_delta,
    ) = _compute_stats_from_indicator(
        D, D2, R_mat, row_sums_D, total_sum_D, total_sum_D2, total_sum_R,
        G_obs, sizes_arr, pairs_arr, inter_pairs_arr, n_intra_pairs, n_inter_pairs, major_mask,
    )

    # Per-class descriptive intra/inter means & medians
    per_class_obs = []
    for c_idx, cls in enumerate(classes):
        idx = obs_groups[c_idx]
        other = np.where(y != cls)[0]
        nc = len(idx)
        d_in_c = D[np.ix_(idx, idx)][np.triu_indices(nc, k=1)]
        d_out_c = D[np.ix_(idx, other)].ravel()
        per_class_obs.append({
            "class": cls,
            "n_proteins": int(nc),
            "n_intra_pairs": int(len(d_in_c)),
            "n_inter_pairs": int(len(d_out_c)),
            "intra_mean": float(d_in_c.mean()),
            "intra_median": float(np.median(d_in_c)),
            "inter_mean": float(d_out_c.mean()),
            "inter_median": float(np.median(d_out_c)),
            "delta_mean": float(obs_per_class_delta[c_idx]),
            "delta_median": float(np.median(d_out_c) - np.median(d_in_c)),
            "ratio_mean": float(d_in_c.mean() / d_out_c.mean()),
        })

    # Precompute upper triangle for median permutation if requested
    iu = np.triu_indices(n, k=1)
    d_vec = D[iu]
    obs_same = y_int_obs[iu[0]] == y_int_obs[iu[1]]
    obs_delta_med = _fast_median(d_vec[~obs_same]) - _fast_median(d_vec[obs_same])

    rng = np.random.default_rng(seed)
    null_delta_mean = np.empty(n_perm, dtype=np.float64)
    null_macro_all = np.empty(n_perm, dtype=np.float64)
    null_macro_major = np.empty(n_perm, dtype=np.float64)
    null_anosim_R = np.empty(n_perm, dtype=np.float64)
    null_perm_F = np.empty(n_perm, dtype=np.float64)
    null_per_class = np.empty((n_perm, k_classes), dtype=np.float64)
    null_delta_med = np.empty(n_perm, dtype=np.float64) if compute_median_perm else None

    for b in range(n_perm):
        perm = rng.permutation(n)
        G_b = G_obs[perm]
        (
            dm,
            ma,
            mm,
            ar,
            pf,
            _,
            pcd,
        ) = _compute_stats_from_indicator(
            D, D2, R_mat, row_sums_D, total_sum_D, total_sum_D2, total_sum_R,
            G_b, sizes_arr, pairs_arr, inter_pairs_arr, n_intra_pairs, n_inter_pairs, major_mask,
        )
        null_delta_mean[b] = dm
        null_macro_all[b] = ma
        null_macro_major[b] = mm
        null_anosim_R[b] = ar
        null_perm_F[b] = pf
        null_per_class[b] = pcd

        if compute_median_perm:
            y_b = y_int_obs[perm]
            same_b = y_b[iu[0]] == y_b[iu[1]]
            null_delta_med[b] = _fast_median(d_vec[~same_b]) - _fast_median(d_vec[same_b])

    def _summarize(obs_val: float, null_arr: np.ndarray) -> dict:
        n_ge = int(np.sum(null_arr >= obs_val))
        p_val = float((1 + n_ge) / (n_perm + 1))
        n_mean = float(null_arr.mean())
        n_sd = float(null_arr.std(ddof=1))
        z_stat = float((obs_val - n_mean) / n_sd) if n_sd > 0 else float("nan")
        q025, q975 = np.percentile(null_arr, [2.5, 97.5])
        return {
            "observed": float(obs_val),
            "null_mean": n_mean,
            "null_sd": n_sd,
            "null_ci95_low": float(q025),
            "null_ci95_high": float(q975),
            "null_max": float(null_arr.max()),
            "z_vs_null": z_stat,
            "n_exceedances": n_ge,
            "p_value": p_val,
        }

    global_results = {
        "delta_mean_micro": _summarize(obs_delta_mean, null_delta_mean),
        "delta_macro_all8": _summarize(obs_macro_all, null_macro_all),
        "delta_macro_major5": _summarize(obs_macro_major, null_macro_major),
        "anosim_R": _summarize(obs_anosim_R, null_anosim_R),
        "permanova_F": _summarize(obs_perm_F, null_perm_F),
        "permanova_R2": float(obs_perm_R2),
    }
    if compute_median_perm and null_delta_med is not None:
        global_results["delta_median_micro"] = _summarize(obs_delta_med, null_delta_med)

    # Per-class p-values + Benjamini-Hochberg FDR adjustment
    raw_pvals = np.empty(k_classes, dtype=np.float64)
    for c_idx in range(k_classes):
        s = _summarize(obs_per_class_delta[c_idx], null_per_class[:, c_idx])
        per_class_obs[c_idx].update({
            "null_mean": s["null_mean"],
            "null_sd": s["null_sd"],
            "null_ci95_low": s["null_ci95_low"],
            "null_ci95_high": s["null_ci95_high"],
            "z_vs_null": s["z_vs_null"],
            "p_value": s["p_value"],
        })
        raw_pvals[c_idx] = s["p_value"]

    q_vals = stats.false_discovery_control(raw_pvals, method="bh")
    for c_idx in range(k_classes):
        per_class_obs[c_idx]["q_value_bh"] = float(q_vals[c_idx])

    return {
        "n_perm": int(n_perm),
        "seed": int(seed),
        "global": global_results,
        "per_class": per_class_obs,
        "null_distributions": {
            "delta_mean_micro": null_delta_mean,
            "delta_median_micro": null_delta_med,
            "delta_macro_all8": null_macro_all,
            "delta_macro_major5": null_macro_major,
            "anosim_R": null_anosim_R,
            "permanova_F": null_perm_F,
            "per_class": null_per_class,
        },
    }


def compute_inter_compartment_matrix(D: np.ndarray, y: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Compute K x K matrix of mean and median distances between every pair of compartments.

    Diagonal entries (c, c) are mean/median intra-class distances (excluding self-distance 0).
    Off-diagonal entries (c1, c2) are mean/median distances between proteins in c1 and c2.
    """
    classes = [c for c in CLASS_ORDER if np.any(y == c)]
    k = len(classes)
    mean_mat = np.zeros((k, k), dtype=np.float64)
    med_mat = np.zeros((k, k), dtype=np.float64)
    for i, c1 in enumerate(classes):
        idx1 = np.where(y == c1)[0]
        for j, c2 in enumerate(classes):
            idx2 = np.where(y == c2)[0]
            if i == j:
                vals = D[np.ix_(idx1, idx1)][np.triu_indices(len(idx1), k=1)]
            else:
                vals = D[np.ix_(idx1, idx2)].ravel()
            mean_mat[i, j] = float(vals.mean())
            med_mat[i, j] = float(np.median(vals))
    return classes, mean_mat, med_mat


def simulate_pairwise_dependence_type1(
    D: np.ndarray,
    y: np.ndarray,
    null_perm_delta: np.ndarray,
    n_sim: int = 2_000,
    seed: int = 123,
) -> dict:
    """Empirically demonstrate Type I error inflation of naive pair-level tests under H0.

    Generates n_sim random protein labelings (preserving Ecoli class sizes) and evaluates:
      1. Naive pair-level Welch t-test (two-sided and one-sided, treating 56,280 pairs as independent).
      2. Naive pair-level Mann-Whitney U normal approximation (two-sided and one-sided).
      3. Valid protein-level permutation test (calibrated against null_perm_delta).
    Also computes the variance inflation / SE underestimation factor: SD_perm(Delta) / mean(SE_naive).
    """
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    d_vec = D[iu]
    r_vec = stats.rankdata(d_vec, method="average")
    n_pairs = len(d_vec)

    classes = [c for c in CLASS_ORDER if np.any(y == c)]
    sizes = [int(np.sum(y == c)) for c in classes]
    offsets = np.cumsum([0] + sizes)
    base_labels = np.empty(n, dtype=np.int16)
    for c_idx in range(len(sizes)):
        base_labels[offsets[c_idx]:offsets[c_idx + 1]] = c_idx

    rng = np.random.default_rng(seed)
    p_welch_two = np.empty(n_sim, dtype=np.float64)
    p_welch_one = np.empty(n_sim, dtype=np.float64)
    p_mw_two = np.empty(n_sim, dtype=np.float64)
    p_mw_one = np.empty(n_sim, dtype=np.float64)
    p_perm_two = np.empty(n_sim, dtype=np.float64)
    p_perm_one = np.empty(n_sim, dtype=np.float64)
    naive_ses = np.empty(n_sim, dtype=np.float64)
    sim_deltas = np.empty(n_sim, dtype=np.float64)

    n_in = sum(s * (s - 1) // 2 for s in sizes)
    n_out = n_pairs - n_in
    # Tie correction for Mann-Whitney variance (constant across permutations!)
    _, tie_counts = np.unique(d_vec, return_counts=True)
    tie_term = np.sum(tie_counts ** 3 - tie_counts) / (n_pairs * (n_pairs - 1))
    mw_var = (n_in * n_out / 12.0) * ((n_pairs + 1) - tie_term)
    mw_sd = float(np.sqrt(mw_var))
    mw_mean_u = 0.5 * n_in * n_out

    abs_null = np.abs(null_perm_delta)
    n_ref = len(null_perm_delta)

    for s in range(n_sim):
        perm = rng.permutation(n)
        y_perm = np.empty(n, dtype=np.int16)
        y_perm[perm] = base_labels
        same = y_perm[iu[0]] == y_perm[iu[1]]

        din = d_vec[same]
        dout = d_vec[~same]
        m_in = float(din.mean())
        m_out = float(dout.mean())
        v_in = float(din.var(ddof=1))
        v_out = float(dout.var(ddof=1))

        delta = m_out - m_in
        se = float(np.sqrt(v_in / n_in + v_out / n_out))
        t_stat = delta / se
        # Large df (~30,000+), normal/t practically identical; compute exact Welch df
        df = (v_in / n_in + v_out / n_out) ** 2 / (
            (v_in / n_in) ** 2 / (n_in - 1) + (v_out / n_out) ** 2 / (n_out - 1)
        )
        p_welch_one[s] = float(stats.t.sf(t_stat, df))
        p_welch_two[s] = float(2.0 * stats.t.sf(abs(t_stat), df))
        naive_ses[s] = se
        sim_deltas[s] = delta

        # Mann-Whitney U for inter > intra
        r_out_sum = float(r_vec[~same].sum())
        u_out = r_out_sum - n_out * (n_out + 1) / 2.0
        z_mw = (u_out - mw_mean_u) / mw_sd
        p_mw_one[s] = float(stats.norm.sf(z_mw))
        p_mw_two[s] = float(2.0 * stats.norm.sf(abs(z_mw)))

        # Valid protein-level permutation p-value against reference null
        p_perm_one[s] = float((1 + np.sum(null_perm_delta >= delta)) / (n_ref + 1))
        p_perm_two[s] = float((1 + np.sum(abs_null >= abs(delta))) / (n_ref + 1))

    true_null_sd = float(sim_deltas.std(ddof=1))
    mean_naive_se = float(naive_ses.mean())
    se_inflation = true_null_sd / mean_naive_se

    return {
        "n_sim": int(n_sim),
        "seed": int(seed),
        "true_null_sd_delta": true_null_sd,
        "mean_naive_se_delta": mean_naive_se,
        "se_underestimation_ratio": float(se_inflation),
        "variance_inflation_factor": float(se_inflation ** 2),
        "type1_welch_two_05": float(np.mean(p_welch_two < 0.05)),
        "type1_welch_two_01": float(np.mean(p_welch_two < 0.01)),
        "type1_welch_one_05": float(np.mean(p_welch_one < 0.05)),
        "type1_mw_two_05": float(np.mean(p_mw_two < 0.05)),
        "type1_mw_two_01": float(np.mean(p_mw_two < 0.01)),
        "type1_mw_one_05": float(np.mean(p_mw_one < 0.05)),
        "type1_perm_two_05": float(np.mean(p_perm_two < 0.05)),
        "type1_perm_two_01": float(np.mean(p_perm_two < 0.01)),
        "type1_perm_one_05": float(np.mean(p_perm_one < 0.05)),
        "p_welch_two": p_welch_two,
        "p_mw_two": p_mw_two,
        "p_perm_two": p_perm_two,
        "sim_deltas": sim_deltas,
    }


def run_sensitivity_suite(ds: EcoliDataset, n_perm: int = 5_000, seed: int = 42) -> list[dict]:
    """Compare primary Euclidean (7 std) against alternative metrics and representations."""
    Z_all = standardize(ds.X)
    Z_cont = standardize(ds.X[:, list(CONTINUOUS_FEATURE_INDICES)])
    X_raw = ds.X

    configs = [
        ("Euclidean (7 std, primary)", Z_all, "euclidean"),
        ("Manhattan L1 (7 std)", Z_all, "cityblock"),
        ("Cosine (7 std)", Z_all, "cosine"),
        ("Euclidean (5 continuous std, no lip/chg)", Z_cont, "euclidean"),
        ("Euclidean (7 raw unstandardized)", X_raw, "euclidean"),
    ]

    results = []
    for label, mat, metric in configs:
        D = compute_distance_matrix(mat, metric=metric)
        pw = compute_pairwise_summary(D, ds.y)
        perm = run_permutation_tests(D, ds.y, n_perm=n_perm, seed=seed, compute_median_perm=False)
        g = perm["global"]
        iml_row = [r for r in perm["per_class"] if r["class"] == "imL"][0]
        oml_row = [r for r in perm["per_class"] if r["class"] == "omL"][0]
        results.append({
            "configuration": label,
            "metric": metric,
            "n_features": int(mat.shape[1]),
            "intra_mean": round(pw["intra_mean"], 4),
            "inter_mean": round(pw["inter_mean"], 4),
            "delta_mean": round(pw["delta_mean"], 4),
            "ratio_intra_inter": round(pw["ratio_mean"], 4),
            "cliffs_delta": round(pw["cliffs_delta"], 4),
            "delta_macro_all8": round(g["delta_macro_all8"]["observed"], 4),
            "delta_macro_major5": round(g["delta_macro_major5"]["observed"], 4),
            "anosim_R": round(g["anosim_R"]["observed"], 4),
            "permanova_R2": round(g["permanova_R2"], 4),
            "z_vs_null": round(g["delta_mean_micro"]["z_vs_null"], 2),
            "p_perm_micro": g["delta_mean_micro"]["p_value"],
            "p_perm_macro5": g["delta_macro_major5"]["p_value"],
            "imL_delta": round(iml_row["delta_mean"], 4),
            "omL_delta": round(oml_row["delta_mean"], 4),
        })
    return results
