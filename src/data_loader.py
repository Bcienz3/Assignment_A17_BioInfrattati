"""Data loading, validation, and exploratory summary utilities for the UCI Ecoli dataset."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np

FEATURE_NAMES = ("mcg", "gvh", "lip", "chg", "aac", "alm1", "alm2")
CONTINUOUS_FEATURE_INDICES = (0, 1, 4, 5, 6)
CONTINUOUS_FEATURE_NAMES = ("mcg", "gvh", "aac", "alm1", "alm2")

FEATURE_DESCRIPTIONS = {
    "mcg": "McGeoch's method for signal sequence recognition",
    "gvh": "von Heijne's method for signal sequence recognition",
    "lip": "von Heijne's Signal Peptidase II consensus score (binary)",
    "chg": "Presence of charge on N-terminus of predicted lipoproteins (binary)",
    "aac": "Discriminant analysis score of outer membrane / periplasmic AA content",
    "alm1": "ALOM membrane-spanning region prediction score",
    "alm2": "ALOM score after excluding putative cleavable signal regions",
}

CLASS_DESCRIPTIONS = {
    "cp": "Cytoplasm",
    "im": "Inner membrane without signal sequence",
    "pp": "Periplasm",
    "imU": "Inner membrane, uncleavable signal sequence",
    "om": "Outer membrane",
    "omL": "Outer membrane lipoprotein",
    "imL": "Inner membrane lipoprotein",
    "imS": "Inner membrane, cleavable signal sequence",
}

CLASS_ORDER = ("cp", "im", "pp", "imU", "om", "omL", "imL", "imS")


@dataclass(frozen=True)
class EcoliDataset:
    ids: np.ndarray        # shape (N,), dtype str (SWISS-PROT accession/name)
    X: np.ndarray          # shape (N, 7), dtype float64 (descriptors only)
    y: np.ndarray          # shape (N,), dtype str (localization classes)
    feature_names: tuple[str, ...] = FEATURE_NAMES


def load_ecoli(data_path: Path) -> EcoliDataset:
    """Load and validate ecoli.data, keeping IDs and labels strictly separate from X."""
    ids: list[str] = []
    rows: list[list[float]] = []
    labels: list[str] = []

    with open(data_path, "r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 9:
                raise ValueError(f"Line {lineno}: expected 9 fields, got {len(parts)}")
            ids.append(parts[0])
            rows.append([float(tok) for tok in parts[1:8]])
            labels.append(parts[8])

    X = np.asarray(rows, dtype=np.float64)
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("Dataset contains NaN or infinite values.")

    return EcoliDataset(
        ids=np.asarray(ids, dtype=str),
        X=X,
        y=np.asarray(labels, dtype=str),
    )


def compute_quality_checks(ds: EcoliDataset) -> dict:
    """Inspect missing values, duplicate IDs, duplicate feature vectors, and rare binaries."""
    n = len(ds.ids)
    id_counts = Counter(ds.ids.tolist())
    dup_ids = [k for k, v in id_counts.items() if v > 1]

    feat_map: dict[tuple[float, ...], list[tuple[str, str]]] = defaultdict(list)
    for i in range(n):
        feat_map[tuple(ds.X[i].tolist())].append((str(ds.ids[i]), str(ds.y[i])))
    dup_feats = {k: v for k, v in feat_map.items() if len(v) > 1}

    lip_pos_idx = np.where(ds.X[:, 2] != 0.48)[0]
    chg_pos_idx = np.where(ds.X[:, 3] != 0.50)[0]

    return {
        "n_samples": int(n),
        "n_features": int(ds.X.shape[1]),
        "n_classes": int(len(set(ds.y.tolist()))),
        "n_missing": int(np.isnan(ds.X).sum()),
        "n_unique_ids": int(len(id_counts)),
        "duplicate_ids": dup_ids,
        "n_duplicate_feature_vectors": int(len(dup_feats)),
        "lip_positive_count": int(len(lip_pos_idx)),
        "lip_positive_classes": dict(Counter(ds.y[lip_pos_idx].tolist())),
        "chg_positive_count": int(len(chg_pos_idx)),
        "chg_positive_proteins": [
            {"id": str(ds.ids[i]), "class": str(ds.y[i]), "chg": float(ds.X[i, 3]), "lip": float(ds.X[i, 2])}
            for i in chg_pos_idx
        ],
    }


def build_class_table(ds: EcoliDataset) -> list[dict]:
    """Compute per-class sample counts, percentages, and intra-class pair shares."""
    n = len(ds.y)
    counts = Counter(ds.y.tolist())
    total_pairs = n * (n - 1) // 2
    total_intra = sum(c * (c - 1) // 2 for c in counts.values())

    rows = []
    for cls in CLASS_ORDER:
        cnt = counts[cls]
        intra_p = cnt * (cnt - 1) // 2
        rows.append({
            "class": cls,
            "description": CLASS_DESCRIPTIONS[cls],
            "n_proteins": int(cnt),
            "pct_proteins": round(100.0 * cnt / n, 2),
            "n_intra_pairs": int(intra_p),
            "pct_of_intra_pairs": round(100.0 * intra_p / total_intra, 2),
            "pct_of_all_pairs": round(100.0 * intra_p / total_pairs, 2),
        })
    return rows


def build_feature_table(ds: EcoliDataset) -> list[dict]:
    """Compute descriptive statistics and post-standardization extrema per descriptor."""
    Z = (ds.X - ds.X.mean(axis=0)) / ds.X.std(axis=0, ddof=0)
    rows = []
    for j, name in enumerate(ds.feature_names):
        col = ds.X[:, j]
        zcol = Z[:, j]
        q1, med, q3 = np.percentile(col, [25, 50, 75])
        rows.append({
            "feature": name,
            "type": "Binary" if name in ("lip", "chg") else "Continuous",
            "n_unique": int(len(np.unique(col))),
            "mean": round(float(col.mean()), 4),
            "std": round(float(col.std(ddof=0)), 4),
            "min": round(float(col.min()), 2),
            "q1": round(float(q1), 2),
            "median": round(float(med), 2),
            "q3": round(float(q3), 2),
            "max": round(float(col.max()), 2),
            "z_min": round(float(zcol.min()), 2),
            "z_max": round(float(zcol.max()), 2),
        })
    return rows


def save_csv(rows: list[dict], path: Path) -> None:
    """Write a list of dictionaries to CSV with UTF-8 encoding."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
