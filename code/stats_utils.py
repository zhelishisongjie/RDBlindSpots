"""Shared statistical utilities: exact DeLong ROC tests and disease-clustered bootstrap CIs.

Provides:
- Fast vectorized exact DeLong (1988) / Sun & Xu (2014) variance, 95% CI, and paired two-sided z-test
  for comparing correlated AUROCs on the same cases.
- Fast cluster-bootstrap (resampling unique MONDO_id clusters with replacement) for:
  - group rates/means (Top-1, Top-10, MRR)
  - two-group differences (with 95% CI and two-sided bootstrap p-value)
  - AUROC and paired AUROC differences (accounting for within-disease clustering)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=float)
    out[j] = t
    return out


def _fast_delong(preds_sorted: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong for K classifiers.

    preds_sorted: shape (K, m + n), where first m columns are positive (y==1) and last n are negative (y==0).
    Returns: (aucs shape (K,), cov shape (K, K)).
    """
    k, total = preds_sorted.shape
    n = total - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]

    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, total), dtype=float)
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(preds_sorted[r])

    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1.0) / 2.0) / (m * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01) if k > 1 else np.array([[np.var(v01, ddof=1)]])
    sy = np.cov(v10) if k > 1 else np.array([[np.var(v10, ddof=1)]])
    cov = sx / m + sy / n
    return aucs, cov


def delong_roc_ci(y_true: np.ndarray, scores: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float, float]:
    """Return (auc, se, ci_low, ci_high) via exact DeLong variance."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s) & (~pd.isna(y))
    y, s = y[mask], s[mask]
    pos = s[y == 1]
    neg = s[y == 0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return np.nan, np.nan, np.nan, np.nan
    preds = np.concatenate([pos, neg])[None, :]
    aucs, cov = _fast_delong(preds, m)
    auc = float(aucs[0])
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    z = stats.norm.ppf(1.0 - alpha / 2.0)
    return auc, se, float(np.clip(auc - z * se, 0.0, 1.0)), float(np.clip(auc + z * se, 0.0, 1.0))


def delong_roc_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired two-sided DeLong test comparing AUROC(scores_a) - AUROC(scores_b)."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(scores_a, dtype=float)
    sb = np.asarray(scores_b, dtype=float)
    mask = np.isfinite(sa) & np.isfinite(sb) & (~pd.isna(y))
    y, sa, sb = y[mask], sa[mask], sb[mask]
    pos_idx = y == 1
    neg_idx = y == 0
    m = int(pos_idx.sum())
    n = int(neg_idx.sum())
    if m < 2 or n < 2:
        return {
            "n_eval": int(mask.sum()),
            "auc_a": np.nan,
            "auc_b": np.nan,
            "delta_auc": np.nan,
            "se_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "z_stat": np.nan,
            "p_value": np.nan,
        }
    preds = np.vstack([
        np.concatenate([sa[pos_idx], sa[neg_idx]]),
        np.concatenate([sb[pos_idx], sb[neg_idx]]),
    ])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = float(np.sqrt(max(var_diff, 1e-18)))
    z_val = diff / se
    p_val = float(2.0 * stats.norm.sf(abs(z_val)))
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
    return {
        "n_eval": int(mask.sum()),
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "delta_auc": diff,
        "se_diff": se,
        "ci_low": diff - z_crit * se,
        "ci_high": diff + z_crit * se,
        "z_stat": float(z_val),
        "p_value": p_val,
    }


def cluster_bootstrap_mean_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Fast vectorized cluster bootstrap 95% CI for sample mean (resampling clusters with replacement)."""
    vals = np.asarray(values, dtype=float)
    cl = np.asarray(clusters)
    mask = np.isfinite(vals) & pd.notna(cl)
    vals, cl = vals[mask], cl[mask]
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    point = float(vals.mean())
    _, inv = np.unique(cl, return_inverse=True)
    n_cl = int(inv.max()) + 1
    if n_cl < 2:
        return point, point, point
    cl_sums = np.bincount(inv, weights=vals, minlength=n_cl)
    cl_cnts = np.bincount(inv, minlength=n_cl).astype(float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot_means = cl_sums[idx].sum(axis=1) / cl_cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return point, float(lo), float(hi)


def cluster_bootstrap_diff_ci(
    vals_a: np.ndarray,
    cl_a: np.ndarray,
    vals_b: np.ndarray,
    cl_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Cluster bootstrap for mean(A) - mean(B), supporting either disjoint or overlapping clusters.

    Resamples the union of unique clusters with replacement so shared diseases across groups
    stay paired, while disjoint disease groups are naturally resampled independently.
    """
    va = np.asarray(vals_a, dtype=float)
    ca = np.asarray(cl_a)
    ma = np.isfinite(va) & pd.notna(ca)
    va, ca = va[ma], ca[ma]

    vb = np.asarray(vals_b, dtype=float)
    cb = np.asarray(cl_b)
    mb = np.isfinite(vb) & pd.notna(cb)
    vb, cb = vb[mb], cb[mb]

    if len(va) < 2 or len(vb) < 2:
        return {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "se": np.nan, "p_boot": np.nan, "n_clusters_a": 0, "n_clusters_b": 0}

    pt_a = float(va.mean())
    pt_b = float(vb.mean())
    diff = pt_a - pt_b

    uniq_a = set(ca.tolist())
    uniq_b = set(cb.tolist())
    overlap = bool(uniq_a & uniq_b)
    rng = np.random.default_rng(seed)

    if not overlap:
        # Disjoint clusters (e.g., disease-level tiers): resample each group's clusters independently
        _, inv_a = np.unique(ca, return_inverse=True)
        _, inv_b = np.unique(cb, return_inverse=True)
        na, nb = int(inv_a.max()) + 1, int(inv_b.max()) + 1
        sa_c = np.bincount(inv_a, weights=va, minlength=na)
        ca_c = np.bincount(inv_a, minlength=na).astype(float)
        sb_c = np.bincount(inv_b, weights=vb, minlength=nb)
        cb_c = np.bincount(inv_b, minlength=nb).astype(float)
        ia = rng.integers(0, na, size=(n_boot, na))
        ib = rng.integers(0, nb, size=(n_boot, nb))
        boot_a = sa_c[ia].sum(axis=1) / ca_c[ia].sum(axis=1)
        boot_b = sb_c[ib].sum(axis=1) / cb_c[ib].sum(axis=1)
        boot_d = boot_a - boot_b
    else:
        # Overlapping clusters: resample union of clusters together
        all_cl = np.unique(np.concatenate([ca, cb]))
        cl_map = {c: i for i, c in enumerate(all_cl)}
        n_cl = len(all_cl)
        ia_m = np.array([cl_map[c] for c in ca], dtype=int)
        ib_m = np.array([cl_map[c] for c in cb], dtype=int)
        sa_c = np.bincount(ia_m, weights=va, minlength=n_cl)
        ca_c = np.bincount(ia_m, minlength=n_cl).astype(float)
        sb_c = np.bincount(ib_m, weights=vb, minlength=n_cl)
        cb_c = np.bincount(ib_m, minlength=n_cl).astype(float)
        idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
        den_a = ca_c[idx].sum(axis=1)
        den_b = cb_c[idx].sum(axis=1)
        valid = (den_a > 0) & (den_b > 0)
        boot_d = (sa_c[idx[valid]].sum(axis=1) / den_a[valid]) - (sb_c[idx[valid]].sum(axis=1) / den_b[valid])

    lo, hi = np.quantile(boot_d, [alpha / 2.0, 1.0 - alpha / 2.0])
    se = float(np.std(boot_d, ddof=1))
    # Normal-approximation two-sided p from cluster-bootstrap SE (avoids floor at 1/n_boot while remaining faithful to cluster SE)
    z = diff / max(se, 1e-12)
    p_wald = float(2.0 * stats.norm.sf(abs(z)))
    p_emp = float(2.0 * min(np.mean(boot_d <= 0.0), np.mean(boot_d >= 0.0)))
    return {
        "diff": diff,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": se,
        "p_boot_emp": max(p_emp, 1.0 / n_boot),
        "p_cluster_wald": p_wald,
        "n_clusters_a": len(uniq_a),
        "n_clusters_b": len(uniq_b),
    }


def cluster_bootstrap_auroc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Cluster-bootstrap 95% CI for AUROC resampling unique MONDO_id clusters with replacement."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    cl = np.asarray(clusters)
    mask = np.isfinite(s) & pd.notna(cl) & (~pd.isna(y))
    y, s, cl = y[mask], s[mask], cl[mask]
    if len(y) < 10 or len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan, np.nan
    point = float(roc_auc_score(y, s))
    uniq_cl, inv = np.unique(cl, return_inverse=True)
    n_cl = len(uniq_cl)
    cl_y = [y[inv == i] for i in range(n_cl)]
    cl_s = [s[inv == i] for i in range(n_cl)]
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        picks = rng.integers(0, n_cl, size=n_cl)
        yb = np.concatenate([cl_y[i] for i in picks])
        if yb.min() == yb.max():
            continue
        sb = np.concatenate([cl_s[i] for i in picks])
        aucs.append(float(roc_auc_score(yb, sb)))
    arr = np.asarray(aucs, dtype=float)
    lo, hi = np.quantile(arr, [alpha / 2.0, 1.0 - alpha / 2.0])
    return point, float(np.std(arr, ddof=1)), float(lo), float(hi)


def cluster_bootstrap_paired_auroc_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired cluster-bootstrap 95% CI and Wald/empirical P values for AUROC(A) - AUROC(B)."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(scores_a, dtype=float)
    sb = np.asarray(scores_b, dtype=float)
    cl = np.asarray(clusters)
    mask = np.isfinite(sa) & np.isfinite(sb) & pd.notna(cl) & (~pd.isna(y))
    y, sa, sb, cl = y[mask], sa[mask], sb[mask], cl[mask]
    if len(y) < 10 or len(np.unique(y)) < 2:
        return {
            "delta_auc": np.nan,
            "se": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_cluster_wald": np.nan,
            "p_boot_emp": np.nan,
        }
    pt_a = float(roc_auc_score(y, sa))
    pt_b = float(roc_auc_score(y, sb))
    diff = pt_a - pt_b

    uniq_cl, inv = np.unique(cl, return_inverse=True)
    n_cl = len(uniq_cl)
    cl_y = [y[inv == i] for i in range(n_cl)]
    cl_sa = [sa[inv == i] for i in range(n_cl)]
    cl_sb = [sb[inv == i] for i in range(n_cl)]

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        picks = rng.integers(0, n_cl, size=n_cl)
        yb = np.concatenate([cl_y[i] for i in picks])
        if yb.min() == yb.max():
            continue
        sab = np.concatenate([cl_sa[i] for i in picks])
        sbb = np.concatenate([cl_sb[i] for i in picks])
        diffs.append(float(roc_auc_score(yb, sab) - roc_auc_score(yb, sbb)))
    arr = np.asarray(diffs, dtype=float)
    lo, hi = np.quantile(arr, [alpha / 2.0, 1.0 - alpha / 2.0])
    se = float(np.std(arr, ddof=1))
    z = diff / max(se, 1e-12)
    p_wald = float(2.0 * stats.norm.sf(abs(z)))
    p_emp = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {
        "delta_auc": diff,
        "se": se,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_cluster_wald": p_wald,
        "p_boot_emp": max(p_emp, 1.0 / len(arr)),
    }
