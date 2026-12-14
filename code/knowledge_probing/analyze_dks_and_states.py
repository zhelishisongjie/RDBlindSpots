"""Compute 4-model DKS (both balanced 50/50 and legacy 12-metric PCA), PPL-DKS
knowledge states, and cross-model comparison metrics from untruncated JSONL files.

Outputs under `code/summary_metrics/`:
  - `all_models_performance_metrics.xlsx`
  - `all_models_dks_and_states.xlsx`
  - `cross_model_comparison.xlsx`
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
REPO_ROOT = CODE_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "results"
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
MONDO_TERMS_PATH = CODE_DIR / "diagnosis" / "MONDO_terms.csv"

NA_UNMAPPED_GENE = "NA_UNMAPPED_GENE"
MODELS = ["deepseek-v4-flash", "kimi-k3.1-pro", "llama-4-maverick", "qwen4-max"]
MODEL_LABELS = {
    "deepseek-v4-flash": "DeepSeek-V4.1-Flash",
    "kimi-k3.1-pro": "KIMI-k3.1-pro",
    "llama-4-maverick": "Llama 4 Maverick",
    "qwen4-max": "Qwen4-max",
}

PHEN_METRIC_COLS = [
    "phenotype_precision",
    "phenotype_recall",
    "phenotype_f1",
    "phenotype_jaccard",
    "phenotype_exact_set_match",
    "phenotype_any_hit",
]
GENE_METRIC_COLS = [
    "gene_precision",
    "gene_recall",
    "gene_f1",
    "gene_jaccard",
    "gene_exact_set_match",
    "gene_any_hit",
]
ALL_12_COLS = PHEN_METRIC_COLS + GENE_METRIC_COLS

STATE_ORDER = [
    "Stable Knowledge",
    "Unstable Knowledge",
    "Confident Hallucination",
    "Knowledge Blind Spot",
]


def atomic_save_sheets(sheets: dict[str, pd.DataFrame], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    os.replace(tmp, path)


def normalize_xref(value: Any) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip().upper()
    s = re.sub(r"^ORPHANET:", "ORPHA:", s)
    return s


def load_mondo_xref_map() -> dict[str, str]:
    if not MONDO_TERMS_PATH.exists():
        return {}
    df = pd.read_csv(MONDO_TERMS_PATH, dtype=str)
    xref_to_mondo: dict[str, str] = {}
    for _, row in df.iterrows():
        mid = str(row.get("MONDO_id", "")).strip()
        if not mid:
            continue
        xrefs = row.get("xref")
        if pd.isna(xrefs):
            continue
        for token in re.findall(r"(?:OMIM|ORPHA|Orphanet):\d+", str(xrefs), flags=re.I):
            k = normalize_xref(token)
            if k and k not in xref_to_mondo:
                xref_to_mondo[k] = mid
    return xref_to_mondo


def row_set_metrics(gold: set[str], pred: set[str]) -> tuple[float, float, float, float, int, int, int, int, int]:
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(gold) if gold else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    union = len(gold | pred)
    jac = tp / union if union > 0 else 0.0
    exact = int(gold == pred)
    any_hit = int(tp > 0)
    return prec, rec, f1, jac, exact, any_hit, tp, fp, fn


def fit_oriented_pc1(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit PCA PC1 on z-scored matrix and orient positively with equal-weight mean z-score."""
    scaler = StandardScaler()
    z = scaler.fit_transform(matrix)
    pca = PCA(n_components=1)
    scores = pca.fit_transform(z)[:, 0]
    loadings = pca.components_[0].copy()
    eq_mean = z.mean(axis=1)
    if np.corrcoef(scores, eq_mean)[0, 1] < 0:
        scores = -scores
        loadings = -loadings
    evr = float(pca.explained_variance_ratio_[0])
    return scores, loadings, evr


def assign_knowledge_state(ppl_pct: pd.Series, dks_pct: pd.Series) -> pd.Series:
    states = []
    for p, d in zip(ppl_pct, dks_pct):
        if pd.isna(p) or pd.isna(d):
            states.append(pd.NA)
        elif p <= 50.0 and d >= 50.0:
            states.append("Stable Knowledge")
        elif p > 50.0 and d >= 50.0:
            states.append("Unstable Knowledge")
        elif p <= 50.0 and d < 50.0:
            states.append("Confident Hallucination")
        else:
            states.append("Knowledge Blind Spot")
    return pd.Series(states, index=ppl_pct.index, dtype="object")


def compute_model_rows(slug: str, mondo_map: dict[str, str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    jsonl_path = RESULTS_DIR / f"{slug}_standardized.jsonl"
    rows = []
    p_tp = p_fp = p_fn = 0
    g_tp = g_fp = g_fn = 0
    p_mentions_total = p_mentions_unmapped = 0
    g_mentions_total = g_mentions_unmapped = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gold_p = {x.strip() for x in str(r["gold_hpo_id"]).split(";") if x.strip()}
            # Keep No Match predicted phenotypes as unique FP placeholders so non-phenotype / low-similarity outputs penalize Precision & Exact Match!
            pred_p = set()
            raw_p_list = r.get("answer_phenotypes", [])
            pid_list = r.get("phenotype_ids", [])
            for idx_p, pid in enumerate(pid_list):
                p_mentions_total += 1
                pid_s = str(pid).strip()
                if pid_s.startswith("HP:"):
                    pred_p.add(pid_s)
                else:
                    p_mentions_unmapped += 1
                    raw_p = raw_p_list[idx_p] if idx_p < len(raw_p_list) else f"idx_{idx_p}"
                    pred_p.add(f"__NO_MATCH__{' '.join(str(raw_p).strip().split()).lower()}")

            gold_g = {x.strip() for x in str(r.get("gold_ncbi_gene_id", "")).split(";") if x.strip()}
            # Keep unmapped predicted genes as unique FP placeholders so fabricated genes penalize Precision & Exact Match!
            pred_g = set()
            for raw_g, gid in zip(r["answer_genes"], r["gene_ids"]):
                g_mentions_total += 1
                if gid == NA_UNMAPPED_GENE:
                    g_mentions_unmapped += 1
                    pred_g.add(f"__UNMAPPED__{' '.join(str(raw_g).strip().split()).upper()}")
                else:
                    pred_g.add(str(gid).strip())

            pp, pr, pf, pj, pe, pa, tpp, fpp, fnp = row_set_metrics(gold_p, pred_p)
            gp, gr, gf, gj, ge, ga, tpg, fpg, fng = row_set_metrics(gold_g, pred_g)
            p_tp += tpp
            p_fp += fpp
            p_fn += fnp
            g_tp += tpg
            g_fp += fpg
            g_fn += fng

            did = str(r["disease_id"]).strip()
            rows.append(
                {
                    "idx": int(r["idx"]),
                    "disease_id": did,
                    "disease_name": str(r["disease_name"]),
                    "MONDO_id": str(r.get("MONDO_id") or "").strip() or mondo_map.get(normalize_xref(did), ""),
                    "gold_phenotype_count": len(gold_p),
                    "pred_phenotype_count": len(pred_p),
                    "gold_gene_count": len(gold_g),
                    "pred_gene_count": len(pred_g),
                    "phenotype_precision": pp,
                    "phenotype_recall": pr,
                    "phenotype_f1": pf,
                    "phenotype_jaccard": pj,
                    "phenotype_exact_set_match": pe,
                    "phenotype_any_hit": pa,
                    "gene_precision": gp,
                    "gene_recall": gr,
                    "gene_f1": gf,
                    "gene_jaccard": gj,
                    "gene_exact_set_match": ge,
                    "gene_any_hit": ga,
                    "phenotype_corpus_ppl": r.get("phenotype_corpus_ppl"),
                    "gene_corpus_ppl": r.get("gene_corpus_ppl"),
                    "overall_corpus_ppl": r.get("overall_corpus_ppl"),
                }
            )

    df = pd.DataFrame(rows)

    # 1. Within-model DKS:
    # (a) Legacy 12-metric PCA PC1 (same formula as v1)
    dks12, load12, evr12 = fit_oriented_pc1(df[ALL_12_COLS].to_numpy(dtype=float))
    # (b) Task-balanced DKS: 50% Phenotype PC1 (z-scored) + 50% Gene PC1 (z-scored)
    phen_pc1, phen_load, phen_evr = fit_oriented_pc1(df[PHEN_METRIC_COLS].to_numpy(dtype=float))
    gene_pc1, gene_load, gene_evr = fit_oriented_pc1(df[GENE_METRIC_COLS].to_numpy(dtype=float))
    phen_dks = (phen_pc1 - phen_pc1.mean()) / phen_pc1.std(ddof=0)
    gene_dks = (gene_pc1 - gene_pc1.mean()) / gene_pc1.std(ddof=0)
    dks_bal_raw = 0.5 * phen_dks + 0.5 * gene_dks
    dks_bal = (dks_bal_raw - dks_bal_raw.mean()) / dks_bal_raw.std(ddof=0)

    df["phen_dks"] = phen_dks
    df["gene_dks"] = gene_dks
    df["dks_balanced"] = dks_bal
    df["dks_pca12"] = dks12

    # Percentiles
    df["phen_dks_pct"] = df["phen_dks"].rank(pct=True) * 100.0
    df["gene_dks_pct"] = df["gene_dks"].rank(pct=True) * 100.0
    df["dks_balanced_pct"] = df["dks_balanced"].rank(pct=True) * 100.0
    df["dks_pca12_pct"] = df["dks_pca12"].rank(pct=True) * 100.0

    df["phen_ppl_pct"] = df["phenotype_corpus_ppl"].rank(pct=True) * 100.0
    df["gene_ppl_pct"] = df["gene_corpus_ppl"].rank(pct=True) * 100.0
    df["overall_ppl_pct"] = df["overall_corpus_ppl"].rank(pct=True) * 100.0

    # 4-quadrant Knowledge States
    df["state_balanced"] = assign_knowledge_state(df["overall_ppl_pct"], df["dks_balanced_pct"])
    df["state_pca12"] = assign_knowledge_state(df["overall_ppl_pct"], df["dks_pca12_pct"])
    df["state_phenotype"] = assign_knowledge_state(df["phen_ppl_pct"], df["phen_dks_pct"])
    df["state_gene"] = assign_knowledge_state(df["gene_ppl_pct"], df["gene_dks_pct"])

    # Summary stats
    p_micro_p = p_tp / (p_tp + p_fp) if (p_tp + p_fp) else 0.0
    p_micro_r = p_tp / (p_tp + p_fn) if (p_tp + p_fn) else 0.0
    p_micro_f1 = 2 * p_micro_p * p_micro_r / (p_micro_p + p_micro_r) if (p_micro_p + p_micro_r) else 0.0

    g_micro_p = g_tp / (g_tp + g_fp) if (g_tp + g_fp) else 0.0
    g_micro_r = g_tp / (g_tp + g_fn) if (g_tp + g_fn) else 0.0
    g_micro_f1 = 2 * g_micro_p * g_micro_r / (g_micro_p + g_micro_r) if (g_micro_p + g_micro_r) else 0.0

    valid_ov = df[["overall_corpus_ppl", "dks_balanced", "dks_pca12"]].dropna()
    valid_ph = df[["phenotype_corpus_ppl", "phen_dks"]].dropna()
    valid_gn = df[["gene_corpus_ppl", "gene_dks"]].dropna()

    rho_bal, p_bal = spearmanr(valid_ov["overall_corpus_ppl"], valid_ov["dks_balanced"])
    rho_12, p_12 = spearmanr(valid_ov["overall_corpus_ppl"], valid_ov["dks_pca12"])
    rho_ph, p_ph = spearmanr(valid_ph["phenotype_corpus_ppl"], valid_ph["phen_dks"])
    rho_gn, p_gn = spearmanr(valid_gn["gene_corpus_ppl"], valid_gn["gene_dks"])

    # Compute gene loading share in legacy 12-metric PCA
    gene_weight_share_12 = float(np.sum(load12[6:] ** 2) / np.sum(load12 ** 2))

    summary = {
        "model_slug": slug,
        "model_label": MODEL_LABELS[slug],
        "n_diseases": len(df),
        "avg_pred_phenotypes": float(df["pred_phenotype_count"].mean()),
        "avg_pred_genes": float(df["pred_gene_count"].mean()),
        "unmapped_phenotype_rate": p_mentions_unmapped / p_mentions_total if p_mentions_total else 0.0,
        "unmapped_gene_rate": g_mentions_unmapped / g_mentions_total if g_mentions_total else 0.0,
        "phen_macro_precision": float(df["phenotype_precision"].mean()),
        "phen_macro_recall": float(df["phenotype_recall"].mean()),
        "phen_macro_f1": float(df["phenotype_f1"].mean()),
        "phen_micro_precision": p_micro_p,
        "phen_micro_recall": p_micro_r,
        "phen_micro_f1": p_micro_f1,
        "phen_jaccard": float(df["phenotype_jaccard"].mean()),
        "phen_exact_match": float(df["phenotype_exact_set_match"].mean()),
        "phen_any_hit": float(df["phenotype_any_hit"].mean()),
        "gene_macro_precision": float(df["gene_precision"].mean()),
        "gene_macro_recall": float(df["gene_recall"].mean()),
        "gene_macro_f1": float(df["gene_f1"].mean()),
        "gene_micro_precision": g_micro_p,
        "gene_micro_recall": g_micro_r,
        "gene_micro_f1": g_micro_f1,
        "gene_jaccard": float(df["gene_jaccard"].mean()),
        "gene_exact_match": float(df["gene_exact_set_match"].mean()),
        "gene_any_hit": float(df["gene_any_hit"].mean()),
        "overall_ppl_median": float(df["overall_corpus_ppl"].median()),
        "overall_ppl_iqr": float(df["overall_corpus_ppl"].quantile(0.75) - df["overall_corpus_ppl"].quantile(0.25)),
        "phen_ppl_median": float(df["phenotype_corpus_ppl"].median()),
        "gene_ppl_median": float(df["gene_corpus_ppl"].median()),
        "spearman_ppl_vs_dks_balanced": float(rho_bal),
        "spearman_ppl_vs_dks_balanced_p": float(p_bal),
        "spearman_ppl_vs_dks_pca12": float(rho_12),
        "spearman_ppl_vs_dks_pca12_p": float(p_12),
        "spearman_phen_ppl_vs_phen_dks": float(rho_ph),
        "spearman_gene_ppl_vs_gene_dks": float(rho_gn),
        "pca12_evr": evr12,
        "pca12_gene_variance_share": gene_weight_share_12,
        "phen_pca_evr": phen_evr,
        "gene_pca_evr": gene_evr,
        "loadings_pca12": load12,
        "loadings_phen": phen_load,
        "loadings_gene": gene_load,
    }
    return df, summary


def main() -> None:
    mondo_map = load_mondo_xref_map()
    print(f"Loaded MONDO xref map: {len(mondo_map):,} xrefs", flush=True)

    model_dfs: dict[str, pd.DataFrame] = {}
    summaries: list[dict[str, Any]] = []
    loadings_rows: list[dict[str, Any]] = []
    state_dist_rows: list[dict[str, Any]] = []
    quartile_rows: list[dict[str, Any]] = []

    for slug in MODELS:
        df, summ = compute_model_rows(slug, mondo_map)
        model_dfs[slug] = df
        summaries.append({k: v for k, v in summ.items() if not k.startswith("loadings_")})

        for col, l12 in zip(ALL_12_COLS, summ["loadings_pca12"]):
            task = "phenotype" if col.startswith("phenotype_") else "gene"
            idx_in_task = PHEN_METRIC_COLS.index(col) if task == "phenotype" else GENE_METRIC_COLS.index(col)
            l_task = summ["loadings_phen"][idx_in_task] if task == "phenotype" else summ["loadings_gene"][idx_in_task]
            loadings_rows.append(
                {
                    "model": MODEL_LABELS[slug],
                    "task": task,
                    "metric": col,
                    "pca12_loading": float(l12),
                    "pca12_sq_share": float(l12 ** 2 / np.sum(summ["loadings_pca12"] ** 2)),
                    "task_pc1_loading": float(l_task),
                }
            )

        for scheme_col, scheme_name in [
            ("state_balanced", "Balanced_DKS"),
            ("state_pca12", "Legacy_PCA12_DKS"),
            ("state_phenotype", "Phenotype_Only"),
            ("state_gene", "Gene_Only"),
        ]:
            vc = df[scheme_col].value_counts(dropna=False)
            for st in STATE_ORDER + [pd.NA]:
                cnt = int(vc.get(st, 0)) if not pd.isna(st) else int(df[scheme_col].isna().sum())
                if pd.isna(st) and cnt == 0:
                    continue
                state_dist_rows.append(
                    {
                        "model": MODEL_LABELS[slug],
                        "scheme": scheme_name,
                        "knowledge_state": "Missing" if pd.isna(st) else st,
                        "count": cnt,
                        "percent": round(cnt / len(df) * 100.0, 2),
                    }
                )

        # PPL quartiles vs mean/median DKS
        q_labels = ["Q1 (lowest PPL)", "Q2", "Q3", "Q4 (highest PPL)"]
        q_bin = pd.cut(df["overall_ppl_pct"], bins=[0, 25, 50, 75, 100], labels=q_labels, include_lowest=True)
        for ql in q_labels:
            sub = df[q_bin == ql]
            quartile_rows.append(
                {
                    "model": MODEL_LABELS[slug],
                    "ppl_quartile": ql,
                    "n": len(sub),
                    "ppl_median": float(sub["overall_corpus_ppl"].median()),
                    "dks_balanced_mean": float(sub["dks_balanced"].mean()),
                    "dks_balanced_median": float(sub["dks_balanced"].median()),
                    "dks_pca12_mean": float(sub["dks_pca12"].mean()),
                    "phen_f1_mean": float(sub["phenotype_f1"].mean()),
                    "gene_f1_mean": float(sub["gene_f1"].mean()),
                }
            )

    # Pooled cross-model DKS (shared scale across all 4 models!)
    pooled_all = pd.concat([df[ALL_12_COLS] for df in model_dfs.values()], ignore_index=True)
    pooled_phen_pc1, _, _ = fit_oriented_pc1(pooled_all[PHEN_METRIC_COLS].to_numpy(dtype=float))
    pooled_gene_pc1, _, _ = fit_oriented_pc1(pooled_all[GENE_METRIC_COLS].to_numpy(dtype=float))
    pooled_phen_z = (pooled_phen_pc1 - pooled_phen_pc1.mean()) / pooled_phen_pc1.std(ddof=0)
    pooled_gene_z = (pooled_gene_pc1 - pooled_gene_pc1.mean()) / pooled_gene_pc1.std(ddof=0)
    pooled_bal_raw = 0.5 * pooled_phen_z + 0.5 * pooled_gene_z
    pooled_bal = (pooled_bal_raw - pooled_bal_raw.mean()) / pooled_bal_raw.std(ddof=0)

    offset = 0
    for slug in MODELS:
        n = len(model_dfs[slug])
        model_dfs[slug]["dks_pooled_balanced"] = pooled_bal[offset : offset + n]
        offset += n

    # Cross-model correlations & consensus states
    base_meta = model_dfs[MODELS[0]][["disease_id", "disease_name", "MONDO_id", "gold_phenotype_count", "gold_gene_count"]].copy()
    cross_df = base_meta.copy()
    for slug in MODELS:
        df = model_dfs[slug]
        cross_df[f"{slug}_dks_bal"] = df["dks_balanced"].values
        cross_df[f"{slug}_dks_pooled"] = df["dks_pooled_balanced"].values
        cross_df[f"{slug}_ppl"] = df["overall_corpus_ppl"].values
        cross_df[f"{slug}_gene_ppl"] = df["gene_corpus_ppl"].values
        cross_df[f"{slug}_phen_f1"] = df["phenotype_f1"].values
        cross_df[f"{slug}_gene_f1"] = df["gene_f1"].values
        cross_df[f"{slug}_state_bal"] = df["state_balanced"].values
        cross_df[f"{slug}_state_pca12"] = df["state_pca12"].values

    # Pairwise Spearman correlation matrices
    dks_corr = cross_df[[f"{s}_dks_bal" for s in MODELS]].corr(method="spearman")
    dks_corr.index = dks_corr.columns = [MODEL_LABELS[s] for s in MODELS]

    ppl_corr = cross_df[[f"{s}_ppl" for s in MODELS]].corr(method="spearman")
    ppl_corr.index = ppl_corr.columns = [MODEL_LABELS[s] for s in MODELS]

    gene_ppl_corr = cross_df[[f"{s}_gene_ppl" for s in MODELS]].corr(method="spearman")
    gene_ppl_corr.index = gene_ppl_corr.columns = [MODEL_LABELS[s] for s in MODELS]

    phen_f1_corr = cross_df[[f"{s}_phen_f1" for s in MODELS]].corr(method="spearman")
    phen_f1_corr.index = phen_f1_corr.columns = [MODEL_LABELS[s] for s in MODELS]

    gene_f1_corr = cross_df[[f"{s}_gene_f1" for s in MODELS]].corr(method="spearman")
    gene_f1_corr.index = gene_f1_corr.columns = [MODEL_LABELS[s] for s in MODELS]

    # Consensus state counts across all 4 models (Balanced DKS scheme)
    state_cols = [f"{s}_state_bal" for s in MODELS]
    for st in STATE_ORDER:
        cross_df[f"n_models_{st.lower().replace(' ', '_')}"] = (cross_df[state_cols] == st).sum(axis=1)
    cross_df["n_models_low_dks"] = cross_df["n_models_confident_hallucination"] + cross_df["n_models_knowledge_blind_spot"]
    cross_df["n_models_high_dks"] = cross_df["n_models_stable_knowledge"] + cross_df["n_models_unstable_knowledge"]
    # Absolute failure definition (threshold-free across models): Gene F1 == 0 (complete causal gene recall failure)
    gene_f1_cols = [f"{s}_gene_f1" for s in MODELS]
    cross_df["n_models_gene_zero"] = (cross_df[gene_f1_cols] == 0.0).sum(axis=1)
    cross_df["n_models_gene_hit"] = (cross_df[gene_f1_cols] > 0.0).sum(axis=1)
    cross_df["mean_dks_pooled"] = cross_df[[f"{s}_dks_pooled" for s in MODELS]].mean(axis=1)
    cross_df["mean_gene_f1"] = cross_df[gene_f1_cols].mean(axis=1)
    cross_df["mean_phen_f1"] = cross_df[[f"{s}_phen_f1" for s in MODELS]].mean(axis=1)

    consensus_rows = []
    for k in range(5):
        consensus_rows.append(
            {
                "n_models_matching": k,
                "Stable_Knowledge_diseases": int((cross_df["n_models_stable_knowledge"] == k).sum()),
                "Unstable_Knowledge_diseases": int((cross_df["n_models_unstable_knowledge"] == k).sum()),
                "Confident_Hallucination_diseases": int((cross_df["n_models_confident_hallucination"] == k).sum()),
                "Knowledge_Blind_Spot_diseases": int((cross_df["n_models_knowledge_blind_spot"] == k).sum()),
                "Low_DKS_Combined_diseases": int((cross_df["n_models_low_dks"] == k).sum()),
                "High_DKS_Combined_diseases": int((cross_df["n_models_high_dks"] == k).sum()),
                "Gene_F1_Zero_diseases": int((cross_df["n_models_gene_zero"] == k).sum()),
                "Gene_Any_Hit_diseases": int((cross_df["n_models_gene_hit"] == k).sum()),
            }
        )
    consensus_df = pd.DataFrame(consensus_rows)

    # Pooled DKS summary by model
    pooled_summary = pd.DataFrame(
        [
            {
                "model": MODEL_LABELS[s],
                "pooled_dks_mean": float(model_dfs[s]["dks_pooled_balanced"].mean()),
                "pooled_dks_median": float(model_dfs[s]["dks_pooled_balanced"].median()),
                "pooled_dks_std": float(model_dfs[s]["dks_pooled_balanced"].std()),
                "pct_above_pooled_median": float((model_dfs[s]["dks_pooled_balanced"] >= np.median(pooled_bal)).mean() * 100.0),
            }
            for s in MODELS
        ]
    )

    # Save 3 clean workbooks to code/summary_metrics/
    perf_df = pd.DataFrame(summaries)
    loadings_df = pd.DataFrame(loadings_rows)
    state_dist_df = pd.DataFrame(state_dist_rows)
    quartile_df = pd.DataFrame(quartile_rows)

    atomic_save_sheets(
        {
            "overall_performance": perf_df,
            "ppl_quartiles_vs_dks": quartile_df,
            "pca_loadings": loadings_df,
            "state_distributions": state_dist_df,
            "pooled_dks_summary": pooled_summary,
        },
        SUMMARY_DIR / "all_models_performance_metrics.xlsx",
    )

    dks_sheets = {slug: model_dfs[slug] for slug in MODELS}
    dks_sheets["pca_loadings"] = loadings_df
    dks_sheets["state_distributions"] = state_dist_df
    atomic_save_sheets(dks_sheets, SUMMARY_DIR / "all_models_dks_and_states.xlsx")

    univ_stable = cross_df[cross_df["n_models_stable_knowledge"] == 4].sort_values("mean_dks_pooled", ascending=False)
    univ_blind = cross_df[cross_df["n_models_knowledge_blind_spot"] == 4].sort_values("mean_dks_pooled", ascending=True)
    univ_halluc = cross_df[cross_df["n_models_confident_hallucination"] == 4].sort_values("mean_dks_pooled", ascending=True)
    univ_low_dks = cross_df[cross_df["n_models_low_dks"] == 4].sort_values("mean_dks_pooled", ascending=True)
    univ_gene_zero = cross_df[cross_df["n_models_gene_zero"] == 4].sort_values("mean_dks_pooled", ascending=True)

    atomic_save_sheets(
        {
            "consensus_counts": consensus_df,
            "dks_spearman_corr": dks_corr.reset_index().rename(columns={"index": "model"}),
            "ppl_spearman_corr": ppl_corr.reset_index().rename(columns={"index": "model"}),
            "gene_ppl_spearman_corr": gene_ppl_corr.reset_index().rename(columns={"index": "model"}),
            "phen_f1_spearman_corr": phen_f1_corr.reset_index().rename(columns={"index": "model"}),
            "gene_f1_spearman_corr": gene_f1_corr.reset_index().rename(columns={"index": "model"}),
            "universal_gene_zero_4of4": univ_gene_zero.head(500),
            "universal_stable_4of4": univ_stable.head(500),
            "universal_blind_spot_4of4": univ_blind.head(500),
            "universal_conf_halluc_4of4": univ_halluc.head(500),
            "all_diseases_cross_model": cross_df,
        },
        SUMMARY_DIR / "cross_model_comparison.xlsx",
    )

    # Print crisp console digest
    print("\n=== 1. PPL vs DKS Correlation (Spearman rho) & PCA Gene Dominance ===")
    for s in summaries:
        print(
            f"{s['model_label']:20s} | rho(PPL, DKS_bal)={s['spearman_ppl_vs_dks_balanced']:+.4f} "
            f"(p={s['spearman_ppl_vs_dks_balanced_p']:.2e}) | "
            f"rho(PPL, DKS_pca12)={s['spearman_ppl_vs_dks_pca12']:+.4f} | "
            f"rho(PhenPPL, PhenDKS)={s['spearman_phen_ppl_vs_phen_dks']:+.4f} | "
            f"rho(GenePPL, GeneDKS)={s['spearman_gene_ppl_vs_gene_dks']:+.4f} | "
            f"PCA12_gene_share={s['pca12_gene_variance_share']*100:.1f}%"
        )

    print("\n=== 2. Pooled Balanced DKS (Shared Scale Across All 4 Models) ===")
    print(pooled_summary.to_string(index=False))

    print("\n=== 3. Balanced PPL-DKS State Distributions (%) ===")
    piv = state_dist_df[state_dist_df["scheme"] == "Balanced_DKS"].pivot(
        index="model", columns="knowledge_state", values="percent"
    )[STATE_ORDER]
    print(piv.to_string())

    print("\n=== 4. PPL Quartile Q1->Q4 Mean Balanced DKS ===")
    qpiv = quartile_df.pivot(index="model", columns="ppl_quartile", values="dks_balanced_mean")[q_labels]
    print(qpiv.round(4).to_string())

    print("\n=== 5. Cross-Model Spearman Correlation: Balanced DKS ===")
    print(dks_corr.round(3).to_string())

    print("\n=== 6. Cross-Model Spearman Correlation: Overall PPL ===")
    print(ppl_corr.round(3).to_string())

    print("\n=== 6b. Cross-Model Spearman Correlation: Gene PPL ===")
    print(gene_ppl_corr.round(3).to_string())
    print(f"MONDO mapped diseases: {(cross_df['MONDO_id'] != '').sum():,}/{len(cross_df):,}")

    n_total = len(cross_df)
    print(f"\n=== 7. Cross-Model Consensus Counts (out of {n_total:,} rare diseases) ===")
    print(consensus_df.to_string(index=False))
    print(f"\n4/4 Universal Stable Knowledge       : {len(univ_stable):,} ({len(univ_stable)/n_total*100:.2f}%)")
    print(f"4/4 Universal Knowledge Blind Spot   : {len(univ_blind):,} ({len(univ_blind)/n_total*100:.2f}%)")
    print(f"4/4 Universal Confident Hallucination: {len(univ_halluc):,} ({len(univ_halluc)/n_total*100:.2f}%)")
    print(f"4/4 Universal Low-DKS (All 4 Fail)   : {len(univ_low_dks):,} ({len(univ_low_dks)/n_total*100:.2f}%)")
    print(f"4/4 Universal High-DKS (All 4 Know)  : {int((cross_df['n_models_high_dks']==4).sum()):,} ({(cross_df['n_models_high_dks']==4).mean()*100:.2f}%)")
    print(f"4/4 Shared Gene Blind Spot (F1 == 0) : {len(univ_gene_zero):,} ({len(univ_gene_zero)/n_total*100:.2f}%)")
    print(f"4/4 Shared Gene Hit (F1 > 0)         : {int((cross_df['n_models_gene_hit']==4).sum()):,} ({(cross_df['n_models_gene_hit']==4).mean()*100:.2f}%)")

    print("\nTop 5 Universal Stable Knowledge (4/4):", list(univ_stable["disease_name"].head(5)))
    print("Top 5 Universal Blind Spot (4/4):", list(univ_blind["disease_name"].head(5)))
    print("Top 5 Universal Confident Hallucination (4/4):", list(univ_halluc["disease_name"].head(5)))
    print("\nSaved summary workbooks to:", SUMMARY_DIR)


if __name__ == "__main__":
    main()
