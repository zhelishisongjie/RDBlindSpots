"""Multivariable disease meta-feature attribution analysis across all 4 LLMs.

Quantifies what intrinsic disease characteristics drive:
  1. Knowledge mastery (Balanced DKS, Phenotype DKS, Gene DKS)
  2. Generation uncertainty (Overall PPL, Phenotype PPL, Gene PPL)
  3. Systemic 4/4 consensus knowledge gaps vs. Stable Knowledge
  4. Confident Hallucination vs. Knowledge Blind Spot (within Low-DKS diseases!)

Outputs:
  - `code/summary_metrics/disease_feature_attribution.xlsx`
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

import sys
SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
from stats_utils import delong_roc_ci  # noqa: E402
DATA_DIR = REPO_ROOT / "data"
SUMMARY_DIR = DATA_DIR / "summary_metrics"

META_CSV = DATA_DIR / "benchmarks" / "disease_meta_features.csv"
CROSS_XLSX = SUMMARY_DIR / "cross_model_comparison.xlsx"
DKS_XLSX = SUMMARY_DIR / "all_models_dks_and_states.xlsx"

MODELS = ["deepseek-v4-flash", "kimi-k3.1-pro", "llama-4-maverick", "qwen4-max"]
MODEL_LABELS = {
    "deepseek-v4-flash": "DeepSeek-V4.1-Flash",
    "kimi-k3.1-pro": "KIMI-k3.1-pro",
    "llama-4-maverick": "Llama 4 Maverick",
    "qwen4-max": "Qwen4-max",
}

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


def engineer_features(meta: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = meta.copy()
    df["log_disease_pubmed"] = np.log1p(df["disease_pubmed_count"].fillna(0))
    df["log_disease_pubmed_5y"] = np.log1p(df["disease_pubmed_recent_5y"].fillna(0))
    df["log_hpo_curated_pmids"] = np.log1p(df["hpo_curated_pmid_count"].fillna(0))
    df["log_gene_pubmed"] = np.log1p(df["gene_pubmed_count_max"].fillna(0))
    df["log_gold_phenotypes"] = np.log1p(df["gold_phenotype_count"].fillna(0))
    df["log_gold_genes"] = np.log1p(df["gold_gene_count"].fillna(0))
    df["log_mondo_synonyms"] = np.log1p(df["mondo_synonym_count"].fillna(0))
    df["is_omim"] = (df["source_registry"] == "OMIM").astype(float)
    df["subtype_number_filled"] = df["subtype_number"].fillna(0.0)
    df["log_subtype_number"] = np.log1p(df["subtype_number_filled"])

    feature_cols = [
        "log_disease_pubmed",
        "log_disease_pubmed_5y",
        "disease_recent_5y_ratio",
        "disease_first_pub_year",
        "disease_latest_pub_year",
        "hpo_first_curation_year",
        "log_hpo_curated_pmids",
        "log_gene_pubmed",
        "log_gold_phenotypes",
        "mean_hpo_depth",
        "mean_hpo_ic",
        "n_organ_systems",
        "log_gold_genes",
        "is_numbered_subtype",
        "log_subtype_number",
        "name_word_count",
        "log_mondo_synonyms",
        "orphanet_prevalence_rank",
        "is_omim",
    ]
    return df, feature_cols


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    min_val = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        min_val = min(min_val, val)
        adj[i] = min_val
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def main() -> None:
    meta_raw = pd.read_csv(META_CSV, encoding="utf-8-sig")
    cross_df = pd.read_excel(CROSS_XLSX, sheet_name="all_diseases_cross_model")
    model_dfs = {slug: pd.read_excel(DKS_XLSX, sheet_name=slug) for slug in MODELS}

    meta, feature_cols = engineer_features(meta_raw)
    assert len(meta) == len(cross_df)

    # Merge key consensus targets onto meta
    df = meta.copy()
    df["mean_dks_pooled"] = cross_df["mean_dks_pooled"].values
    df["n_models_low_dks"] = cross_df["n_models_low_dks"].values
    df["n_models_high_dks"] = cross_df["n_models_high_dks"].values
    df["n_models_gene_zero"] = cross_df["n_models_gene_zero"].values
    df["n_models_gene_hit"] = cross_df["n_models_gene_hit"].values
    df["n_models_stable"] = cross_df["n_models_stable_knowledge"].values
    df["n_models_blind_spot"] = cross_df["n_models_knowledge_blind_spot"].values
    df["n_models_conf_halluc"] = cross_df["n_models_confident_hallucination"].values
    for slug in MODELS:
        mdf = model_dfs[slug]
        df[f"{slug}_dks_bal"] = mdf["dks_balanced"].values
        df[f"{slug}_phen_dks"] = mdf["phen_dks"].values
        df[f"{slug}_gene_dks"] = mdf["gene_dks"].values
        df[f"{slug}_ppl"] = mdf["overall_corpus_ppl"].values
        df[f"{slug}_phen_ppl"] = mdf["phenotype_corpus_ppl"].values
        df[f"{slug}_gene_ppl"] = mdf["gene_corpus_ppl"].values
        df[f"{slug}_state"] = mdf["state_balanced"].values

    # 1. Univariate Spearman correlations across all 4 models + 4-model mean
    corr_rows = []
    targets = [
        ("4-Model Mean Pooled DKS", "mean_dks_pooled"),
        ("DeepSeek DKS_bal", "deepseek-v4-flash_dks_bal"),
        ("KIMI DKS_bal", "kimi-k3.1-pro_dks_bal"),
        ("Llama4 DKS_bal", "llama-4-maverick_dks_bal"),
        ("Qwen4 DKS_bal", "qwen4-max_dks_bal"),
        ("DeepSeek Phen DKS", "deepseek-v4-flash_phen_dks"),
        ("Qwen4 Phen DKS", "qwen4-max_phen_dks"),
        ("DeepSeek Gene DKS", "deepseek-v4-flash_gene_dks"),
        ("KIMI Gene DKS", "kimi-k3.1-pro_gene_dks"),
        ("DeepSeek Overall PPL", "deepseek-v4-flash_ppl"),
        ("KIMI Overall PPL", "kimi-k3.1-pro_ppl"),
        ("Llama4 Overall PPL", "llama-4-maverick_ppl"),
        ("Qwen4 Overall PPL", "qwen4-max_ppl"),
        ("KIMI Gene PPL", "kimi-k3.1-pro_gene_ppl"),
        ("Qwen4 Gene PPL", "qwen4-max_gene_ppl"),
    ]
    for feat in feature_cols:
        row: dict[str, Any] = {"feature": feat, "n_nonnull": int(df[feat].notna().sum())}
        for tlabel, tcol in targets:
            sub = df[[feat, tcol]].dropna()
            if len(sub) < 30 or sub[feat].nunique() < 2:
                rho, pv = np.nan, np.nan
            else:
                rho, pv = spearmanr(sub[feat], sub[tcol])
            row[f"rho_{tlabel}"] = float(rho)
            row[f"p_{tlabel}"] = float(pv)
        corr_rows.append(row)
    corr_df = pd.DataFrame(corr_rows)
    corr_df["fdr_4model_mean_dks"] = bh_fdr(corr_df["p_4-Model Mean Pooled DKS"].fillna(1.0).values)
    corr_df = corr_df.sort_values("rho_4-Model Mean Pooled DKS", key=lambda s: s.abs(), ascending=False)

    # 2. Multivariable modeling: Predict 4-Model Mean Pooled DKS (and each individual model's DKS!)
    # Use core features with >=85% coverage (drop orphanet_prevalence_rank from full-N model; evaluate separately in prevalence subset)
    core_feats = [
        "log_disease_pubmed",
        "log_disease_pubmed_5y",
        "disease_first_pub_year",
        "hpo_first_curation_year",
        "log_hpo_curated_pmids",
        "log_gene_pubmed",
        "log_gold_phenotypes",
        "mean_hpo_depth",
        "mean_hpo_ic",
        "n_organ_systems",
        "log_gold_genes",
        "is_numbered_subtype",
        "log_subtype_number",
        "name_word_count",
        "log_mondo_synonyms",
        "is_omim",
    ]

    # (a) Cross-validated HistGradientBoostingRegressor + Permutation Importance
    X_full = df[core_feats].copy()
    cv_reg_rows = []
    perm_imp_rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for label, col in [
        ("4-Model Mean Pooled DKS", "mean_dks_pooled"),
        ("DeepSeek-V4.1-Flash", "deepseek-v4-flash_dks_bal"),
        ("KIMI-k3.1-pro", "kimi-k3.1-pro_dks_bal"),
        ("Llama 4 Maverick", "llama-4-maverick_dks_bal"),
        ("Qwen4-max", "qwen4-max_dks_bal"),
    ]:
        y = df[col].values
        reg = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=300, random_state=42)
        preds = cross_val_predict(reg, X_full, y, cv=kf)
        r2 = r2_score(y, preds)
        rho_cv, _ = spearmanr(y, preds)
        cv_reg_rows.append({"target": label, "cv5_r2": r2, "cv5_spearman_rho": rho_cv})

        # Genuine 5-fold cross-validated (out-of-fold) permutation importance
        fold_pis = []
        for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X_full)):
            reg_f = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=300, random_state=42)
            reg_f.fit(X_full.iloc[tr_idx], y[tr_idx])
            pi_f = permutation_importance(
                reg_f, X_full.iloc[va_idx], y[va_idx], n_repeats=10, random_state=42 + fold_idx, scoring="r2"
            )
            fold_pis.append(pi_f.importances_mean)
        mean_pi = np.mean(fold_pis, axis=0)

        X_imp = X_full.fillna(X_full.median())
        X_std = StandardScaler().fit_transform(X_imp)
        y_std = (y - y.mean()) / y.std()
        # Closed-form Ridge via numpy.linalg.solve (avoids scipy LAPACK DLL issue on Windows)
        n_feat = X_std.shape[1]
        ridge_coef = np.linalg.solve(X_std.T @ X_std + 10.0 * np.eye(n_feat), X_std.T @ y_std)
        for i, f in enumerate(core_feats):
            perm_imp_rows.append(
                {
                    "target": label,
                    "feature": f,
                    "hgb_perm_importance_r2": float(mean_pi[i]),
                    "ridge_std_beta": float(ridge_coef[i]),
                }
            )

    cv_reg_df = pd.DataFrame(cv_reg_rows)
    perm_imp_df = pd.DataFrame(perm_imp_rows)

    # (b) Binary classification 1:
    # PRIMARY (full-catalog 1-vs-Rest, N = 7,559, zero spectrum bias): 4/4 Gene F1 == 0 vs all remaining diseases
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_gz_full = (df["n_models_gene_zero"] == 4).astype(int).values
    clf_gz_full = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=300, random_state=42)
    prob_gz_full = cross_val_predict(clf_gz_full, df[core_feats], y_gz_full, cv=skf, method="predict_proba")[:, 1]
    auc_gz_full, se_gz_full, ci_lo_gz_full, ci_hi_gz_full = delong_roc_ci(y_gz_full, prob_gz_full)
    ap_gz_full = float(average_precision_score(y_gz_full, prob_gz_full))

    # Logistic regression 1-vs-Rest on full 7,559 diseases (keeping full 16-feature set)
    X_full_imp = df[core_feats].fillna(df[core_feats].median())
    X_full_std = StandardScaler().fit_transform(X_full_imp)
    prob_gz_lr = cross_val_predict(LogisticRegression(max_iter=1000), X_full_std, y_gz_full, cv=skf, method="predict_proba")[:, 1]
    auc_gz_lr, se_gz_lr, ci_lo_gz_lr, ci_hi_gz_lr = delong_roc_ci(y_gz_full, prob_gz_lr)
    ap_gz_lr = float(average_precision_score(y_gz_full, prob_gz_lr))

    lr_gz_full = LogisticRegression(max_iter=1000).fit(X_full_std, y_gz_full)
    # Approximate Wald 95% CI from Fisher information matrix
    p_hat = lr_gz_full.predict_proba(X_full_std)[:, 1]
    w_diag = p_hat * (1.0 - p_hat)
    X_des = np.column_stack([np.ones(len(X_full_std)), X_full_std])
    fim = (X_des.T * w_diag) @ X_des + np.diag([0.0] + [1.0] * len(core_feats))
    cov_lr = np.linalg.inv(fim)
    se_lr = np.sqrt(np.diag(cov_lr)[1:])
    coef_gz = lr_gz_full.coef_[0]
    or_gz_full_df = pd.DataFrame(
        {
            "feature": core_feats,
            "log_odds_per_SD": coef_gz,
            "se_log_odds": se_lr,
            "odds_ratio_per_SD": np.exp(coef_gz),
            "or_ci_low": np.exp(coef_gz - 1.96 * se_lr),
            "or_ci_high": np.exp(coef_gz + 1.96 * se_lr),
        }
    ).sort_values("odds_ratio_per_SD", ascending=False)

    # Sensitivity 1 (full-catalog 1-vs-Rest): 4/4 Low-DKS vs Rest (N = 7,559)
    y_ld_full = (df["n_models_low_dks"] == 4).astype(int).values
    clf_ld_full = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=300, random_state=42)
    prob_ld_full = cross_val_predict(clf_ld_full, df[core_feats], y_ld_full, cv=skf, method="predict_proba")[:, 1]
    auc_ld_full, _, ci_lo_ld_full, ci_hi_ld_full = delong_roc_ci(y_ld_full, prob_ld_full)
    ap_ld_full = float(average_precision_score(y_ld_full, prob_ld_full))

    # Sensitivity 2 (Supplementary extreme contrast, legacy): 4/4 Universal Low-DKS vs 4/4 Universal High-DKS
    sub_lh = df[(df["n_models_low_dks"] == 4) | (df["n_models_high_dks"] == 4)].copy()
    y_low = (sub_lh["n_models_low_dks"] == 4).astype(int).values
    clf_low = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=300, random_state=42)
    prob_low = cross_val_predict(clf_low, sub_lh[core_feats], y_low, cv=skf, method="predict_proba")[:, 1]
    auroc_low, _, ci_lo_low, ci_hi_low = delong_roc_ci(y_low, prob_low)
    ap_low = float(average_precision_score(y_low, prob_low))

    # Sensitivity 3 (extreme contrast for Gene F1 == 0 vs 4/4 Gene Hit)
    sub_gz_ext = df[(df["n_models_gene_zero"] == 4) | (df["n_models_gene_hit"] == 4)].copy()
    y_gz_ext = (sub_gz_ext["n_models_gene_zero"] == 4).astype(int).values
    prob_gz_ext = cross_val_predict(
        HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=300, random_state=42),
        sub_gz_ext[core_feats], y_gz_ext, cv=skf, method="predict_proba"
    )[:, 1]
    auc_gz_ext, _, ci_lo_gz_ext, ci_hi_gz_ext = delong_roc_ci(y_gz_ext, prob_gz_ext)
    ap_gz_ext = float(average_precision_score(y_gz_ext, prob_gz_ext))

    blindspot_cls_df = pd.DataFrame([
        {
            "task": "Primary: 4/4 Gene F1 == 0 vs Rest (Full Catalog 1-vs-Rest)",
            "model": "HistGradientBoosting (5-fold CV)",
            "n_total": len(df),
            "n_positive": int(y_gz_full.sum()),
            "prevalence": float(y_gz_full.mean()),
            "cv5_auroc": auc_gz_full,
            "auroc_ci_low": ci_lo_gz_full,
            "auroc_ci_high": ci_hi_gz_full,
            "cv5_auprc": ap_gz_full,
        },
        {
            "task": "Primary: 4/4 Gene F1 == 0 vs Rest (Full Catalog 1-vs-Rest)",
            "model": "LogisticRegression (5-fold CV)",
            "n_total": len(df),
            "n_positive": int(y_gz_full.sum()),
            "prevalence": float(y_gz_full.mean()),
            "cv5_auroc": auc_gz_lr,
            "auroc_ci_low": ci_lo_gz_lr,
            "auroc_ci_high": ci_hi_gz_lr,
            "cv5_auprc": ap_gz_lr,
        },
        {
            "task": "Sensitivity: 4/4 Low-DKS vs Rest (Full Catalog 1-vs-Rest)",
            "model": "HistGradientBoosting (5-fold CV)",
            "n_total": len(df),
            "n_positive": int(y_ld_full.sum()),
            "prevalence": float(y_ld_full.mean()),
            "cv5_auroc": auc_ld_full,
            "auroc_ci_low": ci_lo_ld_full,
            "auroc_ci_high": ci_hi_ld_full,
            "cv5_auprc": ap_ld_full,
        },
        {
            "task": "Supplementary Extreme Contrast: 4/4 Low-DKS vs 4/4 High-DKS",
            "model": "HistGradientBoosting (5-fold CV)",
            "n_total": len(sub_lh),
            "n_positive": int(y_low.sum()),
            "prevalence": float(y_low.mean()),
            "cv5_auroc": auroc_low,
            "auroc_ci_low": ci_lo_low,
            "auroc_ci_high": ci_hi_low,
            "cv5_auprc": ap_low,
        },
        {
            "task": "Supplementary Extreme Contrast: 4/4 Gene F1 == 0 vs 4/4 Gene Hit",
            "model": "HistGradientBoosting (5-fold CV)",
            "n_total": len(sub_gz_ext),
            "n_positive": int(y_gz_ext.sum()),
            "prevalence": float(y_gz_ext.mean()),
            "cv5_auroc": auc_gz_ext,
            "auroc_ci_low": ci_lo_gz_ext,
            "auroc_ci_high": ci_hi_gz_ext,
            "cv5_auprc": ap_gz_ext,
        },
    ])

    # Standardized Logistic Regression Odds Ratios for legacy 4/4 Low-DKS vs 4/4 High-DKS (Supplementary)
    X_lh_imp = sub_lh[core_feats].fillna(sub_lh[core_feats].median())
    X_lh_std = StandardScaler().fit_transform(X_lh_imp)
    lr_low = LogisticRegression(max_iter=1000).fit(X_lh_std, y_low)
    or_low_df = pd.DataFrame(
        {
            "feature": core_feats,
            "log_odds_per_SD": lr_low.coef_[0],
            "odds_ratio_per_SD": np.exp(lr_low.coef_[0]),
        }
    ).sort_values("odds_ratio_per_SD", ascending=False)

    # (c) Binary classification 2: What distinguishes Confident Hallucination vs Knowledge Blind Spot (within Low-DKS)?
    # Run per model AND on 4/4 Universal Confident Hallucination (162) vs 4/4 Universal Blind Spot (308)!
    ch_vs_bs_rows = []
    for slug in MODELS:
        sub_m = df[df[f"{slug}_state"].isin(["Confident Hallucination", "Knowledge Blind Spot"])].copy()
        y_ch = (sub_m[f"{slug}_state"] == "Confident Hallucination").astype(int).values
        clf_ch = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200, random_state=42)
        prob_ch = cross_val_predict(clf_ch, sub_m[core_feats], y_ch, cv=skf, method="predict_proba")[:, 1]
        auroc_ch = roc_auc_score(y_ch, prob_ch)

        X_m_imp = sub_m[core_feats].fillna(sub_m[core_feats].median())
        X_m_std = StandardScaler().fit_transform(X_m_imp)
        lr_ch = LogisticRegression(max_iter=1000).fit(X_m_std, y_ch)
        for f, coef in zip(core_feats, lr_ch.coef_[0]):
            med_ch = sub_m.loc[y_ch == 1, f].median()
            med_bs = sub_m.loc[y_ch == 0, f].median()
            ch_vs_bs_rows.append(
                {
                    "model": MODEL_LABELS[slug],
                    "n_CH": int((y_ch == 1).sum()),
                    "n_BS": int((y_ch == 0).sum()),
                    "cv5_auroc_CH_vs_BS": auroc_ch,
                    "feature": f,
                    "median_CH": float(med_ch),
                    "median_BS": float(med_bs),
                    "log_odds_CH_per_SD": float(coef),
                    "odds_ratio_CH_per_SD": float(np.exp(coef)),
                }
            )
    # Also 4/4 Universal CH vs 4/4 Universal BS
    sub_u = df[(df["n_models_conf_halluc"] == 4) | (df["n_models_blind_spot"] == 4)].copy()
    y_uch = (sub_u["n_models_conf_halluc"] == 4).astype(int).values
    clf_uch = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200, random_state=42)
    auroc_uch = roc_auc_score(y_uch, cross_val_predict(clf_uch, sub_u[core_feats], y_uch, cv=skf, method="predict_proba")[:, 1])
    X_u_imp = sub_u[core_feats].fillna(sub_u[core_feats].median())
    lr_uch = LogisticRegression(max_iter=1000).fit(StandardScaler().fit_transform(X_u_imp), y_uch)
    for f, coef in zip(core_feats, lr_uch.coef_[0]):
        ch_vs_bs_rows.append(
            {
                "model": "4/4 Universal Consensus",
                "n_CH": int((y_uch == 1).sum()),
                "n_BS": int((y_uch == 0).sum()),
                "cv5_auroc_CH_vs_BS": auroc_uch,
                "feature": f,
                "median_CH": float(sub_u.loc[y_uch == 1, f].median()),
                "median_BS": float(sub_u.loc[y_uch == 0, f].median()),
                "log_odds_CH_per_SD": float(coef),
                "odds_ratio_CH_per_SD": float(np.exp(coef)),
            }
        )
    ch_vs_bs_df = pd.DataFrame(ch_vs_bs_rows)

    # 3. Stratified Subgroup Tables (Publication-ready!)
    def make_subgroup_table(series: pd.Series, group_name: str, order: list[str] | None = None) -> pd.DataFrame:
        tmp = df.copy()
        tmp["_grp"] = series
        groups = order if order is not None else list(tmp["_grp"].value_counts().index)
        rows = []
        for g in groups:
            sub = tmp[tmp["_grp"] == g]
            if len(sub) == 0:
                continue
            rows.append(
                {
                    "stratification": group_name,
                    "subgroup": str(g),
                    "n_diseases": len(sub),
                    "mean_dks_pooled": float(sub["mean_dks_pooled"].mean()),
                    "pct_4of4_gene_zero": float((sub["n_models_gene_zero"] == 4).mean() * 100.0),
                    "pct_4of4_gene_hit": float((sub["n_models_gene_hit"] == 4).mean() * 100.0),
                    "pct_4of4_low_dks": float((sub["n_models_low_dks"] == 4).mean() * 100.0),
                    "pct_4of4_high_dks": float((sub["n_models_high_dks"] == 4).mean() * 100.0),
                    "pct_4of4_conf_halluc": float((sub["n_models_conf_halluc"] == 4).mean() * 100.0),
                    "pct_4of4_blind_spot": float((sub["n_models_blind_spot"] == 4).mean() * 100.0),
                    "pct_4of4_stable": float((sub["n_models_stable"] == 4).mean() * 100.0),
                    "median_disease_pubmed": float(sub["disease_pubmed_count"].median()),
                    "median_gene_pubmed": float(sub["gene_pubmed_count_max"].median()),
                    "median_gold_phenotypes": float(sub["gold_phenotype_count"].median()),
                }
            )
        return pd.DataFrame(rows)

    # 3a. Discovery era
    era = pd.cut(
        df["disease_first_pub_year"],
        bins=[1800, 1989, 1999, 2009, 2019, 2027],
        labels=["<=1989", "1990-1999", "2000-2009", "2010-2019", "2020-2026"],
    ).astype("object").fillna("Unknown")
    tbl_era = make_subgroup_table(era, "Discovery_Era", ["<=1989", "1990-1999", "2000-2009", "2010-2019", "2020-2026", "Unknown"])

    # 3b. Disease PubMed volume
    pub_bin = pd.cut(
        df["disease_pubmed_count"],
        bins=[-1, 0, 9, 49, 199, 999, 10_000_000],
        labels=["0", "1-9", "10-49", "50-199", "200-999", "1,000+"],
    ).astype("object")
    tbl_pub = make_subgroup_table(pub_bin, "Disease_PubMed_Count", ["0", "1-9", "10-49", "50-199", "200-999", "1,000+"])

    # 3c. Numbered subtype tiers
    def sub_tier(row: pd.Series) -> str:
        if row["is_numbered_subtype"] == 0:
            return "Non-numbered disease"
        n = row["subtype_number"]
        if pd.isna(n) or n <= 3:
            return "Numbered subtype (1-3)"
        if n <= 10:
            return "Numbered subtype (4-10)"
        if n <= 30:
            return "Numbered subtype (11-30)"
        return "Numbered subtype (>30)"

    tbl_sub = make_subgroup_table(
        df.apply(sub_tier, axis=1),
        "Numbered_Subtype_Tier",
        ["Non-numbered disease", "Numbered subtype (1-3)", "Numbered subtype (4-10)", "Numbered subtype (11-30)", "Numbered subtype (>30)"],
    )

    # 3d. Orphanet prevalence
    tbl_prev = make_subgroup_table(
        df["orphanet_prevalence_class"],
        "Orphanet_Prevalence",
        ["<1 / 1 000 000", "1-9 / 1 000 000", "1-9 / 100 000", "1-5 / 10 000", ">1 / 1 000", "Unknown"],
    )

    # 3e. Primary organ system (top 14 systems)
    top_sys = list(df["primary_organ_system"].value_counts().head(14).index)
    tbl_sys = make_subgroup_table(df["primary_organ_system"], "Primary_Organ_System", top_sys).sort_values("mean_dks_pooled")

    # 3f. Mode of inheritance
    top_inh = ["Autosomal dominant", "Autosomal recessive", "X-linked", "Mitochondrial", "Multiple/Mixed", "Unspecified"]
    tbl_inh = make_subgroup_table(df["mode_of_inheritance"], "Mode_of_Inheritance", top_inh)

    # 3g. 4/4 Consensus State feature profile (4/4 Stable vs 4/4 Unstable vs 4/4 CH vs 4/4 BS)
    consensus_label = pd.Series("Mixed across models", index=df.index)
    consensus_label[df["n_models_stable"] == 4] = "4/4 Stable Knowledge"
    consensus_label[df["n_models_conf_halluc"] == 4] = "4/4 Confident Hallucination"
    consensus_label[df["n_models_blind_spot"] == 4] = "4/4 Knowledge Blind Spot"
    consensus_label[df["n_models_low_dks"] == 4] = consensus_label[df["n_models_low_dks"] == 4]  # keep specific 4/4 CH & BS

    cons_prof_rows = []
    profile_feats = [
        "disease_pubmed_count",
        "disease_pubmed_recent_5y",
        "disease_first_pub_year",
        "hpo_first_curation_year",
        "hpo_curated_pmid_count",
        "gene_pubmed_count_max",
        "gold_phenotype_count",
        "mean_hpo_depth",
        "mean_hpo_ic",
        "n_organ_systems",
        "is_numbered_subtype",
        "subtype_number",
        "mondo_synonym_count",
        "orphanet_prevalence_rank",
    ]
    for grp_name, mask in [
        ("4/4 Gene Hit (Shared Mastery)", df["n_models_gene_hit"] == 4),
        ("4/4 Gene F1 == 0 (Shared Blind Spot)", df["n_models_gene_zero"] == 4),
        ("4/4 High-DKS (median split)", df["n_models_high_dks"] == 4),
        ("4/4 Low-DKS (median split)", df["n_models_low_dks"] == 4),
        ("4/4 Stable Knowledge", df["n_models_stable"] == 4),
        ("4/4 Confident Hallucination", df["n_models_conf_halluc"] == 4),
        ("4/4 Knowledge Blind Spot", df["n_models_blind_spot"] == 4),
    ]:
        sub = df[mask]
        rec = {"group": grp_name, "n": len(sub)}
        for pf in profile_feats:
            if pf == "is_numbered_subtype":
                rec[f"{pf}_pct"] = round(float(sub[pf].mean() * 100.0), 2)
            else:
                rec[f"{pf}_median"] = float(sub[pf].median())
        cons_prof_rows.append(rec)
    cons_prof_df = pd.DataFrame(cons_prof_rows)

    # Save everything cleanly
    out_path = SUMMARY_DIR / "disease_feature_attribution.xlsx"
    atomic_save_sheets(
        {
            "univariate_spearman": corr_df,
            "cv_model_performance": cv_reg_df,
            "blindspot_cls_performance": blindspot_cls_df,
            "multivar_importance_beta": perm_imp_df,
            "or_4of4_gene_zero_1vsrest": or_gz_full_df,
            "or_4of4_low_vs_high_dks": or_low_df,
            "ch_vs_bs_drivers": ch_vs_bs_df,
            "consensus_group_profiles": cons_prof_df,
            "subgroup_discovery_era": tbl_era,
            "subgroup_pubmed_volume": tbl_pub,
            "subgroup_numbered_subtype": tbl_sub,
            "subgroup_prevalence": tbl_prev,
            "subgroup_organ_system": tbl_sys,
            "subgroup_inheritance": tbl_inh,
        },
        out_path,
    )

    # Print crisp executive digest
    print("\n=== 1. TOP UNIVARIATE CORRELATIONS WITH 4-MODEL MEAN POOLED DKS ===")
    print(
        corr_df[
            [
                "feature",
                "n_nonnull",
                "rho_4-Model Mean Pooled DKS",
                "rho_DeepSeek DKS_bal",
                "rho_KIMI DKS_bal",
                "rho_Llama4 DKS_bal",
                "rho_Qwen4 DKS_bal",
                "fdr_4model_mean_dks",
            ]
        ]
        .head(15)
        .round(4)
        .to_string(index=False)
    )

    print("\n=== 2. 5-FOLD CV PREDICTABILITY OF KNOWLEDGE MASTERY FROM DISEASE FEATURES ALONE ===")
    print(cv_reg_df.round(4).to_string(index=False))
    print("\n=== 2B. FULL-CATALOG 1-VS-REST & EXTREME-CONTRAST BLIND-SPOT CLASSIFICATION ===")
    print(blindspot_cls_df.round(4).to_string(index=False))

    print("\n=== 3. TOP MULTIVARIABLE DRIVERS (4-Model Mean Pooled DKS) ===")
    top_mv = perm_imp_df[perm_imp_df["target"] == "4-Model Mean Pooled DKS"].sort_values("hgb_perm_importance_r2", ascending=False)
    print(top_mv.head(12).round(4).to_string(index=False))

    print("\n=== 4. CONFIDENT HALLUCINATION vs KNOWLEDGE BLIND SPOT (WITHIN LOW-DKS) ===")
    for m_label in ["DeepSeek-V4.1-Flash", "KIMI-k3.1-pro", "Llama 4 Maverick", "Qwen4-max", "4/4 Universal Consensus"]:
        sub_c = ch_vs_bs_df[ch_vs_bs_df["model"] == m_label].sort_values("log_odds_CH_per_SD", key=lambda s: s.abs(), ascending=False)
        au = sub_c["cv5_auroc_CH_vs_BS"].iloc[0]
        top3 = ", ".join(f"{r.feature}(OR={r.odds_ratio_CH_per_SD:.2f})" for r in sub_c.head(4).itertuples())
        print(f"  {m_label:24s} | AUROC={au:.4f} | top drivers: {top3}")

    print("\n=== 5. SUBGROUP HIGHLIGHTS ===")
    print("\n-- By Discovery Era --")
    print(tbl_era[["subgroup", "n_diseases", "mean_dks_pooled", "pct_4of4_low_dks", "pct_4of4_high_dks"]].round(3).to_string(index=False))
    print("\n-- By Disease PubMed Volume --")
    print(tbl_pub[["subgroup", "n_diseases", "mean_dks_pooled", "pct_4of4_low_dks", "pct_4of4_high_dks"]].round(3).to_string(index=False))
    print("\n-- By Numbered Subtype Tier --")
    print(tbl_sub[["subgroup", "n_diseases", "mean_dks_pooled", "pct_4of4_low_dks", "pct_4of4_conf_halluc", "pct_4of4_blind_spot"]].round(3).to_string(index=False))
    print("\n-- By Orphanet Prevalence --")
    print(tbl_prev[["subgroup", "n_diseases", "mean_dks_pooled", "pct_4of4_low_dks", "pct_4of4_high_dks"]].round(3).to_string(index=False))
    print("\n-- By Primary Organ System (Worst -> Best) --")
    print(tbl_sys[["subgroup", "n_diseases", "mean_dks_pooled", "pct_4of4_low_dks"]].round(3).to_string(index=False))
    print("\n-- 4/4 Consensus Profiles --")
    print(cons_prof_df.round(2).to_string(index=False))
    print(f"\nSaved full attribution workbook to: {out_path}")


if __name__ == "__main__":
    main()
