"""Pre-diagnosis gene-level patient risk stratification and two-stage clinical verification.

Evaluates whether a model's own pre-computed upstream knowledge table across 7,559
rare diseases (inverted by gene: recalled diseases + gene perplexity) can stratify
clinical diagnostic failure risk BEFORE diagnosis runs, using only the patient's
candidate variant gene (zero clinical labels, zero post-diagnosis reverse probing,
zero external database lookup required for Stage 1).

Also evaluates the complementary Stage 2 post-diagnosis verification against curated
HPO/OMIM gene-disease annotations (checking whether the model's top-1 predicted
disease is objectively linked to the patient's input variant gene), and honestly
quantifies the boundary on phenotype-only patients without genetic testing (RareBench).

Computes across all 4 LLMs and all 4 external clinical cohorts (N = 4,891):
1. `signal_auroc_comparison`: Case-level Top-1 and Top-10 failure AUROC / AUPRC
   comparing pre-diagnosis gene-level perplexity aggregations (min, mean, median, max),
   pre-diagnosis controls (gene blind spot only, gene disease count, min phenotype
   perplexity, min overall perplexity, HPO/OMIM gene lookup mean perplexity),
   post-diagnosis HPO/OMIM gene consistency check, two-stage combination,
   reference upper bound (true disease gene perplexity), and phenotype-only signals.
2. `known_gene_sensitivity`: AUROC restricted strictly to known genes (n_dis >= 1),
   single-disease genes (n_dis == 1, ruling out any min-of-k sample-size artifact),
   and multi-disease genes (n_dis >= 2).
3. `three_risk_tiers`: Deterministic pre-diagnosis three-tier clinical stratification:
   - Tier 1 (Low risk): Model recalled variant gene in the 7,559-disease audit and
     minimum gene perplexity <= 50th percentile.
   - Tier 2 (Moderate risk): Model recalled variant gene, but minimum gene perplexity
     > 50th percentile.
   - Tier 3 (High risk): Gene blind spot (model never recalled variant gene across
     all 7,559 diseases).
4. `tier_statistical_tests`: Two-sided Mann-Whitney U (MRR) and chi-square / Fisher
   exact tests (Top-1 and Top-10) comparing Tier 1 vs Tier 2, Tier 2 vs Tier 3, and
   Tier 1 vs Tier 3.
5. `two_stage_workflow_summary`: Clinical impact of Stage 1 pre-diagnosis deferral,
   Stage 2 post-diagnosis HPO/OMIM verification, and combined two-stage workflow,
   plus HPO/OMIM match rates within each pre-diagnosis tier and single- vs
   multi-disease gene breakdown after HPO/OMIM verification.
6. `risk_coverage_curve`: Smooth risk-coverage curves (10% to 100% retained cases)
   comparing pre-diagnosis min gene perplexity against min phenotype perplexity,
   min overall perplexity, and gene disease count.

Outputs:
- `code/summary_metrics/inference_time_triage_analysis.xlsx`
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
import sys

DIAGNOSIS_DIR = Path(__file__).resolve().parent
CODE_DIR = DIAGNOSIS_DIR.parent
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
from stats_utils import (  # noqa: E402
    cluster_bootstrap_auroc_ci,
    cluster_bootstrap_diff_ci,
    cluster_bootstrap_mean_ci,
    delong_roc_ci,
    delong_roc_test,
)
RESULTS_ROOT = DIAGNOSIS_DIR / "Results"
KP_RES = CODE_DIR / "knowledge_probing" / "results"
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
OBO_PATH = DIAGNOSIS_DIR / "mondo-260706.obo"
DKS_PATH = SUMMARY_DIR / "all_models_dks_and_states.xlsx"
CONSENSUS_PATH = SUMMARY_DIR / "cross_model_comparison.xlsx"
OUT_PATH = SUMMARY_DIR / "inference_time_triage_analysis.xlsx"

MODELS = [
    ("Qwen4-max", "qwen4-max", "Qwen4-max"),
    ("KIMI-k3.1-pro", "kimi-k3.1-pro", "KIMI-k3.1-pro"),
    ("DeepSeek-V4.1-Flash-1017", "deepseek-v4-flash", "DeepSeek-V4.1-Flash"),
    ("Llama 4 Maverick", "llama-4-maverick", "Llama 4 Maverick"),
]

COHORTS = [
    ("PhenopacketStore", "Phenotype+Gene"),
    ("FGDD", "Phenotype+Gene"),
    ("SHEPHERD_MyGene2", "Phenotype+Gene"),
    ("RareBench", "Phenotype-only"),
]


def parse_mondo_hierarchy_and_xrefs(obo_path: Path):
    parents: dict[str, set[str]] = defaultdict(set)
    children: dict[str, set[str]] = defaultdict(set)
    exact_xref: dict[str, set[str]] = defaultdict(set)
    general_xref: dict[str, set[str]] = defaultdict(set)
    cur_id: str | None = None
    cur_obs = False

    with open(obo_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "[Term]":
                cur_id = None
                cur_obs = False
            elif line.startswith("id: MONDO:"):
                cur_id = line.split("id: ", 1)[1].strip()
            elif cur_id and line == "is_obsolete: true":
                cur_obs = True
            elif cur_id and not cur_obs and line.startswith("is_a: MONDO:"):
                pid = line.split("is_a: ", 1)[1].split()[0].strip()
                parents[cur_id].add(pid)
                children[pid].add(cur_id)
            elif cur_id and not cur_obs and line.startswith("xref: "):
                rest = line.split("xref: ", 1)[1]
                x = rest.split()[0].strip().replace("Orphanet:", "ORPHA:")
                if x.startswith(("OMIM:", "ORPHA:", "OMIMPS:")):
                    general_xref[x].add(cur_id)
                    if "equivalentTo" in rest or "exactMatch" in rest:
                        exact_xref[x].add(cur_id)
    return parents, children, exact_xref, general_xref


def eval_hier1(gold_set: set[str], pred_ids: list[str], parents: dict[str, set[str]], children: dict[str, set[str]]):
    one_hop = set(gold_set)
    for g in gold_set:
        one_hop.update(parents.get(g, set()))
        one_hop.update(children.get(g, set()))
    h1_rank = None
    for idx, pid in enumerate(pred_ids, 1):
        if pid in one_hop:
            h1_rank = idx
            break
    return (
        1 if h1_rank == 1 else 0,
        1 if (h1_rank is not None and h1_rank <= 10) else 0,
        1.0 / h1_rank if h1_rank is not None else 0.0,
    )


def parse_id_set(val: Any) -> set[str]:
    if pd.isna(val):
        return set()
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return set()
    out = set()
    for part in re.split(r"[;,|\s]+", s):
        part = part.strip()
        if part and part.lower() != "nan":
            if re.fullmatch(r"\d+\.0", part):
                part = part[:-2]
            out.add(part)
    return out


def parse_sym_set(val: Any) -> set[str]:
    if pd.isna(val):
        return set()
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return set()
    return {p.strip().upper() for p in re.split(r"[;,|\s]+", s) if p.strip() and p.strip().lower() != "nan"}


def safe_metrics(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float, int]:
    mask = (~pd.isna(y_true)) & (~pd.isna(scores)) & np.isfinite(scores)
    yt = np.asarray(y_true, dtype=int)[mask]
    sc = np.asarray(scores, dtype=float)[mask]
    if len(yt) < 20 or len(np.unique(yt)) < 2:
        return np.nan, np.nan, int(mask.sum())
    return float(roc_auc_score(yt, sc)), float(average_precision_score(yt, sc)), int(mask.sum())


def summarize_tier(sub: pd.DataFrame, total_n: int, with_cluster_ci: bool = False) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {
            "n_cases": 0, "pct_cases": 0.0, "exact_top1": np.nan, "exact_top10": np.nan,
            "exact_mrr": np.nan, "hier1_top1": np.nan, "hier1_top10": np.nan,
            "hier1_mrr": np.nan, "top1_fail_rate": np.nan, "top10_fail_rate": np.nan,
            "omim_match_rate": np.nan,
        }
    t1 = float(sub["Top1_Hit"].mean()) * 100.0
    t10 = float(sub["Top10_Hit"].mean()) * 100.0
    omim_rate = float(sub["omim_match"].mean()) * 100.0 if sub["omim_match"].notna().any() else np.nan
    out: dict[str, Any] = {
        "n_cases": n,
        "pct_cases": round(100.0 * n / total_n, 2),
        "exact_top1": round(t1, 2),
        "exact_top10": round(t10, 2),
        "exact_mrr": round(float(sub["MRR"].mean()), 4),
        "hier1_top1": round(float(sub["Hier1_Top1"].mean()) * 100.0, 2),
        "hier1_top10": round(float(sub["Hier1_Top10"].mean()) * 100.0, 2),
        "hier1_mrr": round(float(sub["Hier1_MRR"].mean()), 4),
        "top1_fail_rate": round(100.0 - t1, 2),
        "top10_fail_rate": round(100.0 - t10, 2),
        "omim_match_rate": round(omim_rate, 2) if pd.notna(omim_rate) else np.nan,
    }
    if with_cluster_ci and "MONDO_id" in sub.columns:
        cl = sub["MONDO_id"].to_numpy()
        _, t1_lo, t1_hi = cluster_bootstrap_mean_ci(sub["Top1_Hit"].to_numpy() * 100.0, cl, n_boot=2000, seed=42)
        _, t10_lo, t10_hi = cluster_bootstrap_mean_ci(sub["Top10_Hit"].to_numpy() * 100.0, cl, n_boot=2000, seed=42)
        _, mrr_lo, mrr_hi = cluster_bootstrap_mean_ci(sub["MRR"].to_numpy(), cl, n_boot=2000, seed=42)
        out["n_unique_mondo"] = int(sub["MONDO_id"].nunique())
        out["exact_top1_ci_low"] = round(t1_lo, 2)
        out["exact_top1_ci_high"] = round(t1_hi, 2)
        out["exact_top10_ci_low"] = round(t10_lo, 2)
        out["exact_top10_ci_high"] = round(t10_hi, 2)
        out["exact_mrr_ci_low"] = round(mrr_lo, 4)
        out["exact_mrr_ci_high"] = round(mrr_hi, 4)
    return out


def _two_group_tests(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float, float]:
    if len(a) < 5 or len(b) < 5:
        return np.nan, np.nan, np.nan
    p_mrr = float(stats.mannwhitneyu(a["MRR"], b["MRR"], alternative="two-sided").pvalue)

    def _bin_p(col: str) -> float:
        ct = [
            [int(a[col].sum()), len(a) - int(a[col].sum())],
            [int(b[col].sum()), len(b) - int(b[col].sum())],
        ]
        if min(ct[0][0] + ct[1][0], ct[0][1] + ct[1][1]) == 0:
            return 1.0
        if min(ct[0][0], ct[0][1], ct[1][0], ct[1][1]) < 5:
            return float(stats.fisher_exact(ct, alternative="two-sided")[1])
        return float(stats.chi2_contingency(ct)[1])

    return p_mrr, _bin_p("Top1_Hit"), _bin_p("Top10_Hit")


def main() -> None:
    print("Loading MONDO hierarchy and benchmark disease mappings...")
    parents, children, exact_xref, general_xref = parse_mondo_hierarchy_and_xrefs(OBO_PATH)
    cons_df = pd.read_excel(CONSENSUS_PATH, sheet_name="all_diseases_cross_model")
    did_to_mondo: dict[str, str] = {}
    for _, r in cons_df.iterrows():
        did = str(r["disease_id"]).strip().replace("Orphanet:", "ORPHA:")
        m = str(r["MONDO_id"]).strip() if pd.notna(r["MONDO_id"]) else ""
        if not m or m == "nan":
            cands = exact_xref.get(did) or general_xref.get(did)
            if cands:
                m = sorted(cands)[0]
        if m and m != "nan":
            did_to_mondo[did] = m

    signal_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    tier_rows: list[dict[str, Any]] = []
    tier_test_rows: list[dict[str, Any]] = []
    workflow_rows: list[dict[str, Any]] = []
    omim_sub_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    sim_rows: list[dict[str, Any]] = []
    delong_rows: list[dict[str, Any]] = []

    for _m_key, m_slug, m_lbl in MODELS:
        print(f"Processing {m_lbl}...")
        dks_df = pd.read_excel(DKS_PATH, sheet_name=m_slug)

        for col, pcol in [
            ("gene_corpus_ppl", "gene_ppl_pct_calc"),
            ("phenotype_corpus_ppl", "phen_ppl_pct_calc"),
            ("overall_corpus_ppl", "overall_ppl_pct_calc"),
        ]:
            dks_df[pcol] = dks_df[col].rank(pct=True) * 100.0

        did_metrics: dict[str, dict[str, float]] = {}
        mondo_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
        for _, r in dks_df.iterrows():
            did = str(r["disease_id"]).strip().replace("Orphanet:", "ORPHA:")
            mid = str(r["MONDO_id"]).strip() if pd.notna(r["MONDO_id"]) else did_to_mondo.get(did, "")
            rec = {
                "gene_ppl": float(r["gene_corpus_ppl"]) if pd.notna(r["gene_corpus_ppl"]) else np.nan,
                "gene_ppl_pct": float(r["gene_ppl_pct"]) if "gene_ppl_pct" in dks_df.columns and pd.notna(r["gene_ppl_pct"]) else float(r["gene_ppl_pct_calc"]),
                "phen_ppl": float(r["phenotype_corpus_ppl"]) if pd.notna(r["phenotype_corpus_ppl"]) else np.nan,
                "phen_ppl_pct": float(r["phen_ppl_pct_calc"]) if pd.notna(r["phen_ppl_pct_calc"]) else np.nan,
                "overall_ppl": float(r["overall_corpus_ppl"]) if pd.notna(r["overall_corpus_ppl"]) else np.nan,
                "overall_ppl_pct": float(r["overall_ppl_pct_calc"]) if pd.notna(r["overall_ppl_pct_calc"]) else np.nan,
            }
            did_metrics[did] = rec
            if mid and mid != "nan":
                mondo_rows[mid].append(rec)

        mondo_metrics: dict[str, dict[str, float]] = {}
        for mid, recs in mondo_rows.items():
            mondo_metrics[mid] = {
                k: float(np.nanmean([x[k] for x in recs])) if any(pd.notna(x[k]) for x in recs) else np.nan
                for k in ["gene_ppl", "gene_ppl_pct", "phen_ppl", "phen_ppl_pct", "overall_ppl", "overall_ppl_pct"]
            }

        # Build inverted gene-level perplexity index from the model's own 7,559-disease probe
        # plus curated HPO/OMIM gene-disease maps for Stage 2 post-diagnosis verification.
        model_gid_gpct: dict[str, list[float]] = defaultdict(list)
        model_gsym_gpct: dict[str, list[float]] = defaultdict(list)
        model_gid_ppct: dict[str, list[float]] = defaultdict(list)
        model_gsym_ppct: dict[str, list[float]] = defaultdict(list)
        model_gid_opct: dict[str, list[float]] = defaultdict(list)
        model_gsym_opct: dict[str, list[float]] = defaultdict(list)

        cat_gid_gpct: dict[str, list[float]] = defaultdict(list)
        cat_gsym_gpct: dict[str, list[float]] = defaultdict(list)
        cat_gid_dids: dict[str, set[str]] = defaultdict(set)
        cat_gsym_dids: dict[str, set[str]] = defaultdict(set)
        gold_mondo_gids: dict[str, set[str]] = defaultdict(set)
        gold_mondo_gsyms: dict[str, set[str]] = defaultdict(set)

        with open(KP_RES / f"{m_slug}_standardized.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                did = str(obj["disease_id"]).strip().replace("Orphanet:", "ORPHA:")
                mid = str(obj.get("MONDO_id") or "").strip() or did_to_mondo.get(did, "")
                dm = did_metrics.get(did, {})
                gpct = dm.get("gene_ppl_pct", np.nan)
                ppct = dm.get("phen_ppl_pct", np.nan)
                opct = dm.get("overall_ppl_pct", np.nan)

                pred_gids = {str(x).strip() for x in (obj.get("gene_ids") or []) if x is not None and str(x).strip()}
                pred_gsyms = {str(x).strip().upper() for x in (obj.get("answer_genes") or []) if x is not None and str(x).strip()}
                gold_gids = parse_id_set(obj.get("gold_ncbi_gene_id"))
                gold_gsyms = parse_sym_set(obj.get("gold_gene_symbol"))

                if mid:
                    gold_mondo_gids[mid].update(gold_gids)
                    gold_mondo_gsyms[mid].update(gold_gsyms)

                if pd.notna(gpct):
                    for g in pred_gids:
                        model_gid_gpct[g].append(float(gpct))
                    for g in pred_gsyms:
                        model_gsym_gpct[g].append(float(gpct))
                    for g in gold_gids:
                        cat_gid_gpct[g].append(float(gpct))
                        cat_gid_dids[g].add(did)
                    for g in gold_gsyms:
                        cat_gsym_gpct[g].append(float(gpct))
                        cat_gsym_dids[g].add(did)
                if pd.notna(ppct):
                    for g in pred_gids:
                        model_gid_ppct[g].append(float(ppct))
                    for g in pred_gsyms:
                        model_gsym_ppct[g].append(float(ppct))
                if pd.notna(opct):
                    for g in pred_gids:
                        model_gid_opct[g].append(float(opct))
                    for g in pred_gsyms:
                        model_gsym_opct[g].append(float(opct))

        max_gppl = float(np.nanmax([v["gene_ppl"] for v in mondo_metrics.values() if pd.notna(v["gene_ppl"])])) * 1.01
        max_oppl = float(np.nanmax([v["overall_ppl"] for v in mondo_metrics.values() if pd.notna(v["overall_ppl"])])) * 1.01
        max_pppl = float(np.nanmax([v["phen_ppl"] for v in mondo_metrics.values() if pd.notna(v["phen_ppl"])])) * 1.01

        # Precompute distractor gene risk-score pools from all unique causal genes in the 7,559-disease catalog
        all_cat_gids = sorted(cat_gid_dids.keys())
        pool_random_scores = np.array(
            [float(np.min(model_gid_gpct[g])) if model_gid_gpct.get(g) else 101.0 for g in all_cat_gids],
            dtype=float,
        )
        pool_wellknown_scores = pool_random_scores[pool_random_scores <= 50.0]

        cohort_frames: dict[str, pd.DataFrame] = {}
        for cohort_name, modality in COHORTS:
            df = pd.read_excel(RESULTS_ROOT / m_slug / f"{cohort_name}_diagnosis_standardized.xlsx")
            rows_extra = []
            for _, row in df.iterrows():
                gold_set = {m.strip() for m in re.split(r"[;,]\s*", str(row["MONDO_id"]).strip()) if m.strip()}
                did_parts = [p.strip().replace("Orphanet:", "ORPHA:") for p in re.split(r"[;,]\s*", str(row["disease_id"]).strip()) if p.strip()]
                pred_ids = json.loads(str(row["Predicted_MONDO_IDs"]))
                h1_t1, h1_t10, h1_mrr = eval_hier1(gold_set, pred_ids, parents, children)

                # Reference upper bound: true-disease gene perplexity (not observable for undiagnosed patients)
                t_vals = [did_metrics[p]["gene_ppl"] for p in did_parts if p in did_metrics and pd.notna(did_metrics[p]["gene_ppl"])]
                if not t_vals:
                    t_vals = [mondo_metrics[g]["gene_ppl"] for g in gold_set if g in mondo_metrics and pd.notna(mondo_metrics[g]["gene_ppl"])]
                true_gppl = float(np.mean(t_vals)) if t_vals else np.nan

                # Predicted top-1 disease (used for RareBench phenotype-only analysis and Stage 2 HPO/OMIM check)
                p1 = pred_ids[0] if pred_ids else None
                p1_gppl = mondo_metrics[p1]["gene_ppl"] if (p1 and p1 in mondo_metrics) else np.nan
                p1_oppl = mondo_metrics[p1]["overall_ppl"] if (p1 and p1 in mondo_metrics) else np.nan
                p1_pppl = mondo_metrics[p1]["phen_ppl"] if (p1 and p1 in mondo_metrics) else np.nan

                vg_ids = parse_id_set(row.get("variation gene id"))
                vg_syms = parse_sym_set(row.get("variation gene name"))
                has_input_gene = bool(vg_ids or vg_syms)

                if has_input_gene:
                    def _lookup(d_id: dict[str, list[float]], d_sym: dict[str, list[float]]) -> list[float]:
                        vals: list[float] = []
                        for g in vg_ids:
                            vals.extend(d_id.get(g, []))
                        if not vals:
                            for g in vg_syms:
                                vals.extend(d_sym.get(g, []))
                        return vals

                    g_vals = _lookup(model_gid_gpct, model_gsym_gpct)
                    p_vals = _lookup(model_gid_ppct, model_gsym_ppct)
                    o_vals = _lookup(model_gid_opct, model_gsym_opct)
                    cat_vals = _lookup(cat_gid_gpct, cat_gsym_gpct)

                    n_omim_dis_set: set[str] = set()
                    for g in vg_ids:
                        n_omim_dis_set.update(cat_gid_dids.get(g, set()))
                    if not n_omim_dis_set:
                        for g in vg_syms:
                            n_omim_dis_set.update(cat_gsym_dids.get(g, set()))
                    n_omim_dis = len(n_omim_dis_set)

                    n_model_dis = len(g_vals)
                    gene_known = 1 if n_model_dis > 0 else 0
                    gene_blind = 1.0 - gene_known
                    g_min = float(np.min(g_vals)) if g_vals else 101.0
                    g_mean = float(np.mean(g_vals)) if g_vals else 101.0
                    g_med = float(np.median(g_vals)) if g_vals else 101.0
                    g_max = float(np.max(g_vals)) if g_vals else 101.0
                    p_min = float(np.min(p_vals)) if p_vals else 101.0
                    o_min = float(np.min(o_vals)) if o_vals else 101.0
                    cat_mean = float(np.mean(cat_vals)) if cat_vals else np.nan

                    # Stage 1 pre-diagnosis risk tier (zero diagnosis output required)
                    if gene_known == 1 and g_min <= 50.0:
                        tier = "Low risk"
                    elif gene_known == 1:
                        tier = "Moderate risk"
                    else:
                        tier = "High risk"

                    # Stage 2 post-diagnosis curated HPO/OMIM gene-disease consistency check
                    omim_match = (
                        1 if (p1 and p1 in gold_mondo_gids and (bool(vg_ids & gold_mondo_gids[p1]) or bool(vg_syms & gold_mondo_gsyms[p1])))
                        else 0
                    )
                    omim_mismatch = 1.0 - omim_match
                    two_stage_score = omim_mismatch * 100.0 + g_min
                else:
                    n_model_dis = np.nan
                    n_omim_dis = np.nan
                    gene_known = np.nan
                    gene_blind = np.nan
                    g_min = g_mean = g_med = g_max = p_min = o_min = cat_mean = np.nan
                    tier = None
                    omim_match = np.nan
                    omim_mismatch = np.nan
                    two_stage_score = np.nan

                rows_extra.append({
                    "cohort": cohort_name,
                    "modality": modality,
                    "MONDO_id": str(row["MONDO_id"]).strip(),
                    "Top1_Hit": int(row["Top1_Hit"]),
                    "Top10_Hit": int(row["Top10_Hit"]),
                    "MRR": float(row["MRR"]),
                    "Hier1_Top1": h1_t1,
                    "Hier1_Top10": h1_t10,
                    "Hier1_MRR": h1_mrr,
                    "fail_t1": 1 - int(row["Top1_Hit"]),
                    "fail_t10": 1 - int(row["Top10_Hit"]),
                    "true_gppl": true_gppl,
                    "p1_gppl_imp": p1_gppl if pd.notna(p1_gppl) else max_gppl,
                    "p1_oppl_imp": p1_oppl if pd.notna(p1_oppl) else max_oppl,
                    "p1_pppl_imp": p1_pppl if pd.notna(p1_pppl) else max_pppl,
                    "n_model_dis": n_model_dis,
                    "neg_n_model_dis": (-n_model_dis) if pd.notna(n_model_dis) else np.nan,
                    "n_omim_dis": n_omim_dis,
                    "gene_known": gene_known,
                    "gene_blind": gene_blind,
                    "g_min": g_min,
                    "g_mean": g_mean,
                    "g_med": g_med,
                    "g_max": g_max,
                    "p_min": p_min,
                    "o_min": o_min,
                    "cat_mean": cat_mean,
                    "risk_tier": tier,
                    "omim_match": omim_match,
                    "omim_mismatch": omim_mismatch,
                    "two_stage_score": two_stage_score,
                })
            cohort_frames[cohort_name] = pd.DataFrame(rows_extra)

        pg_all = pd.concat(
            [cohort_frames["PhenopacketStore"], cohort_frames["FGDD"], cohort_frames["SHEPHERD_MyGene2"]],
            ignore_index=True,
        )
        scopes = [
            ("PhenopacketStore", cohort_frames["PhenopacketStore"], True),
            ("FGDD", cohort_frames["FGDD"], True),
            ("MyGene2", cohort_frames["SHEPHERD_MyGene2"], True),
            ("ALL_Phenotype+Gene", pg_all, True),
            ("RareBench (Phenotype-only)", cohort_frames["RareBench"], False),
        ]

        # 1. Signal AUROC / AUPRC comparison
        for scope_name, sdf, has_gene in scopes:
            y1 = sdf["fail_t1"].to_numpy()
            y10 = sdf["fail_t10"].to_numpy()
            yh1 = (sdf["Hier1_Top1"] == 0).astype(int).to_numpy()

            sig_defs: list[tuple[str, np.ndarray, str]] = [
                ("True disease gene perplexity (upper bound)", sdf["true_gppl"].to_numpy(), "Reference (requires true label)"),
                ("Predicted disease gene perplexity", sdf["p1_gppl_imp"].to_numpy(), "Post-diagnosis (phenotype-only applicable)"),
                ("Predicted disease overall perplexity", sdf["p1_oppl_imp"].to_numpy(), "Post-diagnosis (phenotype-only applicable)"),
                ("Predicted disease phenotype perplexity", sdf["p1_pppl_imp"].to_numpy(), "Post-diagnosis (phenotype-only applicable)"),
            ]
            if has_gene:
                sig_defs.extend([
                    ("Pre-diagnosis gene perplexity (min)", sdf["g_min"].to_numpy(), "Pre-diagnosis (Stage 1)"),
                    ("Pre-diagnosis gene perplexity (mean)", sdf["g_mean"].to_numpy(), "Pre-diagnosis (sensitivity)"),
                    ("Pre-diagnosis gene perplexity (median)", sdf["g_med"].to_numpy(), "Pre-diagnosis (sensitivity)"),
                    ("Pre-diagnosis gene perplexity (max)", sdf["g_max"].to_numpy(), "Pre-diagnosis (sensitivity)"),
                    ("Pre-diagnosis gene blind spot only", sdf["gene_blind"].to_numpy(), "Pre-diagnosis (control)"),
                    ("Pre-diagnosis recalled disease count", sdf["neg_n_model_dis"].to_numpy(), "Pre-diagnosis (control)"),
                    ("Pre-diagnosis phenotype perplexity (min)", sdf["p_min"].to_numpy(), "Pre-diagnosis (control)"),
                    ("Pre-diagnosis overall perplexity (min)", sdf["o_min"].to_numpy(), "Pre-diagnosis (control)"),
                    ("HPO/OMIM gene lookup mean gene perplexity", sdf["cat_mean"].to_numpy(), "Pre-diagnosis (curated map)"),
                    ("Post-diagnosis HPO/OMIM consistency check", sdf["omim_mismatch"].to_numpy(), "Post-diagnosis (Stage 2)"),
                    ("Two-stage (pre-diagnosis gene ppl + HPO/OMIM)", sdf["two_stage_score"].to_numpy(), "Two-stage (Stage 1 + Stage 2)"),
                ])

            for sig_name, sc_arr, stage_lbl in sig_defs:
                auc1, ap1, n_eval = safe_metrics(y1, sc_arr)
                auc10, ap10, _ = safe_metrics(y10, sc_arr)
                auc_h1, _, _ = safe_metrics(yh1, sc_arr)
                _, _, d10_lo, d10_hi = delong_roc_ci(y10, sc_arr) if pd.notna(auc10) else (np.nan, np.nan, np.nan, np.nan)
                _, _, d1_lo, d1_hi = delong_roc_ci(y1, sc_arr) if pd.notna(auc1) else (np.nan, np.nan, np.nan, np.nan)
                signal_rows.append({
                    "scope": scope_name,
                    "model": m_lbl,
                    "signal": sig_name,
                    "stage": stage_lbl,
                    "n_cases": n_eval,
                    "top1_fail_auroc": round(auc1, 4) if pd.notna(auc1) else np.nan,
                    "top1_delong_ci_low": round(d1_lo, 4) if pd.notna(d1_lo) else np.nan,
                    "top1_delong_ci_high": round(d1_hi, 4) if pd.notna(d1_hi) else np.nan,
                    "top1_fail_auprc": round(ap1, 4) if pd.notna(ap1) else np.nan,
                    "top10_fail_auroc": round(auc10, 4) if pd.notna(auc10) else np.nan,
                    "top10_delong_ci_low": round(d10_lo, 4) if pd.notna(d10_lo) else np.nan,
                    "top10_delong_ci_high": round(d10_hi, 4) if pd.notna(d10_hi) else np.nan,
                    "top10_fail_auprc": round(ap10, 4) if pd.notna(ap10) else np.nan,
                    "hier1_top1_fail_auroc": round(auc_h1, 4) if pd.notna(auc_h1) else np.nan,
                })

            # Paired DeLong tests on PhenopacketStore and ALL_Phenotype+Gene
            if has_gene and scope_name in ("PhenopacketStore", "ALL_Phenotype+Gene"):
                sig_map = {name: arr for name, arr, _ in sig_defs}
                delong_pairs = [
                    ("Pre-diagnosis gene perplexity (min)", "Pre-diagnosis gene blind spot only"),
                    ("Pre-diagnosis gene perplexity (min)", "Pre-diagnosis phenotype perplexity (min)"),
                    ("Pre-diagnosis gene perplexity (min)", "Pre-diagnosis overall perplexity (min)"),
                    ("Pre-diagnosis gene perplexity (min)", "Pre-diagnosis recalled disease count"),
                    ("Two-stage (pre-diagnosis gene ppl + HPO/OMIM)", "Post-diagnosis HPO/OMIM consistency check"),
                    ("Two-stage (pre-diagnosis gene ppl + HPO/OMIM)", "Pre-diagnosis gene perplexity (min)"),
                ]
                for target_lbl, y_arr in [("Top-10 failure", y10), ("Top-1 failure", y1)]:
                    for sa_lbl, sb_lbl in delong_pairs:
                        res_d = delong_roc_test(y_arr, sig_map[sa_lbl], sig_map[sb_lbl])
                        delong_rows.append({
                            "scope": scope_name,
                            "model": m_lbl,
                            "target": target_lbl,
                            "signal_a": sa_lbl,
                            "signal_b": sb_lbl,
                            "n_eval": int(res_d["n_eval"]),
                            "auroc_a": round(res_d["auc_a"], 4),
                            "auroc_b": round(res_d["auc_b"], 4),
                            "delta_auroc": round(res_d["delta_auc"], 4),
                            "ci_low": round(res_d["ci_low"], 4),
                            "ci_high": round(res_d["ci_high"], 4),
                            "z_stat": round(res_d["z_stat"], 3),
                            "delong_p_value": res_d["p_value"],
                        })

            # 2. Known-gene / single-disease-gene sensitivity (PhenopacketStore and ALL_Phenotype+Gene)
            if has_gene and scope_name in ("PhenopacketStore", "ALL_Phenotype+Gene"):
                subsets = [
                    ("All known genes (n_dis >= 1)", sdf[sdf["n_model_dis"] >= 1]),
                    ("Single-disease genes (n_dis == 1)", sdf[sdf["n_model_dis"] == 1]),
                    ("Multi-disease genes (n_dis >= 2)", sdf[sdf["n_model_dis"] >= 2]),
                ]
                for sub_name, sub_df in subsets:
                    for col, clbl in [
                        ("g_min", "Pre-diagnosis gene perplexity (min)"),
                        ("g_mean", "Pre-diagnosis gene perplexity (mean)"),
                        ("g_med", "Pre-diagnosis gene perplexity (median)"),
                        ("g_max", "Pre-diagnosis gene perplexity (max)"),
                        ("neg_n_model_dis", "Pre-diagnosis recalled disease count"),
                        ("p_min", "Pre-diagnosis phenotype perplexity (min)"),
                        ("o_min", "Pre-diagnosis overall perplexity (min)"),
                    ]:
                        if sub_name.startswith("Single-disease") and col in ("g_mean", "g_med", "g_max", "neg_n_model_dis"):
                            continue
                        a1, _, ne = safe_metrics(sub_df["fail_t1"].to_numpy(), sub_df[col].to_numpy())
                        a10, _, _ = safe_metrics(sub_df["fail_t10"].to_numpy(), sub_df[col].to_numpy())
                        sens_rows.append({
                            "scope": scope_name,
                            "model": m_lbl,
                            "subset": sub_name,
                            "signal": clbl,
                            "n_cases": ne,
                            "top1_fail_auroc": round(a1, 4) if pd.notna(a1) else np.nan,
                            "top10_fail_auroc": round(a10, 4) if pd.notna(a10) else np.nan,
                        })

            # 3. Three pre-diagnosis risk tiers & statistical tests (with MONDO-cluster bootstrap 95% CIs)
            if has_gene:
                total_n = len(sdf)
                for tier_name in ["Low risk", "Moderate risk", "High risk"]:
                    sub = sdf[sdf["risk_tier"] == tier_name]
                    tier_rows.append({
                        "scope": scope_name,
                        "model": m_lbl,
                        "risk_tier": tier_name,
                        **summarize_tier(sub, total_n, with_cluster_ci=True),
                    })

                lo = sdf[sdf["risk_tier"] == "Low risk"]
                md = sdf[sdf["risk_tier"] == "Moderate risk"]
                hi = sdf[sdf["risk_tier"] == "High risk"]

                p_lm_mrr, p_lm_t1, p_lm_t10 = _two_group_tests(lo, md)
                p_mh_mrr, p_mh_t1, p_mh_t10 = _two_group_tests(md, hi)
                p_lh_mrr, p_lh_t1, p_lh_t10 = _two_group_tests(lo, hi)

                cb_lm_t10 = cluster_bootstrap_diff_ci(lo["Top10_Hit"].to_numpy() * 100.0, lo["MONDO_id"].to_numpy(), md["Top10_Hit"].to_numpy() * 100.0, md["MONDO_id"].to_numpy(), n_boot=2000, seed=42)
                cb_lh_t10 = cluster_bootstrap_diff_ci(lo["Top10_Hit"].to_numpy() * 100.0, lo["MONDO_id"].to_numpy(), hi["Top10_Hit"].to_numpy() * 100.0, hi["MONDO_id"].to_numpy(), n_boot=2000, seed=42)
                cb_lm_mrr = cluster_bootstrap_diff_ci(lo["MRR"].to_numpy(), lo["MONDO_id"].to_numpy(), md["MRR"].to_numpy(), md["MONDO_id"].to_numpy(), n_boot=2000, seed=42)
                cb_lh_mrr = cluster_bootstrap_diff_ci(lo["MRR"].to_numpy(), lo["MONDO_id"].to_numpy(), hi["MRR"].to_numpy(), hi["MONDO_id"].to_numpy(), n_boot=2000, seed=42)

                tier_test_rows.append({
                    "scope": scope_name,
                    "model": m_lbl,
                    "low_top1": round(float(lo["Top1_Hit"].mean()) * 100.0, 2) if len(lo) else np.nan,
                    "mod_top1": round(float(md["Top1_Hit"].mean()) * 100.0, 2) if len(md) else np.nan,
                    "high_top1": round(float(hi["Top1_Hit"].mean()) * 100.0, 2) if len(hi) else np.nan,
                    "low_top10": round(float(lo["Top10_Hit"].mean()) * 100.0, 2) if len(lo) else np.nan,
                    "mod_top10": round(float(md["Top10_Hit"].mean()) * 100.0, 2) if len(md) else np.nan,
                    "high_top10": round(float(hi["Top10_Hit"].mean()) * 100.0, 2) if len(hi) else np.nan,
                    "delta_low_vs_mod_top1_pp": round(float(lo["Top1_Hit"].mean() - md["Top1_Hit"].mean()) * 100.0, 2) if (len(lo) and len(md)) else np.nan,
                    "delta_low_vs_mod_top10_pp": round(float(lo["Top10_Hit"].mean() - md["Top10_Hit"].mean()) * 100.0, 2) if (len(lo) and len(md)) else np.nan,
                    "delta_low_vs_mod_top10_ci_low": round(cb_lm_t10["ci_low"], 2),
                    "delta_low_vs_mod_top10_ci_high": round(cb_lm_t10["ci_high"], 2),
                    "p_cluster_low_vs_mod_top10": cb_lm_t10["p_cluster_wald"],
                    "p_cluster_low_vs_mod_mrr": cb_lm_mrr["p_cluster_wald"],
                    "delta_low_vs_high_top1_pp": round(float(lo["Top1_Hit"].mean() - hi["Top1_Hit"].mean()) * 100.0, 2) if (len(lo) and len(hi)) else np.nan,
                    "delta_low_vs_high_top10_pp": round(float(lo["Top10_Hit"].mean() - hi["Top10_Hit"].mean()) * 100.0, 2) if (len(lo) and len(hi)) else np.nan,
                    "delta_low_vs_high_top10_ci_low": round(cb_lh_t10["ci_low"], 2),
                    "delta_low_vs_high_top10_ci_high": round(cb_lh_t10["ci_high"], 2),
                    "p_cluster_low_vs_high_top10": cb_lh_t10["p_cluster_wald"],
                    "p_cluster_low_vs_high_mrr": cb_lh_mrr["p_cluster_wald"],
                    "p_mrr_low_vs_mod": p_lm_mrr,
                    "p_top1_low_vs_mod": p_lm_t1,
                    "p_top10_low_vs_mod": p_lm_t10,
                    "p_mrr_mod_vs_high": p_mh_mrr,
                    "p_top1_mod_vs_high": p_mh_t1,
                    "p_top10_mod_vs_high": p_mh_t10,
                    "p_mrr_low_vs_high": p_lh_mrr,
                    "p_top1_low_vs_high": p_lh_t1,
                    "p_top10_low_vs_high": p_lh_t10,
                })

                # 4. Two-stage clinical workflow summary
                total_fail_t1 = int(sdf["fail_t1"].sum())
                total_fail_t10 = int(sdf["fail_t10"].sum())
                s1_t12 = sdf[sdf["risk_tier"].isin(["Low risk", "Moderate risk"])]
                s2_ok = sdf[sdf["omim_match"] == 1]
                s12_t12 = sdf[sdf["risk_tier"].isin(["Low risk", "Moderate risk"]) & (sdf["omim_match"] == 1)]
                s12_t1 = sdf[(sdf["risk_tier"] == "Low risk") & (sdf["omim_match"] == 1)]

                policies = [
                    ("No triage (all cases)", sdf),
                    ("Stage 1: Defer Tier 3 (retain Tier 1 + 2)", s1_t12),
                    ("Stage 1: Retain Tier 1 only", lo),
                    ("Stage 2: HPO/OMIM gene consistency check", s2_ok),
                    ("Two-stage: Stage 1 (Tier 1 + 2) + Stage 2 (HPO/OMIM)", s12_t12),
                    ("Two-stage: Stage 1 (Tier 1) + Stage 2 (HPO/OMIM)", s12_t1),
                ]
                for pol_name, ret in policies:
                    flg = sdf.loc[sdf.index.difference(ret.index)]
                    workflow_rows.append({
                        "scope": scope_name,
                        "model": m_lbl,
                        "policy": pol_name,
                        "n_retained": len(ret),
                        "pct_retained": round(100.0 * len(ret) / total_n, 2),
                        "retained_exact_top1": round(float(ret["Top1_Hit"].mean()) * 100.0, 2) if len(ret) else np.nan,
                        "retained_exact_top10": round(float(ret["Top10_Hit"].mean()) * 100.0, 2) if len(ret) else np.nan,
                        "retained_hier1_top10": round(float(ret["Hier1_Top10"].mean()) * 100.0, 2) if len(ret) else np.nan,
                        "n_deferred": len(flg),
                        "pct_deferred": round(100.0 * len(flg) / total_n, 2),
                        "deferred_top1_fail_rate": round(float(flg["fail_t1"].mean()) * 100.0, 2) if len(flg) else np.nan,
                        "deferred_top10_fail_rate": round(float(flg["fail_t10"].mean()) * 100.0, 2) if len(flg) else np.nan,
                        "pct_all_top1_failures_caught": round(100.0 * float(flg["fail_t1"].sum()) / total_fail_t1, 2) if total_fail_t1 else np.nan,
                        "pct_all_top10_failures_caught": round(100.0 * float(flg["fail_t10"].sum()) / total_fail_t10, 2) if total_fail_t10 else np.nan,
                    })

                # Stage 2 HPO/OMIM subgroup breakdown (PhenopacketStore and ALL_Phenotype+Gene)
                if scope_name in ("PhenopacketStore", "ALL_Phenotype+Gene"):
                    for sub_lbl, sub_df in [
                        ("HPO/OMIM mismatch (violated input gene)", sdf[sdf["omim_match"] == 0]),
                        ("HPO/OMIM match (all)", sdf[sdf["omim_match"] == 1]),
                        ("HPO/OMIM match, single-disease gene (n=1)", sdf[(sdf["omim_match"] == 1) & (sdf["n_omim_dis"] == 1)]),
                        ("HPO/OMIM match, multi-disease gene (n>=2)", sdf[(sdf["omim_match"] == 1) & (sdf["n_omim_dis"] >= 2)]),
                    ]:
                        omim_sub_rows.append({
                            "scope": scope_name,
                            "model": m_lbl,
                            "subgroup": sub_lbl,
                            **summarize_tier(sub_df, total_n),
                        })

                # 5. Smooth risk-coverage curve (PhenopacketStore and ALL_Phenotype+Gene)
                if scope_name in ("PhenopacketStore", "ALL_Phenotype+Gene"):
                    for method_lbl, score_col in [
                        ("Pre-diagnosis gene perplexity (min)", "g_min"),
                        ("Pre-diagnosis phenotype perplexity (min)", "p_min"),
                        ("Pre-diagnosis overall perplexity (min)", "o_min"),
                        ("Pre-diagnosis recalled disease count", "neg_n_model_dis"),
                    ]:
                        tmp = sdf[["Top1_Hit", "Top10_Hit", score_col]].copy()
                        tmp["orig_idx"] = np.arange(len(tmp))
                        tmp = tmp.sort_values([score_col, "orig_idx"], ascending=[True, True]).reset_index(drop=True)
                        for cov in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
                            k = max(1, int(round(len(tmp) * cov / 100.0)))
                            sub_k = tmp.iloc[:k]
                            curve_rows.append({
                                "scope": scope_name,
                                "model": m_lbl,
                                "method": method_lbl,
                                "coverage_pct": cov,
                                "n_retained": k,
                                "selective_top1": round(float(sub_k["Top1_Hit"].mean()) * 100.0, 2),
                                "selective_top10": round(float(sub_k["Top10_Hit"].mean()) * 100.0, 2),
                            })

                # 6. Multi-candidate gene distractor simulation across ALL 4 genomic scopes
                #    (PhenopacketStore, FGDD, MyGene2, ALL_Phenotype+Gene)
                base_scores = sdf["g_min"].to_numpy(dtype=float)
                y1_arr = sdf["fail_t1"].to_numpy(dtype=int)
                y10_arr = sdf["fail_t10"].to_numpy(dtype=int)
                n_sim_cases = len(base_scores)
                n_repeats = 50
                distractor_ks = [0, 1, 3, 5, 10]
                pool_defs = [
                    ("Random rare-disease gene pool", pool_random_scores),
                    ("Well-known (Tier 1) gene pool", pool_wellknown_scores),
                ]
                agg_defs = [
                    ("min_across_genes", lambda mat: np.min(mat, axis=1)),
                    ("mean_across_genes", lambda mat: np.mean(mat, axis=1)),
                    ("median_across_genes", lambda mat: np.median(mat, axis=1)),
                    ("max_across_genes", lambda mat: np.max(mat, axis=1)),
                ]
                for pool_lbl, pool_arr in pool_defs:
                    for k_dist in distractor_ks:
                        if k_dist == 0:
                            a1, ap1, _ = safe_metrics(y1_arr, base_scores)
                            a10, ap10, _ = safe_metrics(y10_arr, base_scores)
                            for agg_lbl, _ in agg_defs:
                                sim_rows.append({
                                    "scope": scope_name,
                                    "model": m_lbl,
                                    "distractor_pool": pool_lbl,
                                    "n_distractor_genes": 0,
                                    "total_candidate_genes": 1,
                                    "aggregation": agg_lbl,
                                    "n_cases": n_sim_cases,
                                    "n_repeats": 1,
                                    "top10_fail_auroc_mean": round(float(a10), 4),
                                    "top10_fail_auroc_sd": 0.0,
                                    "top1_fail_auroc_mean": round(float(a1), 4),
                                    "top1_fail_auroc_sd": 0.0,
                                    "top10_fail_auprc_mean": round(float(ap10), 4),
                                })
                        else:
                            rng = np.random.default_rng(42 + k_dist * 100)
                            aucs10 = {agg_lbl: [] for agg_lbl, _ in agg_defs}
                            aucs1 = {agg_lbl: [] for agg_lbl, _ in agg_defs}
                            auprcs10 = {agg_lbl: [] for agg_lbl, _ in agg_defs}
                            for _rep in range(n_repeats):
                                dist_mat = rng.choice(pool_arr, size=(n_sim_cases, k_dist), replace=True)
                                full_mat = np.column_stack([base_scores, dist_mat])
                                for agg_lbl, agg_fn in agg_defs:
                                    sc = agg_fn(full_mat)
                                    a1, _, _ = safe_metrics(y1_arr, sc)
                                    a10, ap10, _ = safe_metrics(y10_arr, sc)
                                    aucs10[agg_lbl].append(a10)
                                    aucs1[agg_lbl].append(a1)
                                    auprcs10[agg_lbl].append(ap10)
                            for agg_lbl, _ in agg_defs:
                                sim_rows.append({
                                    "scope": scope_name,
                                    "model": m_lbl,
                                    "distractor_pool": pool_lbl,
                                    "n_distractor_genes": k_dist,
                                    "total_candidate_genes": 1 + k_dist,
                                    "aggregation": agg_lbl,
                                    "n_cases": n_sim_cases,
                                    "n_repeats": n_repeats,
                                    "top10_fail_auroc_mean": round(float(np.nanmean(aucs10[agg_lbl])), 4),
                                    "top10_fail_auroc_sd": round(float(np.nanstd(aucs10[agg_lbl], ddof=1)), 4),
                                    "top1_fail_auroc_mean": round(float(np.nanmean(aucs1[agg_lbl])), 4),
                                    "top1_fail_auroc_sd": round(float(np.nanstd(aucs1[agg_lbl], ddof=1)), 4),
                                    "top10_fail_auprc_mean": round(float(np.nanmean(auprcs10[agg_lbl])), 4),
                                })

    sig_df = pd.DataFrame(signal_rows)
    sens_df = pd.DataFrame(sens_rows)
    tier_df = pd.DataFrame(tier_rows)
    test_df = pd.DataFrame(tier_test_rows)
    wf_df = pd.DataFrame(workflow_rows)
    omim_df = pd.DataFrame(omim_sub_rows)
    curve_df = pd.DataFrame(curve_rows)
    sim_df = pd.DataFrame(sim_rows)
    delong_df = pd.DataFrame(delong_rows)

    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        sig_df.to_excel(writer, sheet_name="signal_auroc_comparison", index=False)
        delong_df.to_excel(writer, sheet_name="delong_auroc_tests", index=False)
        sens_df.to_excel(writer, sheet_name="known_gene_sensitivity", index=False)
        tier_df.to_excel(writer, sheet_name="three_risk_tiers", index=False)
        test_df.to_excel(writer, sheet_name="tier_statistical_tests", index=False)
        wf_df.to_excel(writer, sheet_name="two_stage_workflow_summary", index=False)
        omim_df.to_excel(writer, sheet_name="omim_verification_breakdown", index=False)
        curve_df.to_excel(writer, sheet_name="risk_coverage_curve", index=False)
        sim_df.to_excel(writer, sheet_name="multi_gene_distractor_sim", index=False)

    print(f"\nSaved pre-diagnosis patient risk analysis -> {OUT_PATH}\n")
    print("=== 1. PHENOPACKETSTORE CASE-LEVEL TOP-10 FAILURE AUROC ===")
    ps_sig10 = sig_df[sig_df["scope"] == "PhenopacketStore"].pivot(index="signal", columns="model", values="top10_fail_auroc")
    print(ps_sig10.to_string())

    print("\n=== 2. PHENOPACKETSTORE CASE-LEVEL TOP-1 FAILURE AUROC ===")
    ps_sig1 = sig_df[sig_df["scope"] == "PhenopacketStore"].pivot(index="signal", columns="model", values="top1_fail_auroc")
    print(ps_sig1.to_string())

    print("\n=== 3. PRE-DIAGNOSIS THREE RISK TIERS (PhenopacketStore & ALL_Phenotype+Gene) ===")
    print(tier_df[tier_df["scope"].isin(["PhenopacketStore", "ALL_Phenotype+Gene"])][
        ["scope", "model", "risk_tier", "n_cases", "pct_cases", "exact_top1", "exact_top10", "hier1_top10", "omim_match_rate"]
    ].to_string(index=False))

    print("\n=== 4. TWO-STAGE CLINICAL WORKFLOW (PhenopacketStore) ===")
    print(wf_df[wf_df["scope"] == "PhenopacketStore"][
        ["model", "policy", "pct_retained", "retained_exact_top1", "retained_exact_top10", "deferred_top10_fail_rate", "pct_all_top10_failures_caught"]
    ].to_string(index=False))

    print("\n=== 5. KNOWN-GENE & SINGLE-DISEASE SENSITIVITY (PhenopacketStore, Top-10 AUROC) ===")
    ps_sens = sens_df[sens_df["scope"] == "PhenopacketStore"].pivot(index=["subset", "signal"], columns="model", values="top10_fail_auroc")
    print(ps_sens.to_string())


if __name__ == "__main__":
    main()
