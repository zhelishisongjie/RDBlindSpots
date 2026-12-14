"""Comprehensive downstream diagnosis evaluation and upstream PPL-DKS -> diagnosis linkage analysis.

Evaluates all 4 LLMs across all 4 cleaned clinical rare-disease cohorts:
- FGDD (N=642, Phenotype + Gene)
- PhenopacketStore (N=2,982 capped at 5/disease across 771 MONDOs, Phenotype + Gene)
- SHEPHERD_MyGene2 (N=145, Phenotype + Gene)
- RareBench (N=1,122 across RAMEDIS/LIRICAL/HMS/MME, Phenotype-only)

Computes:
1. Strict Exact MONDO match & Hierarchy-relaxed (is_a distance <= 1 in mondo-260706.obo) Top-1/3/5/10 & MRR.
2. RareBench subset breakdown.
3. Upstream model-specific PPL-DKS 4-quadrant -> downstream diagnosis performance (with statistical tests).
4. Continuous disease-level Spearman correlation (Balanced DKS, Phenotype DKS, Gene DKS, Gene PPL, Phenotype PPL -> MRR/Top1/Top10),
   contrasting Phenotype-only (RareBench) vs Phenotype+Gene (FGDD/PhenopacketStore/MyGene2).
5. 4-model consensus (4/4 High-DKS vs Mixed vs 4/4 Systemic Low-DKS) -> downstream clinical failure rates.
6. Cohort difficulty & MONDO granularity decomposition (exact vs parent/child vs sibling vs miss).

Outputs:
- `code/summary_metrics/downstream_diagnosis_analysis.xlsx`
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
import sys

DIAGNOSIS_DIR = Path(__file__).resolve().parent
CODE_DIR = DIAGNOSIS_DIR.parent
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
from stats_utils import cluster_bootstrap_diff_ci, cluster_bootstrap_mean_ci  # noqa: E402
RESULTS_ROOT = DIAGNOSIS_DIR / "Results"
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
OBO_PATH = DIAGNOSIS_DIR / "mondo-260706.obo"
DKS_PATH = SUMMARY_DIR / "all_models_dks_and_states.xlsx"
CONSENSUS_PATH = SUMMARY_DIR / "cross_model_comparison.xlsx"
OUT_PATH = SUMMARY_DIR / "downstream_diagnosis_analysis.xlsx"

MODELS = [
    ("DeepSeek-V4.1-Flash-1017", "deepseek-v4-flash"),
    ("KIMI-k3.1-pro", "kimi-k3.1-pro"),
    ("Qwen4-max", "qwen4-max"),
    ("Llama 4 Maverick", "llama-4-maverick"),
]

COHORTS = [
    ("FGDD", "Phenotype+Gene"),
    ("PhenopacketStore", "Phenotype+Gene"),
    ("SHEPHERD_MyGene2", "Phenotype+Gene"),
    ("RareBench", "Phenotype-only"),
]

QUADRANT_ORDER = [
    "Stable Knowledge",
    "Unstable Knowledge",
    "Knowledge Blind Spot",
    "Confident Hallucination",
]


def parse_mondo_hierarchy(obo_path: Path) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    """Return parents, children, exact_xref, general_xref from mondo-260706.obo."""
    parents: dict[str, set[str]] = defaultdict(set)
    children: dict[str, set[str]] = defaultdict(set)
    exact_xref: dict[str, set[str]] = defaultdict(set)
    general_xref: dict[str, set[str]] = defaultdict(set)
    obsolete: set[str] = set()
    replaced_by: dict[str, str] = {}
    considers: dict[str, list[str]] = defaultdict(list)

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
                obsolete.add(cur_id)
                cur_obs = True
            elif cur_id and line.startswith("replaced_by: MONDO:"):
                replaced_by[cur_id] = line.split("replaced_by: ", 1)[1].strip()
            elif cur_id and line.startswith("consider: MONDO:"):
                considers[cur_id].append(line.split("consider: ", 1)[1].strip())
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

    # Also store sibling check helpers via parents/children
    return parents, children, exact_xref, general_xref


def build_benchmark_lookup(
    dks_path: Path,
    consensus_path: Path,
    exact_xref: dict[str, set[str]],
    general_xref: dict[str, set[str]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build (model_name, MONDO_id) -> aggregated upstream metrics and MONDO_id -> consensus info.

    Map clinical disease_ids and MONDO_ids to the 7,559 unique active MONDO benchmark.
    we average continuous DKS/PPL metrics and take the highest-DKS (best-case) or majority state,
    and also preserve exact OMIM-first lookup when available.
    """
    xl = pd.ExcelFile(dks_path)
    print("all_models_dks_and_states sheets:", xl.sheet_names)

    cons_df = pd.read_excel(consensus_path, sheet_name="all_diseases_cross_model")
    # Augment benchmark MONDO_id using mondo-260706.obo where missing
    did_to_mondo: dict[str, str] = {}
    for _, r in cons_df.iterrows():
        did = str(r["disease_id"]).strip()
        m = str(r["MONDO_id"]).strip() if pd.notna(r["MONDO_id"]) else ""
        if not m or m == "nan":
            cands = exact_xref.get(did) or general_xref.get(did)
            if cands:
                m = sorted(cands)[0]
        if m and m != "nan":
            did_to_mondo[did] = m

    # Build consensus lookup by MONDO_id (and by disease_id)
    cons_by_mondo_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cons_by_did: dict[str, dict[str, Any]] = {}
    for _, r in cons_df.iterrows():
        did = str(r["disease_id"]).strip()
        n_gz = int(r["n_models_gene_zero"]) if "n_models_gene_zero" in cons_df.columns and pd.notna(r.get("n_models_gene_zero")) else 0
        rec = {
            "disease_id": did,
            "n_models_low_dks": int(r["n_models_low_dks"]),
            "consensus_group": (
                "4/4 High-DKS"
                if int(r["n_models_low_dks"]) == 0
                else ("4/4 Systemic Low-DKS" if int(r["n_models_low_dks"]) == 4 else "Mixed (1-3 Low-DKS)")
            ),
            "n_models_gene_zero": n_gz,
            "gene_consensus_group": (
                "4/4 Gene Hit"
                if n_gz == 0
                else ("4/4 Gene F1 = 0" if n_gz == 4 else "Mixed (1-3 Gene Hit)")
            ),
            "mean_dks": float(r["mean_dks"]) if "mean_dks" in cons_df.columns and pd.notna(r.get("mean_dks")) else np.nan,
        }
        cons_by_did[did] = rec
        if did in did_to_mondo:
            cons_by_mondo_rows[did_to_mondo[did]].append(rec)

    cons_by_mondo: dict[str, dict[str, Any]] = {}
    for mid, recs in cons_by_mondo_rows.items():
        # Average n_models_low_dks and n_models_gene_zero rounded, prefer exact consensus if uniform
        n_lows = [x["n_models_low_dks"] for x in recs]
        avg_low = float(np.mean(n_lows))
        if all(x == 0 for x in n_lows):
            grp = "4/4 High-DKS"
        elif all(x == 4 for x in n_lows):
            grp = "4/4 Systemic Low-DKS"
        else:
            grp = "Mixed (1-3 Low-DKS)"

        n_gzs = [x["n_models_gene_zero"] for x in recs]
        avg_gz = float(np.mean(n_gzs))
        if all(x == 0 for x in n_gzs):
            ggrp = "4/4 Gene Hit"
        elif all(x == 4 for x in n_gzs):
            ggrp = "4/4 Gene F1 = 0"
        else:
            ggrp = "Mixed (1-3 Gene Hit)"

        cons_by_mondo[mid] = {
            "n_models_low_dks": int(round(avg_low)),
            "consensus_group": grp,
            "n_models_gene_zero": int(round(avg_gz)),
            "gene_consensus_group": ggrp,
            "n_bench_omims": len(recs),
        }

    # Load per-model DKS sheets keyed by model slug
    slug_to_name = {slug: name for name, slug in MODELS}
    parts = []
    for m_name, m_slug in MODELS:
        tmp = pd.read_excel(dks_path, sheet_name=m_slug)
        tmp["model"] = m_name
        parts.append(tmp)
    dks_long = pd.concat(parts, ignore_index=True)

    print("dks_long shape:", dks_long.shape)
    print("state_balanced values:", dks_long["state_balanced"].value_counts(dropna=False).to_dict())

    # Build lookup by (model, disease_id) and (model, MONDO_id)
    by_did: dict[tuple[str, str], dict[str, Any]] = {}
    by_mondo_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for _, r in dks_long.iterrows():
        mname = str(r["model"]).strip()
        did = str(r["disease_id"]).strip()
        rec = {
            "dks": float(r["dks_balanced"]) if pd.notna(r["dks_balanced"]) else np.nan,
            "phen_dks": float(r["phen_dks"]) if pd.notna(r["phen_dks"]) else np.nan,
            "gene_dks": float(r["gene_dks"]) if pd.notna(r["gene_dks"]) else np.nan,
            "overall_ppl": float(r["overall_corpus_ppl"]) if pd.notna(r["overall_corpus_ppl"]) else np.nan,
            "phen_ppl": float(r["phenotype_corpus_ppl"]) if pd.notna(r["phenotype_corpus_ppl"]) else np.nan,
            "gene_ppl": float(r["gene_corpus_ppl"]) if pd.notna(r["gene_corpus_ppl"]) else np.nan,
            "phen_f1": float(r["phenotype_f1"]) if pd.notna(r["phenotype_f1"]) else np.nan,
            "gene_f1": float(r["gene_f1"]) if pd.notna(r["gene_f1"]) else np.nan,
            "state": str(r["state_balanced"]).strip() if pd.notna(r["state_balanced"]) else None,
            "state_gene": str(r["state_gene"]).strip() if pd.notna(r["state_gene"]) else None,
            "state_phen": str(r["state_phenotype"]).strip() if pd.notna(r["state_phenotype"]) else None,
        }
        by_did[(mname, did)] = rec
        mid = str(r["MONDO_id"]).strip() if pd.notna(r["MONDO_id"]) else did_to_mondo.get(did, "")
        if mid and mid != "nan":
            by_mondo_rows[(mname, mid)].append(rec)

    by_mondo: dict[tuple[str, str], dict[str, Any]] = {}
    for key, recs in by_mondo_rows.items():
        if len(recs) == 1:
            by_mondo[key] = recs[0]
        else:
            best = max(recs, key=lambda x: x["dks"] if pd.notna(x["dks"]) else -999)
            by_mondo[key] = {
                "dks": float(np.nanmean([x["dks"] for x in recs])),
                "phen_dks": float(np.nanmean([x["phen_dks"] for x in recs])),
                "gene_dks": float(np.nanmean([x["gene_dks"] for x in recs])),
                "overall_ppl": float(np.nanmean([x["overall_ppl"] for x in recs])),
                "phen_ppl": float(np.nanmean([x["phen_ppl"] for x in recs])),
                "gene_ppl": float(np.nanmean([x["gene_ppl"] for x in recs])),
                "phen_f1": float(np.nanmean([x["phen_f1"] for x in recs])),
                "gene_f1": float(np.nanmean([x["gene_f1"] for x in recs])),
                "state": best["state"],
                "state_gene": best["state_gene"],
                "state_phen": best["state_phen"],
            }

    return {"by_did": by_did, "by_mondo": by_mondo}, {"by_did": cons_by_did, "by_mondo": cons_by_mondo}


def eval_hierarchy_hit(
    gold_set: set[str],
    pred_ids: list[str],
    parents: dict[str, set[str]],
    children: dict[str, set[str]],
) -> tuple[int | None, str]:
    """Return (1-hop hierarchy hit rank, best match relation across Top-10: exact/parent_child/sibling/miss)."""
    # Precompute 1-hop neighbors (parents + children) and siblings (share a parent)
    one_hop = set(gold_set)
    gold_parents = set()
    for g in gold_set:
        one_hop.update(parents.get(g, set()))
        one_hop.update(children.get(g, set()))
        gold_parents.update(parents.get(g, set()))

    sibs = set()
    for gp in gold_parents:
        sibs.update(children.get(gp, set()))
    sibs -= one_hop

    h1_rank: int | None = None
    best_rel = "miss"
    has_exact = False
    has_pc = False
    has_sib = False

    for idx, pid in enumerate(pred_ids, 1):
        if pid in gold_set:
            has_exact = True
            if h1_rank is None:
                h1_rank = idx
        elif pid in one_hop:
            has_pc = True
            if h1_rank is None:
                h1_rank = idx
        elif pid in sibs:
            has_sib = True

    if has_exact:
        best_rel = "exact"
    elif has_pc:
        best_rel = "parent_child_1hop"
    elif has_sib:
        best_rel = "sibling"
    return h1_rank, best_rel


def summarize_group(df: pd.DataFrame, with_cluster_ci: bool = False) -> dict[str, Any]:
    n = len(df)
    if n == 0:
        return {}
    out: dict[str, Any] = {
        "n_cases": n,
        "n_unique_mondo": int(df["MONDO_id"].nunique()),
        "exact_top1": round(100.0 * df["Top1_Hit"].mean(), 2),
        "exact_top3": round(100.0 * df["Top3_Hit"].mean(), 2),
        "exact_top5": round(100.0 * df["Top5_Hit"].mean(), 2),
        "exact_top10": round(100.0 * df["Top10_Hit"].mean(), 2),
        "exact_mrr": round(float(df["MRR"].mean()), 4),
        "hier1_top1": round(100.0 * df["Hier1_Top1"].mean(), 2),
        "hier1_top3": round(100.0 * df["Hier1_Top3"].mean(), 2),
        "hier1_top5": round(100.0 * df["Hier1_Top5"].mean(), 2),
        "hier1_top10": round(100.0 * df["Hier1_Top10"].mean(), 2),
        "hier1_mrr": round(float(df["Hier1_MRR"].mean()), 4),
        "macro_exact_top1": round(100.0 * df.groupby("MONDO_id")["Top1_Hit"].mean().mean(), 2),
        "macro_exact_top10": round(100.0 * df.groupby("MONDO_id")["Top10_Hit"].mean().mean(), 2),
        "macro_exact_mrr": round(float(df.groupby("MONDO_id")["MRR"].mean().mean()), 4),
    }
    if with_cluster_ci:
        cl = df["MONDO_id"].to_numpy()
        _, t1_lo, t1_hi = cluster_bootstrap_mean_ci(df["Top1_Hit"].to_numpy() * 100.0, cl, n_boot=2000, seed=42)
        _, t10_lo, t10_hi = cluster_bootstrap_mean_ci(df["Top10_Hit"].to_numpy() * 100.0, cl, n_boot=2000, seed=42)
        _, mrr_lo, mrr_hi = cluster_bootstrap_mean_ci(df["MRR"].to_numpy(), cl, n_boot=2000, seed=42)
        out["exact_top1_ci_low"] = round(t1_lo, 2)
        out["exact_top1_ci_high"] = round(t1_hi, 2)
        out["exact_top10_ci_low"] = round(t10_lo, 2)
        out["exact_top10_ci_high"] = round(t10_hi, 2)
        out["exact_mrr_ci_low"] = round(mrr_lo, 4)
        out["exact_mrr_ci_high"] = round(mrr_hi, 4)
    return out


def main() -> None:
    print("Parsing MONDO hierarchy from mondo-260706.obo...")
    parents, children, exact_xref, general_xref = parse_mondo_hierarchy(OBO_PATH)
    print(f"  Hierarchy loaded: {len(parents):,} terms with parents, {len(children):,} terms with children")

    dks_lookup, cons_lookup = build_benchmark_lookup(DKS_PATH, CONSENSUS_PATH, exact_xref, general_xref)

    all_records: list[pd.DataFrame] = []
    for m_name, m_slug in MODELS:
        for cohort_name, modality in COHORTS:
            fpath = RESULTS_ROOT / m_slug / f"{cohort_name}_diagnosis_standardized.xlsx"
            df = pd.read_excel(fpath)
            df["model"] = m_name
            df["model_slug"] = m_slug
            df["cohort"] = cohort_name
            df["modality"] = modality
            if "subset" not in df.columns:
                df["subset"] = cohort_name

            h1_ranks, h1_t1, h1_t3, h1_t5, h1_t10, h1_mrr, best_rels = [], [], [], [], [], [], []
            u_dks, u_pdks, u_gdks, u_ppl, u_pppl, u_gppl, u_pf1, u_gf1, u_state = [], [], [], [], [], [], [], [], []
            c_nlow, c_grp, c_ngz, c_ggrp = [], [], [], []

            for _, row in df.iterrows():
                gold_set = {m.strip() for m in re.split(r"[;,]\s*", str(row["MONDO_id"]).strip()) if m.strip()}
                did_parts = [p.strip().replace("Orphanet:", "ORPHA:") for p in re.split(r"[;,]\s*", str(row["disease_id"]).strip()) if p.strip()]
                pred_ids = json.loads(str(row["Predicted_MONDO_IDs"]))

                hr, rel = eval_hierarchy_hit(gold_set, pred_ids, parents, children)
                h1_ranks.append(hr)
                h1_t1.append(1 if hr == 1 else 0)
                h1_t3.append(1 if (hr is not None and hr <= 3) else 0)
                h1_t5.append(1 if (hr is not None and hr <= 5) else 0)
                h1_t10.append(1 if (hr is not None and hr <= 10) else 0)
                h1_mrr.append(1.0 / hr if hr is not None else 0.0)
                best_rels.append(rel)

                # Match upstream knowledge record: prefer exact OMIM/ORPHA match in benchmark, fallback to MONDO_id match
                up_recs = [dks_lookup["by_did"][(m_name, p)] for p in did_parts if (m_name, p) in dks_lookup["by_did"]]
                if not up_recs:
                    up_recs = [dks_lookup["by_mondo"][(m_name, g)] for g in sorted(gold_set) if (m_name, g) in dks_lookup["by_mondo"]]

                if up_recs:
                    if len(up_recs) == 1:
                        u = up_recs[0]
                    else:
                        best_u = max(up_recs, key=lambda x: x["dks"] if pd.notna(x["dks"]) else -999)
                        u = {k: float(np.nanmean([x[k] for x in up_recs])) for k in ["dks", "phen_dks", "gene_dks", "overall_ppl", "phen_ppl", "gene_ppl", "phen_f1", "gene_f1"]}
                        u["state"] = best_u["state"]
                    u_dks.append(u["dks"])
                    u_pdks.append(u["phen_dks"])
                    u_gdks.append(u["gene_dks"])
                    u_ppl.append(u["overall_ppl"])
                    u_pppl.append(u["phen_ppl"])
                    u_gppl.append(u["gene_ppl"])
                    u_pf1.append(u["phen_f1"])
                    u_gf1.append(u["gene_f1"])
                    u_state.append(u["state"])
                else:
                    u_dks.append(np.nan)
                    u_pdks.append(np.nan)
                    u_gdks.append(np.nan)
                    u_ppl.append(np.nan)
                    u_pppl.append(np.nan)
                    u_gppl.append(np.nan)
                    u_pf1.append(np.nan)
                    u_gf1.append(np.nan)
                    u_state.append(None)

                # Consensus match
                c_recs = [cons_lookup["by_did"][p] for p in did_parts if p in cons_lookup["by_did"]]
                if not c_recs:
                    c_recs = [cons_lookup["by_mondo"][g] for g in sorted(gold_set) if g in cons_lookup["by_mondo"]]
                if c_recs:
                    avg_low = int(round(float(np.mean([x["n_models_low_dks"] for x in c_recs]))))
                    grp = "4/4 High-DKS" if avg_low == 0 else ("4/4 Systemic Low-DKS" if avg_low == 4 else "Mixed (1-3 Low-DKS)")
                    avg_gz = int(round(float(np.mean([x["n_models_gene_zero"] for x in c_recs]))))
                    ggrp = "4/4 Gene Hit" if avg_gz == 0 else ("4/4 Gene F1 = 0" if avg_gz == 4 else "Mixed (1-3 Gene Hit)")
                    c_nlow.append(avg_low)
                    c_grp.append(grp)
                    c_ngz.append(avg_gz)
                    c_ggrp.append(ggrp)
                else:
                    c_nlow.append(np.nan)
                    c_grp.append(None)
                    c_ngz.append(np.nan)
                    c_ggrp.append(None)

            df["Hier1_Hit_Rank"] = h1_ranks
            df["Hier1_Top1"] = h1_t1
            df["Hier1_Top3"] = h1_t3
            df["Hier1_Top5"] = h1_t5
            df["Hier1_Top10"] = h1_t10
            df["Hier1_MRR"] = h1_mrr
            df["Best_Top10_Relation"] = best_rels
            df["upstream_dks"] = u_dks
            df["upstream_phen_dks"] = u_pdks
            df["upstream_gene_dks"] = u_gdks
            df["upstream_overall_ppl"] = u_ppl
            df["upstream_phen_ppl"] = u_pppl
            df["upstream_gene_ppl"] = u_gppl
            df["upstream_phen_f1"] = u_pf1
            df["upstream_gene_f1"] = u_gf1
            df["upstream_state"] = u_state
            df["consensus_n_low_dks"] = c_nlow
            df["consensus_group"] = c_grp
            df["consensus_n_gene_zero"] = c_ngz
            df["gene_consensus_group"] = c_ggrp

            keep_cols = [
                "model", "model_slug", "cohort", "modality", "subset", "case_id",
                "hpo_count", "disease_id", "MONDO_id", "MONDO_name", "in_9172_benchmark",
                "Exact_Hit_Rank", "Top1_Hit", "Top3_Hit", "Top5_Hit", "Top10_Hit", "MRR",
                "Hier1_Hit_Rank", "Hier1_Top1", "Hier1_Top3", "Hier1_Top5", "Hier1_Top10", "Hier1_MRR",
                "Best_Top10_Relation",
                "upstream_dks", "upstream_phen_dks", "upstream_gene_dks",
                "upstream_overall_ppl", "upstream_phen_ppl", "upstream_gene_ppl",
                "upstream_phen_f1", "upstream_gene_f1", "upstream_state",
                "consensus_n_low_dks", "consensus_group",
                "consensus_n_gene_zero", "gene_consensus_group",
            ]
            all_records.append(df[keep_cols])

    master = pd.concat(all_records, ignore_index=True)
    linked = master[master["upstream_state"].notna()].copy()
    print(f"\nMaster rows: {len(master):,} | Linked to 7,559 upstream knowledge: {len(linked):,} ({100*len(linked)/len(master):.2f}%)")

    # 1. Overall performance (with MONDO-clustered bootstrap 95% CIs)
    perf_rows = []
    for m_name, _ in MODELS:
        for cohort_name, modality in COHORTS:
            sub = master[(master["model"] == m_name) & (master["cohort"] == cohort_name)]
            perf_rows.append({"model": m_name, "cohort": cohort_name, "modality": modality, **summarize_group(sub, with_cluster_ci=True)})
        # Pooled Phenotype+Gene
        sub_pg = master[(master["model"] == m_name) & (master["modality"] == "Phenotype+Gene")]
        perf_rows.append({"model": m_name, "cohort": "ALL_Phenotype+Gene", "modality": "Phenotype+Gene", **summarize_group(sub_pg, with_cluster_ci=True)})
        # Pooled ALL 4
        sub_all = master[master["model"] == m_name]
        perf_rows.append({"model": m_name, "cohort": "ALL_4_COHORTS", "modality": "All", **summarize_group(sub_all, with_cluster_ci=True)})
    overall_df = pd.DataFrame(perf_rows)

    # 2. RareBench subset breakdown
    rb_rows = []
    rb_all = master[master["cohort"] == "RareBench"]
    for m_name, _ in MODELS:
        for sub_name in ["RAMEDIS", "LIRICAL", "HMS", "MME"]:
            sub = rb_all[(rb_all["model"] == m_name) & (rb_all["subset"] == sub_name)]
            rb_rows.append({"model": m_name, "subset": sub_name, **summarize_group(sub)})
    rb_df = pd.DataFrame(rb_rows)

    # 3. Upstream PPL-DKS Quadrant -> Downstream Diagnosis
    quad_rows = []
    stat_rows = []
    scopes = [
        ("ALL_4_COHORTS", linked),
        ("Phenotype+Gene (FGDD+PS+MyGene2)", linked[linked["modality"] == "Phenotype+Gene"]),
        ("Phenotype-only (RareBench)", linked[linked["modality"] == "Phenotype-only"]),
        ("FGDD", linked[linked["cohort"] == "FGDD"]),
        ("PhenopacketStore", linked[linked["cohort"] == "PhenopacketStore"]),
        ("SHEPHERD_MyGene2", linked[linked["cohort"] == "SHEPHERD_MyGene2"]),
    ]
    for scope_name, scope_df in scopes:
        for m_name, _ in MODELS:
            mdf = scope_df[scope_df["model"] == m_name]
            for q in QUADRANT_ORDER:
                qdf = mdf[mdf["upstream_state"] == q]
                if len(qdf) > 0:
                    quad_rows.append({"scope": scope_name, "model": m_name, "quadrant": q, **summarize_group(qdf)})
            # High-DKS vs Low-DKS summary & tests
            hi = mdf[mdf["upstream_state"].isin(["Stable Knowledge", "Unstable Knowledge"])]
            lo = mdf[mdf["upstream_state"].isin(["Knowledge Blind Spot", "Confident Hallucination"])]
            sk = mdf[mdf["upstream_state"] == "Stable Knowledge"]
            bs = mdf[mdf["upstream_state"] == "Knowledge Blind Spot"]
            ch = mdf[mdf["upstream_state"] == "Confident Hallucination"]
            if len(hi) > 5 and len(lo) > 5:
                _, p_mrr_hl = stats.mannwhitneyu(hi["MRR"], lo["MRR"], alternative="two-sided")
                _, p_t1_hl = stats.chi2_contingency([[int(hi["Top1_Hit"].sum()), len(hi) - int(hi["Top1_Hit"].sum())],
                                                     [int(lo["Top1_Hit"].sum()), len(lo) - int(lo["Top1_Hit"].sum())]])[:2]
                _, p_mrr_sk_bs = stats.mannwhitneyu(sk["MRR"], bs["MRR"], alternative="two-sided") if len(sk) > 5 and len(bs) > 5 else (np.nan, np.nan)
                _, p_mrr_ch_bs = stats.mannwhitneyu(ch["MRR"], bs["MRR"], alternative="two-sided") if len(ch) > 5 and len(bs) > 5 else (np.nan, np.nan)
                cb_t1 = cluster_bootstrap_diff_ci(
                    hi["Top1_Hit"].to_numpy() * 100.0, hi["MONDO_id"].to_numpy(),
                    lo["Top1_Hit"].to_numpy() * 100.0, lo["MONDO_id"].to_numpy(),
                    n_boot=2000, seed=42,
                )
                cb_mrr = cluster_bootstrap_diff_ci(
                    hi["MRR"].to_numpy(), hi["MONDO_id"].to_numpy(),
                    lo["MRR"].to_numpy(), lo["MONDO_id"].to_numpy(),
                    n_boot=2000, seed=42,
                )
                stat_rows.append({
                    "scope": scope_name,
                    "model": m_name,
                    "n_high_dks": len(hi),
                    "n_low_dks": len(lo),
                    "high_dks_top1": round(100.0 * hi["Top1_Hit"].mean(), 2),
                    "low_dks_top1": round(100.0 * lo["Top1_Hit"].mean(), 2),
                    "delta_top1_pp": round(100.0 * (hi["Top1_Hit"].mean() - lo["Top1_Hit"].mean()), 2),
                    "delta_top1_ci_low": round(cb_t1["ci_low"], 2),
                    "delta_top1_ci_high": round(cb_t1["ci_high"], 2),
                    "p_cluster_top1_high_vs_low": cb_t1["p_cluster_wald"],
                    "high_dks_top10": round(100.0 * hi["Top10_Hit"].mean(), 2),
                    "low_dks_top10": round(100.0 * lo["Top10_Hit"].mean(), 2),
                    "delta_top10_pp": round(100.0 * (hi["Top10_Hit"].mean() - lo["Top10_Hit"].mean()), 2),
                    "high_dks_mrr": round(float(hi["MRR"].mean()), 4),
                    "low_dks_mrr": round(float(lo["MRR"].mean()), 4),
                    "delta_mrr": round(float(hi["MRR"].mean() - lo["MRR"].mean()), 4),
                    "delta_mrr_ci_low": round(cb_mrr["ci_low"], 4),
                    "delta_mrr_ci_high": round(cb_mrr["ci_high"], 4),
                    "p_cluster_mrr_high_vs_low": cb_mrr["p_cluster_wald"],
                    "p_mrr_high_vs_low": p_mrr_hl,
                    "p_top1_high_vs_low": p_t1_hl,
                    "stable_mrr": round(float(sk["MRR"].mean()), 4) if len(sk) else np.nan,
                    "blind_spot_mrr": round(float(bs["MRR"].mean()), 4) if len(bs) else np.nan,
                    "conf_halluc_mrr": round(float(ch["MRR"].mean()), 4) if len(ch) else np.nan,
                    "p_mrr_stable_vs_blind": p_mrr_sk_bs,
                    "p_mrr_halluc_vs_blind": p_mrr_ch_bs,
                })
    quad_df = pd.DataFrame(quad_rows)
    stat_df = pd.DataFrame(stat_rows)

    # 4. Continuous disease-level Spearman correlation: Upstream features -> Downstream MRR / Top1 / Top10
    corr_rows = []
    up_metrics = [
        "upstream_dks", "upstream_phen_dks", "upstream_gene_dks",
        "upstream_phen_f1", "upstream_gene_f1",
        "upstream_overall_ppl", "upstream_phen_ppl", "upstream_gene_ppl",
    ]
    for scope_name, scope_df in scopes:
        for m_name, _ in MODELS:
            mdf = scope_df[scope_df["model"] == m_name]
            dis_agg = mdf.groupby("MONDO_id", as_index=False).agg(
                n_cases=("case_id", "count"),
                exact_top1=("Top1_Hit", "mean"),
                exact_top10=("Top10_Hit", "mean"),
                exact_mrr=("MRR", "mean"),
                hier1_mrr=("Hier1_MRR", "mean"),
                **{col: (col, "mean") for col in up_metrics},
            )
            row_out: dict[str, Any] = {"scope": scope_name, "model": m_name, "n_diseases": len(dis_agg)}
            for col in up_metrics:
                valid = dis_agg[[col, "exact_mrr", "exact_top1", "exact_top10"]].dropna()
                if len(valid) >= 10:
                    rho_mrr, p_mrr = stats.spearmanr(valid[col], valid["exact_mrr"])
                    rho_t1, _ = stats.spearmanr(valid[col], valid["exact_top1"])
                    row_out[f"rho_mrr__{col.replace('upstream_', '')}"] = round(float(rho_mrr), 4)
                    row_out[f"p_mrr__{col.replace('upstream_', '')}"] = float(p_mrr)
                    row_out[f"rho_top1__{col.replace('upstream_', '')}"] = round(float(rho_t1), 4)
            corr_rows.append(row_out)
    corr_df = pd.DataFrame(corr_rows)

    # 5. Cross-model consensus (Primary: Absolute Gene F1 == 0 consensus + Supplementary: median-split DKS)
    cons_rows = []
    cons5_rows = []
    gcons_rows = []
    gcons5_rows = []
    gcons_test_rows = []
    level_labels = {
        4: "4/4 High (Shared Mastery)",
        3: "3/4 High",
        2: "2/4 High",
        1: "1/4 High",
        0: "0/4 High (Shared Blind Spot)",
    }
    glevel_labels = {
        4: "4/4 Gene Hit (Shared Mastery)",
        3: "3/4 Gene Hit",
        2: "2/4 Gene Hit",
        1: "1/4 Gene Hit",
        0: "0/4 Gene Hit (4/4 Gene F1 = 0)",
    }
    for scope_name, scope_df in scopes[:3]:
        for m_name, _ in MODELS:
            mdf = scope_df[(scope_df["model"] == m_name) & (scope_df["consensus_group"].notna())]
            for cg in ["4/4 High-DKS", "Mixed (1-3 Low-DKS)", "4/4 Systemic Low-DKS"]:
                sub = mdf[mdf["consensus_group"] == cg]
                if len(sub):
                    cons_rows.append({"scope": scope_name, "model": m_name, "consensus_group": cg, **summarize_group(sub, with_cluster_ci=True)})
            mdf5 = scope_df[(scope_df["model"] == m_name) & (scope_df["consensus_n_low_dks"].notna())].copy()
            mdf5["n_models_high"] = 4 - mdf5["consensus_n_low_dks"].astype(int)
            for nh in [4, 3, 2, 1, 0]:
                sub5 = mdf5[mdf5["n_models_high"] == nh]
                if len(sub5):
                    cons5_rows.append({
                        "scope": scope_name,
                        "model": m_name,
                        "n_models_high": nh,
                        "consensus_level": level_labels[nh],
                        **summarize_group(sub5, with_cluster_ci=True),
                    })

            # Primary absolute gene-failure consensus (4/4 Gene Hit -> 0/4 Gene Hit [4/4 Gene F1 = 0])
            gmdf = scope_df[(scope_df["model"] == m_name) & (scope_df["gene_consensus_group"].notna())]
            for gcg in ["4/4 Gene Hit", "Mixed (1-3 Gene Hit)", "4/4 Gene F1 = 0"]:
                sub = gmdf[gmdf["gene_consensus_group"] == gcg]
                if len(sub):
                    gcons_rows.append({"scope": scope_name, "model": m_name, "gene_consensus_group": gcg, **summarize_group(sub, with_cluster_ci=True)})
            gmdf5 = scope_df[(scope_df["model"] == m_name) & (scope_df["consensus_n_gene_zero"].notna())].copy()
            gmdf5["n_models_gene_hit"] = 4 - gmdf5["consensus_n_gene_zero"].astype(int)
            for nh in [4, 3, 2, 1, 0]:
                sub5 = gmdf5[gmdf5["n_models_gene_hit"] == nh]
                if len(sub5):
                    gcons5_rows.append({
                        "scope": scope_name,
                        "model": m_name,
                        "n_models_gene_hit": nh,
                        "consensus_level": glevel_labels[nh],
                        **summarize_group(sub5, with_cluster_ci=True),
                    })
            # Cluster-bootstrap test: 4/4 Gene Hit vs 4/4 Gene F1 = 0
            g_hit4 = gmdf[gmdf["gene_consensus_group"] == "4/4 Gene Hit"]
            g_zero4 = gmdf[gmdf["gene_consensus_group"] == "4/4 Gene F1 = 0"]
            if len(g_hit4) > 5 and len(g_zero4) > 5:
                cb_t1 = cluster_bootstrap_diff_ci(
                    g_hit4["Top1_Hit"].to_numpy() * 100.0, g_hit4["MONDO_id"].to_numpy(),
                    g_zero4["Top1_Hit"].to_numpy() * 100.0, g_zero4["MONDO_id"].to_numpy(),
                    n_boot=2000, seed=42,
                )
                cb_t10 = cluster_bootstrap_diff_ci(
                    g_hit4["Top10_Hit"].to_numpy() * 100.0, g_hit4["MONDO_id"].to_numpy(),
                    g_zero4["Top10_Hit"].to_numpy() * 100.0, g_zero4["MONDO_id"].to_numpy(),
                    n_boot=2000, seed=42,
                )
                cb_mrr = cluster_bootstrap_diff_ci(
                    g_hit4["MRR"].to_numpy(), g_hit4["MONDO_id"].to_numpy(),
                    g_zero4["MRR"].to_numpy(), g_zero4["MONDO_id"].to_numpy(),
                    n_boot=2000, seed=42,
                )
                gcons_test_rows.append({
                    "scope": scope_name,
                    "model": m_name,
                    "n_cases_4hit": len(g_hit4),
                    "n_mondo_4hit": cb_t1["n_clusters_a"],
                    "n_cases_4zero": len(g_zero4),
                    "n_mondo_4zero": cb_t1["n_clusters_b"],
                    "top1_4hit": round(100.0 * g_hit4["Top1_Hit"].mean(), 2),
                    "top1_4zero": round(100.0 * g_zero4["Top1_Hit"].mean(), 2),
                    "delta_top1_pp": round(cb_t1["diff"], 2),
                    "delta_top1_ci_low": round(cb_t1["ci_low"], 2),
                    "delta_top1_ci_high": round(cb_t1["ci_high"], 2),
                    "p_cluster_top1": cb_t1["p_cluster_wald"],
                    "top10_4hit": round(100.0 * g_hit4["Top10_Hit"].mean(), 2),
                    "top10_4zero": round(100.0 * g_zero4["Top10_Hit"].mean(), 2),
                    "delta_top10_pp": round(cb_t10["diff"], 2),
                    "delta_top10_ci_low": round(cb_t10["ci_low"], 2),
                    "delta_top10_ci_high": round(cb_t10["ci_high"], 2),
                    "p_cluster_top10": cb_t10["p_cluster_wald"],
                    "mrr_4hit": round(float(g_hit4["MRR"].mean()), 4),
                    "mrr_4zero": round(float(g_zero4["MRR"].mean()), 4),
                    "delta_mrr": round(cb_mrr["diff"], 4),
                    "delta_mrr_ci_low": round(cb_mrr["ci_low"], 4),
                    "delta_mrr_ci_high": round(cb_mrr["ci_high"], 4),
                    "p_cluster_mrr": cb_mrr["p_cluster_wald"],
                })
    cons_out_df = pd.DataFrame(cons_rows)
    cons5_out_df = pd.DataFrame(cons5_rows)
    gcons_out_df = pd.DataFrame(gcons_rows)
    gcons5_out_df = pd.DataFrame(gcons5_rows)
    gcons_test_df = pd.DataFrame(gcons_test_rows)

    # 6. Error granularity & cohort difficulty decomposition
    gran_rows = []
    for m_name, _ in MODELS:
        for cohort_name, modality in COHORTS:
            sub = master[(master["model"] == m_name) & (master["cohort"] == cohort_name)]
            sub_l = sub[sub["upstream_state"].notna()]
            vc = sub["Best_Top10_Relation"].value_counts(normalize=True)
            gran_rows.append({
                "model": m_name,
                "cohort": cohort_name,
                "modality": modality,
                "n_cases": len(sub),
                "n_unique_mondo": int(sub["MONDO_id"].nunique()),
                "pct_exact_top10": round(100.0 * vc.get("exact", 0.0), 2),
                "pct_parent_child_only_top10": round(100.0 * vc.get("parent_child_1hop", 0.0), 2),
                "pct_sibling_only_top10": round(100.0 * vc.get("sibling", 0.0), 2),
                "pct_miss_top10": round(100.0 * vc.get("miss", 0.0), 2),
                "mean_upstream_dks": round(float(sub_l["upstream_dks"].mean()), 3),
                "pct_low_dks_cases": round(100.0 * sub_l["upstream_state"].isin(["Knowledge Blind Spot", "Confident Hallucination"]).mean(), 2),
                "pct_4of4_low_dks_cases": round(100.0 * (sub_l["consensus_group"] == "4/4 Systemic Low-DKS").mean(), 2),
                "pct_4of4_gene_zero_cases": round(100.0 * (sub_l["gene_consensus_group"] == "4/4 Gene F1 = 0").mean(), 2),
            })
    gran_df = pd.DataFrame(gran_rows)

    # 7. Disease-level linked summary for plotting
    disease_linked = (
        linked.groupby(["model", "cohort", "modality", "MONDO_id", "MONDO_name", "upstream_state", "consensus_group", "gene_consensus_group"], as_index=False)
        .agg(
            n_cases=("case_id", "count"),
            exact_top1=("Top1_Hit", "mean"),
            exact_top10=("Top10_Hit", "mean"),
            exact_mrr=("MRR", "mean"),
            hier1_top1=("Hier1_Top1", "mean"),
            hier1_top10=("Hier1_Top10", "mean"),
            hier1_mrr=("Hier1_MRR", "mean"),
            upstream_dks=("upstream_dks", "mean"),
            upstream_phen_dks=("upstream_phen_dks", "mean"),
            upstream_gene_dks=("upstream_gene_dks", "mean"),
            upstream_overall_ppl=("upstream_overall_ppl", "mean"),
            upstream_phen_ppl=("upstream_phen_ppl", "mean"),
            upstream_gene_ppl=("upstream_gene_ppl", "mean"),
        )
    )

    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        overall_df.to_excel(writer, sheet_name="overall_performance", index=False)
        rb_df.to_excel(writer, sheet_name="rarebench_subsets", index=False)
        quad_df.to_excel(writer, sheet_name="linkage_by_quadrant", index=False)
        stat_df.to_excel(writer, sheet_name="high_vs_low_dks_tests", index=False)
        corr_df.to_excel(writer, sheet_name="disease_level_correlations", index=False)
        gcons_out_df.to_excel(writer, sheet_name="gene_consensus_diag", index=False)
        gcons5_out_df.to_excel(writer, sheet_name="gene_consensus_5level", index=False)
        gcons_test_df.to_excel(writer, sheet_name="gene_consensus_cluster_tests", index=False)
        cons_out_df.to_excel(writer, sheet_name="cross_model_consensus_diag", index=False)
        cons5_out_df.to_excel(writer, sheet_name="cross_model_consensus_5level", index=False)
        gran_df.to_excel(writer, sheet_name="granularity_and_difficulty", index=False)
        disease_linked.to_excel(writer, sheet_name="disease_level_linked", index=False)

    print(f"\nSaved complete downstream analysis to {OUT_PATH}\n")

    # Print executive highlights
    print("=== 1. OVERALL PERFORMANCE (EXACT vs HIER-1HOP) ===")
    print(overall_df[overall_df["cohort"].isin(["FGDD", "PhenopacketStore", "SHEPHERD_MyGene2", "RareBench", "ALL_4_COHORTS"])][
        ["model", "cohort", "n_cases", "exact_top1", "exact_top10", "exact_mrr", "hier1_top1", "hier1_top10", "hier1_mrr"]
    ].to_string(index=False))

    print("\n=== 2. HIGH-DKS vs LOW-DKS DOWNSTREAM DIAGNOSIS GAP ===")
    print(stat_df[stat_df["scope"].isin(["ALL_4_COHORTS", "Phenotype+Gene (FGDD+PS+MyGene2)", "Phenotype-only (RareBench)"])][
        ["scope", "model", "high_dks_top1", "low_dks_top1", "delta_top1_pp", "high_dks_mrr", "low_dks_mrr", "p_mrr_high_vs_low", "stable_mrr", "blind_spot_mrr", "conf_halluc_mrr"]
    ].to_string(index=False))

    print("\n=== 3. DISEASE-LEVEL SPEARMAN RHO (UPSTREAM -> DOWNSTREAM EXACT MRR) ===")
    print(corr_df[corr_df["scope"].isin(["Phenotype+Gene (FGDD+PS+MyGene2)", "Phenotype-only (RareBench)", "PhenopacketStore", "FGDD"])][
        ["scope", "model", "n_diseases", "rho_mrr__dks", "rho_mrr__phen_dks", "rho_mrr__gene_dks", "rho_mrr__overall_ppl", "rho_mrr__phen_ppl", "rho_mrr__gene_ppl"]
    ].to_string(index=False))

    print("\n=== 4. 4-MODEL CONSENSUS (4/4 HIGH vs MIXED vs 4/4 SYSTEMIC LOW) ===")
    print(cons_out_df[cons_out_df["scope"] == "ALL_4_COHORTS"][
        ["model", "consensus_group", "n_cases", "exact_top1", "exact_top10", "exact_mrr", "hier1_top10"]
    ].to_string(index=False))

    print("\n=== 5. GRANULARITY & COHORT DIFFICULTY DECOMPOSITION ===")
    print(gran_df[gran_df["model"] == "KIMI-k3.1-pro"].to_string(index=False))


if __name__ == "__main__":
    main()
