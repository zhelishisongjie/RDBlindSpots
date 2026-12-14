"""Compute complete, untruncated PPL metrics directly from *_checkpoint.jsonl files.

Saves lightweight Excel workbooks WITHOUT the huge `token_info` JSON column
(which otherwise hits Excel's 32,767-character cell limit), while preserving all
full raw `token_info` records inside `*_checkpoint.jsonl`.

Outputs under `code/knowledge_probing/results/`:
  - `<slug>_parsed.xlsx`: clean disease-level workbook with parsed phenotypes/genes
    and pre-computed phenotype/gene/overall PPL columns (no `token_info` column).
  - `<slug>_ppl.xlsx`: dedicated PPL metrics table for each model.
  - `all_models_ppl_summary.xlsx`: side-by-side summary quantiles across all models.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
REPO_ROOT = CODE_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "results"
QUESTIONS_PATH = REPO_ROOT / "data" / "benchmarks" / "disease_to_phenotype_to_gene_with_questions.xlsx"

sys.path.insert(0, str(CODE_DIR))
from metrics_utils import (  # noqa: E402
    add_ppl_quartile_column,
    collect_item_ppl_records,
    ppl_from_logprobs,
    row_ppl_metric_block,
)


def atomic_save_excel(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.xlsx")
    df.to_excel(tmp, index=False)
    os.replace(tmp, path)


def compute_for_model(slug: str, base_df: pd.DataFrame) -> dict[str, object]:
    ckpt_path = RESULTS_DIR / f"{slug}_checkpoint.jsonl"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ok_records: dict[int, dict] = {}
    with open(ckpt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("ok"):
                ok_records[int(rec["idx"])] = rec

    df = base_df.copy()
    n_rows = len(df)
    answers = []
    answer_phenotypes = []
    answer_genes = []
    ppl_rows = []
    over_32k = 0

    for idx in range(n_rows):
        rec = ok_records.get(idx)
        if rec is None:
            answers.append(pd.NA)
            answer_phenotypes.append("[]")
            answer_genes.append("[]")
            ppl_rows.append(
                {
                    "phenotype_ppl_item_count": 0,
                    "phenotype_ppl_token_count": 0,
                    "phenotype_ppl_logprob_sum": math.nan,
                    "phenotype_corpus_ppl": math.nan,
                    "phenotype_mean_item_ppl": math.nan,
                    "gene_ppl_item_count": 0,
                    "gene_ppl_token_count": 0,
                    "gene_ppl_logprob_sum": math.nan,
                    "gene_corpus_ppl": math.nan,
                    "gene_mean_item_ppl": math.nan,
                    "overall_ppl_item_count": 0,
                    "overall_ppl_token_count": 0,
                    "overall_ppl_logprob_sum": math.nan,
                    "overall_corpus_ppl": math.nan,
                    "overall_log_ppl": math.nan,
                }
            )
            continue

        if len(rec.get("token_info", "")) > 32767:
            over_32k += 1

        answers.append(rec["answer"])
        answer_phenotypes.append(rec["answer_phenotypes"])
        answer_genes.append(rec["answer_genes"])

        row_proxy = {
            "disease_id": df.at[idx, "disease_id"],
            "disease_name": df.at[idx, "disease_name"],
            "token_info": rec["token_info"],
            "answer_phenotypes": rec["answer_phenotypes"],
            "answer_genes": rec["answer_genes"],
        }
        item_recs = collect_item_ppl_records(row_proxy)
        pb = row_ppl_metric_block("phenotype", item_recs)
        gb = row_ppl_metric_block("gene", item_recs)

        overall_items = pb["phenotype_ppl_item_count"] + gb["gene_ppl_item_count"]
        overall_tokens = pb["phenotype_ppl_token_count"] + gb["gene_ppl_token_count"]
        overall_lp_sum = pb["phenotype_ppl_logprob_sum"] + gb["gene_ppl_logprob_sum"]
        overall_ppl = ppl_from_logprobs(overall_lp_sum, overall_tokens)
        overall_log_ppl = math.log(overall_ppl) if (not math.isnan(overall_ppl) and overall_ppl > 0) else math.nan

        ppl_rows.append(
            {
                **pb,
                **gb,
                "overall_ppl_item_count": overall_items,
                "overall_ppl_token_count": overall_tokens,
                "overall_ppl_logprob_sum": overall_lp_sum,
                "overall_corpus_ppl": overall_ppl,
                "overall_log_ppl": overall_log_ppl,
            }
        )

    df["answer"] = answers
    df["answer_phenotypes"] = answer_phenotypes
    df["answer_genes"] = answer_genes

    ppl_df = pd.DataFrame(ppl_rows)
    ppl_df["phenotype_ppl_percentile"] = ppl_df["phenotype_corpus_ppl"].rank(pct=True) * 100.0
    ppl_df["gene_ppl_percentile"] = ppl_df["gene_corpus_ppl"].rank(pct=True) * 100.0
    ppl_df["overall_ppl_percentile"] = ppl_df["overall_corpus_ppl"].rank(pct=True) * 100.0

    add_ppl_quartile_column(ppl_df, "phenotype_corpus_ppl", "phenotype_ppl_quartile")
    add_ppl_quartile_column(ppl_df, "gene_corpus_ppl", "gene_ppl_quartile")
    add_ppl_quartile_column(ppl_df, "overall_corpus_ppl", "overall_ppl_quartile")

    full_df = pd.concat([df, ppl_df], axis=1)

    # 1. Save lightweight parsed Excel WITHOUT `token_info` (ready for standardize_phenotypes.py)
    parsed_path = RESULTS_DIR / f"{slug}_parsed.xlsx"
    atomic_save_excel(full_df, parsed_path)

    # 2. Save dedicated compact PPL table
    ppl_only_cols = ["disease_id", "disease_name"] + list(ppl_df.columns)
    ppl_path = RESULTS_DIR / f"{slug}_ppl.xlsx"
    atomic_save_excel(full_df[ppl_only_cols], ppl_path)

    # Compute summary stats
    ov = ppl_df["overall_corpus_ppl"].dropna()
    ph = ppl_df["phenotype_corpus_ppl"].dropna()
    gn = ppl_df["gene_corpus_ppl"].dropna()

    summary = {
        "model": slug,
        "n_total": n_rows,
        "n_completed": len(ok_records),
        "n_token_info_over_32k_rescued": over_32k,
        "n_overall_ppl_valid": int(ov.notna().sum()),
        "overall_ppl_p10": float(ov.quantile(0.10)),
        "overall_ppl_p25": float(ov.quantile(0.25)),
        "overall_ppl_median": float(ov.quantile(0.50)),
        "overall_ppl_p75": float(ov.quantile(0.75)),
        "overall_ppl_p90": float(ov.quantile(0.90)),
        "overall_ppl_mean": float(ov.mean()),
        "phenotype_ppl_median": float(ph.median()),
        "phenotype_ppl_valid": int(ph.notna().sum()),
        "gene_ppl_median": float(gn.median()),
        "gene_ppl_valid": int(gn.notna().sum()),
    }
    print(
        f"[{slug:18s}] ok={len(ok_records)}/{n_rows} | rescued>32k={over_32k:2d} | "
        f"overall_PPL: p25={summary['overall_ppl_p25']:.4f}, med={summary['overall_ppl_median']:.4f}, "
        f"p75={summary['overall_ppl_p75']:.4f} | phen_med={summary['phenotype_ppl_median']:.4f} | "
        f"gene_med={summary['gene_ppl_median']:.4f}",
        flush=True,
    )
    return summary


def main() -> None:
    base_df = pd.read_excel(QUESTIONS_PATH)
    ckpts = sorted(RESULTS_DIR.glob("*_checkpoint.jsonl"))
    if not ckpts:
        raise FileNotFoundError(f"No *_checkpoint.jsonl files found in {RESULTS_DIR}")

    summaries = []
    for ckpt in ckpts:
        slug = ckpt.name.replace("_checkpoint.jsonl", "")
        summaries.append(compute_for_model(slug, base_df))

    summary_df = pd.DataFrame(summaries)
    summary_path = RESULTS_DIR / "all_models_ppl_summary.xlsx"
    atomic_save_excel(summary_df, summary_path)
    print(f"\nSaved combined summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
