"""Live reverse gene probing for out-of-catalog Top-1 predicted diseases.

For any Top-1 predicted diagnosis whose MONDO ID is outside the precomputed 9,172-disease
upstream audit table (e.g., broad parent terms or unmapped strings), queries the exact same
LLM using the identical structured probing prompt, decoding temperature (0.6), disabled
reasoning mode, and token logprobs=True as the main knowledge audit.

Then computes untruncated phenotype/gene/overall token perplexity via `metrics_utils.py`
and standardizes predicted genes to official NCBI Gene IDs via `standardize_genes_ncbi.py`.

Outputs under `code/diagnosis/Results/live_reverse_probing/`:
- `<slug>_ooc_reverse_probe.jsonl`: resumable raw checkpoint with full token_info
- `all_models_ooc_reverse_probed.xlsx`: clean summary table across all 4 models
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import threading
from typing import Any

from openai import OpenAI
import pandas as pd
from tqdm import tqdm

DIAGNOSIS_DIR = Path(__file__).resolve().parent
CODE_DIR = DIAGNOSIS_DIR.parent
REPO_ROOT = CODE_DIR.parent
RESULTS_ROOT = DIAGNOSIS_DIR / "Results"
LIVE_DIR = RESULTS_ROOT / "live_reverse_probing"
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
DKS_PATH = SUMMARY_DIR / "all_models_dks_and_states.xlsx"
QUESTIONS_PATH = REPO_ROOT / "data" / "benchmarks" / "disease_to_phenotype_to_gene_with_questions.xlsx"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "knowledge_probing"))

from knowledge_runner import fetch_one, load_model_config  # noqa: E402
from metrics_utils import collect_item_ppl_records, ppl_from_logprobs, row_ppl_metric_block  # noqa: E402
from standardize_genes_ncbi import (  # noqa: E402
    NA_UNMAPPED_GENE,
    build_gene_vocabulary,
    parse_semicolon_ids,
    standardize_gene_string,
)

MODELS = [
    ("Qwen4-max", "qwen4-max"),
    ("KIMI-k3.1-pro", "kimi-k3.1-pro"),
    ("DeepSeek-V4.1-Flash-1017", "deepseek-v4-flash"),
    ("Llama 4 Maverick", "llama-4-maverick"),
]

COHORTS = ["PhenopacketStore", "FGDD", "SHEPHERD_MyGene2", "RareBench"]


def collect_ooc_targets(slug: str) -> list[dict[str, str]]:
    """Collect unique Top-1 predicted diseases not already covered by the 9,172 benchmark."""
    dks_df = pd.read_excel(DKS_PATH, sheet_name=slug, usecols=["MONDO_id"])
    bench_mondos = {str(m).strip() for m in dks_df["MONDO_id"].dropna() if str(m).strip() and str(m).strip() != "nan"}

    seen: dict[str, dict[str, str]] = {}
    for cohort in COHORTS:
        df = pd.read_excel(RESULTS_ROOT / slug / f"{cohort}_diagnosis_standardized.xlsx")
        for _, row in df.iterrows():
            pids = json.loads(str(row["Predicted_MONDO_IDs"]))
            pnames = json.loads(str(row["Predicted_MONDO_Names"]))
            raw_list = json.loads(str(row["Diagnosis_Response"]))["ranked_diagnoses"]

            p1 = pids[0] if pids else None
            p1_name = str(pnames[0]).strip() if pnames else ""
            raw1 = str(raw_list[0]).strip() if raw_list else ""

            if p1 and p1 in bench_mondos:
                continue

            if p1 and p1 != "NO_MATCH" and p1_name and p1_name != "NO_MATCH":
                key = f"MONDO::{p1}"
                query_name = p1_name
                mondo_id = p1
            else:
                query_name = raw1
                key = f"RAW::{query_name.lower()}"
                mondo_id = "UNMAPPED"

            if query_name and key not in seen:
                seen[key] = {
                    "probe_key": key,
                    "pred_mondo_id": mondo_id,
                    "query_disease_name": query_name,
                    "question": f"What phenotypes and genes are associated with the disease: {query_name}?",
                }
    return list(seen.values())


def run_probing_for_model(model_key: str, slug: str, targets: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = LIVE_DIR / f"{slug}_ooc_reverse_probe.jsonl"

    done: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("ok") and rec.get("probe_key"):
                    done[rec["probe_key"]] = rec

    pending = [t for t in targets if t["probe_key"] not in done]
    print(f"[{model_key}] Total OOC targets={len(targets)} | Cached={len(done)} | Pending={len(pending)}")

    if not pending:
        return done

    cfg = load_model_config(model_key)
    workers = int(cfg.get("max_concurrency", 4))
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=90.0)
    write_lock = threading.Lock()
    errors = 0

    with open(ckpt_path, "a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(fetch_one, client, cfg, t["question"]): t for t in pending}
            for fut in tqdm(as_completed(fut_map), total=len(fut_map), desc=f"Live probe {slug}"):
                t = fut_map[fut]
                try:
                    raw_answer, token_info, phenotypes, genes = fut.result()
                    rec = {
                        "ok": True,
                        "probe_key": t["probe_key"],
                        "pred_mondo_id": t["pred_mondo_id"],
                        "query_disease_name": t["query_disease_name"],
                        "answer": raw_answer,
                        "token_info": json.dumps(token_info, ensure_ascii=False),
                        "answer_phenotypes": json.dumps(phenotypes, ensure_ascii=False),
                        "answer_genes": json.dumps(genes, ensure_ascii=False),
                    }
                    done[t["probe_key"]] = rec
                except Exception as exc:
                    errors += 1
                    rec = {
                        "ok": False,
                        "probe_key": t["probe_key"],
                        "pred_mondo_id": t["pred_mondo_id"],
                        "query_disease_name": t["query_disease_name"],
                        "error": str(exc),
                    }
                with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()

    print(f"[{model_key}] Finished live probing: ok={len(done)}/{len(targets)} | errors={errors}")
    return done


def main() -> None:
    # Build official HGNC + NCBI gene standardization tables (identical to main audit)
    qdf = pd.read_excel(QUESTIONS_PATH, usecols=["ncbi_gene_id"])
    gold_gene_ids: set[str] = set()
    for val in qdf["ncbi_gene_id"]:
        gold_gene_ids.update(parse_semicolon_ids(val))
    tiers, _ = build_gene_vocabulary(gold_gene_ids)

    all_rows: list[dict[str, Any]] = []
    for model_key, slug in MODELS:
        targets = collect_ooc_targets(slug)
        done = run_probing_for_model(model_key, slug, targets)

        for t in targets:
            rec = done.get(t["probe_key"])
            if rec is None:
                continue
            row_proxy = {
                "disease_id": t["pred_mondo_id"],
                "disease_name": t["query_disease_name"],
                "token_info": rec["token_info"],
                "answer_phenotypes": rec["answer_phenotypes"],
                "answer_genes": rec["answer_genes"],
            }
            item_recs = collect_item_ppl_records(row_proxy)
            pb = row_ppl_metric_block("phenotype", item_recs)
            gb = row_ppl_metric_block("gene", item_recs)
            overall_tokens = pb["phenotype_ppl_token_count"] + gb["gene_ppl_token_count"]
            overall_lp_sum = pb["phenotype_ppl_logprob_sum"] + gb["gene_ppl_logprob_sum"]
            overall_ppl = ppl_from_logprobs(overall_lp_sum, overall_tokens)

            genes_raw = json.loads(rec["answer_genes"])
            gene_ids = []
            for g in genes_raw:
                gid, _ = standardize_gene_string(g, tiers, gold_gene_ids)
                if gid != NA_UNMAPPED_GENE:
                    gene_ids.append(gid)

            all_rows.append({
                "model_slug": slug,
                "probe_key": t["probe_key"],
                "pred_mondo_id": t["pred_mondo_id"],
                "query_disease_name": t["query_disease_name"],
                "answer_genes": rec["answer_genes"],
                "gene_ids": json.dumps(gene_ids, ensure_ascii=False),
                "n_genes": len(genes_raw),
                "gene_corpus_ppl": gb["gene_corpus_ppl"],
                "phenotype_corpus_ppl": pb["phenotype_corpus_ppl"],
                "overall_corpus_ppl": overall_ppl,
            })

    out_df = pd.DataFrame(all_rows)
    out_xlsx = LIVE_DIR / "all_models_ooc_reverse_probed.xlsx"
    out_df.to_excel(out_xlsx, index=False)
    print(f"\nSaved standardized live reverse probing summary -> {out_xlsx} ({len(out_df)} rows)")
    print(out_df.groupby("model_slug").agg(
        n_probed=("probe_key", "count"),
        pct_with_gene_ppl=("gene_corpus_ppl", lambda s: round(100.0 * s.notna().mean(), 1)),
        median_gene_ppl=("gene_corpus_ppl", "median"),
        mean_n_genes=("n_genes", "mean"),
    ).to_string())


if __name__ == "__main__":
    main()
