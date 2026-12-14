"""Standardize and evaluate the 1,000-case real multi-gene LLM diagnosis experiment (16,000 calls).

Stages:
  --standardize : Resolves all predicted diagnosis strings in PhenopacketStore_multigene_1000_raw.jsonl
                  across all available models using:
                    1. Existing 48,718-entry Full OntologyAligner cache (diagnosis_mondo_full_oa_mapping.json)
                    2. Exact canonical MONDO names & EXACT synonyms (MONDO_terms_260706.jsonl)
                    3. Full MONDO OntologyAligner (OAR Top-5 + LCR + selective HGR via gpt-6.1-sol)
                       saved to a resumable checkpoint (multigene_mondo_full_oa_checkpoint.jsonl).
  --evaluate    : Evaluates all 4 models across paired 1-gene baseline (k=0), random_k5 (6 genes),
                  random_k10 (11 genes), tier1_k5 (6 genes), and tier1_k10 (11 genes):
                    - Real Top-1 / Top-10 / MRR / Hier-1 accuracy & drop vs 1-gene baseline (with MONDO-cluster 95% CIs)
                    - Bystander hijacking rate (overall and stratified by true-gene Stage 1 Tier 1/2/3)
                    - Real-inference Stage 1 failure prediction AUROC/AUPRC (Min/Mean/Median/Max Gene PPL + DeLong tests)
                    - Stage 2 HPO/OMIM shortlist check degradation under Tier-1 bystander hijacking
                  Saves to code/summary_metrics/multigene_real_inference_analysis.xlsx.

Usage:
  C:/Software/Anaconda/envs/ML/python.exe code/diagnosis/standardize_and_eval_multigene.py --standardize --workers 15
  python code/diagnosis/standardize_and_eval_multigene.py --evaluate
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DIAGNOSIS_DIR = Path(__file__).resolve().parent
CODE_DIR = DIAGNOSIS_DIR.parent
REPO_ROOT = CODE_DIR.parent
RESULTS_ROOT = DIAGNOSIS_DIR / "Results"
QUESTIONS_DIR = DIAGNOSIS_DIR / "Questions"
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
KP_RES = CODE_DIR / "knowledge_probing" / "results"
OBO_PATH = DIAGNOSIS_DIR / "mondo-260706.obo"
DKS_PATH = SUMMARY_DIR / "all_models_dks_and_states.xlsx"
CONSENSUS_PATH = SUMMARY_DIR / "cross_model_comparison.xlsx"

QUESTIONS_JSONL = QUESTIONS_DIR / "PhenopacketStore_multigene_1000_questions.jsonl"
EXISTING_OA_JSON = RESULTS_ROOT / "diagnosis_mondo_full_oa_mapping.json"
MG_OA_CHECKPOINT = RESULTS_ROOT / "multigene_mondo_full_oa_checkpoint.jsonl"
MG_OAR_CACHE = RESULTS_ROOT / "multigene_mondo_oar_top5_cache.jsonl"
OUT_XLSX = SUMMARY_DIR / "multigene_real_inference_analysis.xlsx"

MODELS = [
    ("Qwen4-max", "qwen4-max", "Qwen4-max"),
    ("KIMI-k3.1-pro", "kimi-k3.1-pro", "KIMI-k3.1-pro"),
    ("DeepSeek-V4.1-Flash-1017", "deepseek-v4-flash", "DeepSeek-V4.1-Flash"),
    ("Llama 4 Maverick", "llama-4-maverick", "Llama 4 Maverick"),
]

ARM_META = [
    ("baseline_k0", "Baseline (1 gene)", 0, 1),
    ("random_k5", "Random rare-disease gene pool", 5, 6),
    ("random_k10", "Random rare-disease gene pool", 10, 11),
    ("tier1_k5", "Consensus 4/4 Tier-1 bystander pool", 5, 6),
    ("tier1_k10", "Consensus 4/4 Tier-1 bystander pool", 10, 11),
]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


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


def load_existing_mapping() -> tuple[dict[str, str], dict[str, str]]:
    """Return (lower_str -> MONDO_id, MONDO_id -> name) from existing OA cache + MONDO terms."""
    str_to_mondo: dict[str, str] = {}
    id_to_name: dict[str, str] = {}

    terms_path = CODE_DIR / "MONDO_OntologyAligner" / "MONDO" / "MONDO_terms_260706.jsonl"
    with open(terms_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            mid = str(obj["MONDO_id"]).strip()
            nm = normalize_text(obj.get("name", ""))
            if nm:
                id_to_name[mid] = nm
                str_to_mondo.setdefault(nm.lower(), mid)
            for syn in obj.get("synonym", []) or []:
                if isinstance(syn, str):
                    m = re.match(r'^"(.+?)"\s+EXACT\b', syn)
                    if m:
                        s = normalize_text(m.group(1))
                        if s:
                            str_to_mondo.setdefault(s.lower(), mid)

    if EXISTING_OA_JSON.exists():
        with open(EXISTING_OA_JSON, "r", encoding="utf-8") as f:
            oa_cache = json.load(f)
        for k, v in oa_cache.items():
            kl = normalize_text(k).lower()
            mid = str(v.get("MONDO_id", "No Match")).strip()
            str_to_mondo.setdefault(kl, mid)

    if MG_OA_CHECKPOINT.exists():
        with open(MG_OA_CHECKPOINT, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("ok"):
                    str_to_mondo[str(rec["diagnosis_key"])] = str(rec["MONDO_id"]).strip()

    return str_to_mondo, id_to_name


def collect_all_multigene_mentions() -> dict[str, tuple[str, int]]:
    """Collect unique diagnosis mentions (lower -> (rep_string, count)) across all available raw JSONLs."""
    counts: dict[str, int] = defaultdict(int)
    reps: dict[str, str] = {}
    for _, m_slug, _ in MODELS:
        raw_path = RESULTS_ROOT / m_slug / "PhenopacketStore_multigene_1000_raw.jsonl"
        if not raw_path.exists():
            continue
        seen_item: dict[str, dict[str, Any]] = {}
        with open(raw_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("status") == "ok" and rec.get("response_json"):
                    seen_item[rec["item_id"]] = rec
        for rec in seen_item.values():
            preds = json.loads(rec["response_json"])["ranked_diagnoses"][:10]
            for p in preds:
                s = normalize_text(p)
                if not s:
                    continue
                kl = s.lower()
                counts[kl] += 1
                reps.setdefault(kl, s)
    return {kl: (reps[kl], cnt) for kl, cnt in counts.items()}


def run_standardize(workers: int = 15, rpm: int = 0, oar_only: bool = False) -> None:
    """Standardize all novel diagnosis strings from multi-gene raw JSONLs via Full MONDO OntologyAligner."""
    sys.path.insert(0, str(DIAGNOSIS_DIR))
    import chromadb  # noqa: E402
    import torch  # noqa: E402
    import standardize_diagnosis_mondo_full_oa as s_oa  # noqa: E402

    str_to_mondo, _ = load_existing_mapping()
    mentions = collect_all_multigene_mentions()
    novel_keys = sorted([kl for kl in mentions if kl not in str_to_mondo])
    total_mentions = sum(cnt for _, cnt in mentions.values())
    novel_mentions = sum(mentions[kl][1] for kl in novel_keys)

    print(
        f"Collected {len(mentions):,} unique strings ({total_mentions:,} mentions) across available models.\n"
        f"Already mapped: {len(mentions) - len(novel_keys):,} unique ({total_mentions - novel_mentions:,} mentions, "
        f"{100.0*(total_mentions - novel_mentions)/max(total_mentions,1):.2f}%).\n"
        f"Novel strings to standardize via Full MONDO OA: {len(novel_keys):,} unique ({novel_mentions:,} mentions).",
        flush=True,
    )
    if not novel_keys:
        print("All strings are already standardized!", flush=True)
        return

    # Load already-retrieved OAR Top-5 candidates cache
    oar_cache: dict[str, list[dict[str, Any]]] = {}
    if MG_OAR_CACHE.exists():
        with open(MG_OAR_CACHE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    oar_cache[obj["diagnosis_key"]] = obj["candidates"]

    need_oar = [kl for kl in novel_keys if kl not in oar_cache]
    settings = s_oa.load_settings(s_oa.CONFIG_FILE)
    spec = s_oa.oa_config.ONTOLOGIES["mondo"]
    terms = s_oa.oa_resources.load_terms("mondo")

    if need_oar:
        print(f"Running OAR Top-5 retrieval for {len(need_oar):,} novel strings...", flush=True)
        texts = [mentions[kl][0] for kl in need_oar]
        emb_resolver = s_oa.LocalEmbeddingResolver(settings.embedding_api, s_oa.EMBED_CACHE_PATH)
        try:
            raw_vecs, emb_stats = emb_resolver.resolve(texts)
            print(f"Embeddings resolved: {emb_stats}", flush=True)
        finally:
            emb_resolver.close()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        proj_model = s_oa.oa_oar.load_projection("mondo", device=device)
        projected = s_oa.oa_oar.project_matrix(proj_model, raw_vecs, batch_size=1024)
        del raw_vecs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        chroma_client = chromadb.PersistentClient(path=str(spec.index_path))
        collection = chroma_client.get_collection(spec.collection_name)
        cands_list = s_oa.retrieve_top5_mondo(projected, collection, terms)

        with open(MG_OAR_CACHE, "a", encoding="utf-8") as f:
            for kl, cands in zip(need_oar, cands_list):
                oar_cache[kl] = cands
                f.write(json.dumps({"diagnosis_key": kl, "raw_diagnosis": mentions[kl][0], "candidates": cands}, ensure_ascii=False) + "\n")
        print(f"Saved OAR Top-5 cache -> {MG_OAR_CACHE}", flush=True)

    if oar_only:
        print("Finished --oar-only pass.", flush=True)
        return

    # Run Full MONDO OA (LCR + selective HGR)
    work_items = [
        {
            "diagnosis_key": kl,
            "raw_diagnosis": mentions[kl][0],
            "mention_count": mentions[kl][1],
            "candidates": oar_cache[kl],
        }
        for kl in novel_keys
    ]
    worker = s_oa.FullMondoOAWorker(settings.ontology_aligner_llm_api, terms, rpm=rpm, max_attempts=8)
    write_lock = threading.Lock()
    t0 = time.time()
    ok_cnt = 0
    err_cnt = 0

    print(f"Running Full MONDO OA (LCR+HGR) on {len(work_items):,} strings with workers={workers}...", flush=True)
    with open(MG_OA_CHECKPOINT, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(worker.process_item, it) for it in work_items]
            for i_done, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                if rec.get("ok"):
                    ok_cnt += 1
                else:
                    err_cnt += 1
                with write_lock:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                if i_done % 250 == 0 or i_done == len(work_items):
                    dt = time.time() - t0
                    rate = i_done / dt if dt > 0 else 0.0
                    eta = (len(work_items) - i_done) / rate / 60.0 if rate > 0 else 0.0
                    print(f"[Full-OA] {i_done:,}/{len(work_items):,} (ok={ok_cnt:,}, err={err_cnt:,}) | {rate:.2f}/s | ETA {eta:.1f} min", flush=True)

    print(f"Standardization pass complete: ok={ok_cnt:,}, err={err_cnt:,}, elapsed={(time.time()-t0)/60.0:.2f} min", flush=True)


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


def eval_predictions(gold_set: set[str], pred_ids: list[str], parents: dict[str, set[str]], children: dict[str, set[str]]):
    ex_rank = None
    for i, pid in enumerate(pred_ids[:10], 1):
        if pid in gold_set:
            ex_rank = i
            break
    one_hop = set(gold_set)
    for g in gold_set:
        one_hop.update(parents.get(g, set()))
        one_hop.update(children.get(g, set()))
    h1_rank = None
    for i, pid in enumerate(pred_ids[:10], 1):
        if pid in one_hop:
            h1_rank = i
            break
    return {
        "Top1_Hit": 1 if ex_rank == 1 else 0,
        "Top10_Hit": 1 if (ex_rank is not None and ex_rank <= 10) else 0,
        "MRR": 1.0 / ex_rank if ex_rank is not None else 0.0,
        "Hier1_Top1": 1 if h1_rank == 1 else 0,
        "Hier1_Top10": 1 if (h1_rank is not None and h1_rank <= 10) else 0,
        "Hier1_MRR": 1.0 / h1_rank if h1_rank is not None else 0.0,
    }


def run_evaluate() -> None:
    sys.path.insert(0, str(CODE_DIR))
    from stats_utils import (  # noqa: E402
        cluster_bootstrap_auroc_ci,
        cluster_bootstrap_diff_ci,
        cluster_bootstrap_mean_ci,
        delong_roc_ci,
        delong_roc_test,
    )

    print("Loading MONDO ontology, mapping dictionary, and 1,000-case multi-gene questions...")
    parents, children, exact_xref, general_xref = parse_mondo_hierarchy_and_xrefs(OBO_PATH)
    str_to_mondo, _ = load_existing_mapping()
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

    # Load questions
    q_items: dict[str, dict[str, Any]] = {}
    cases_meta: dict[str, dict[str, Any]] = {}
    with open(QUESTIONS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                q_items[it["item_id"]] = it
                cases_meta.setdefault(it["case_id"], it)
    print(f"Loaded {len(q_items):,} multi-gene items across {len(cases_meta):,} cases.")

    # Build curated HPO/OMIM gold gene <-> MONDO mapping from benchmark JSONL (same across models)
    gold_mondo_gids: dict[str, set[str]] = defaultdict(set)
    gold_mondo_gsyms: dict[str, set[str]] = defaultdict(set)
    with open(KP_RES / "qwen4-max_standardized.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            did = str(obj["disease_id"]).strip().replace("Orphanet:", "ORPHA:")
            mid = str(obj.get("MONDO_id") or "").strip() or did_to_mondo.get(did, "")
            if mid:
                gold_mondo_gids[mid].update(parse_id_set(obj.get("gold_ncbi_gene_id")))
                gold_mondo_gsyms[mid].update(parse_sym_set(obj.get("gold_gene_symbol")))

    acc_rows: list[dict[str, Any]] = []
    drop_rows: list[dict[str, Any]] = []
    hijack_tier_rows: list[dict[str, Any]] = []
    auroc_rows: list[dict[str, Any]] = []
    delong_rows: list[dict[str, Any]] = []
    stage2_rows: list[dict[str, Any]] = []

    for _m_key, m_slug, m_lbl in MODELS:
        raw_path = RESULTS_ROOT / m_slug / "PhenopacketStore_multigene_1000_raw.jsonl"
        if not raw_path.exists():
            print(f"[SKIP] Missing {raw_path}")
            continue

        # Load model's gene perplexity table
        dks_df = pd.read_excel(DKS_PATH, sheet_name=m_slug)
        did_gpct: dict[str, float] = {}
        for _, r in dks_df.iterrows():
            did = str(r["disease_id"]).strip().replace("Orphanet:", "ORPHA:")
            did_gpct[did] = float(r["gene_ppl_pct"]) if pd.notna(r["gene_ppl_pct"]) else np.nan

        model_gid_gpct: dict[str, list[float]] = defaultdict(list)
        model_gsym_gpct: dict[str, list[float]] = defaultdict(list)
        with open(KP_RES / f"{m_slug}_standardized.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                did = str(obj["disease_id"]).strip().replace("Orphanet:", "ORPHA:")
                gpct = did_gpct.get(did, np.nan)
                if pd.isna(gpct):
                    continue
                for g in obj.get("gene_ids") or []:
                    if g is not None and str(g).strip():
                        model_gid_gpct[str(g).strip()].append(gpct)
                for g in obj.get("answer_genes") or []:
                    if g is not None and str(g).strip():
                        model_gsym_gpct[str(g).strip().upper()].append(gpct)

        def gene_score(gid: str, gsym: str) -> tuple[float, str]:
            vals = model_gid_gpct.get(gid) or model_gsym_gpct.get(gsym.upper()) or []
            if not vals:
                return 101.0, "Tier 3 (Blind spot)"
            s = float(np.min(vals))
            return s, ("Tier 1 (Low risk)" if s <= 50.0 else "Tier 2 (Moderate)")

        # Load 1-gene baseline (k=0) from PhenopacketStore_diagnosis_standardized.xlsx for the exact 1,000 cases
        base_df = pd.read_excel(RESULTS_ROOT / m_slug / "PhenopacketStore_diagnosis_standardized.xlsx")
        base_map = {str(r["case_id"]).strip(): r for _, r in base_df.iterrows()}

        # Load multi-gene raw responses
        mg_raw: dict[str, dict[str, Any]] = {}
        with open(raw_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("status") == "ok" and rec.get("response_json"):
                        mg_raw[rec["item_id"]] = rec

        print(f"[{m_lbl}] Loaded {len(mg_raw):,}/4,000 multi-gene responses.", flush=True)

        # Build per-arm evaluation DataFrames
        arm_dfs: dict[str, pd.DataFrame] = {}

        # Baseline k=0
        b_rows = []
        for cid, meta in cases_meta.items():
            brow = base_map[cid]
            gold_set = {m.strip() for m in re.split(r"[;,]\s*", str(meta["MONDO_id"]).strip()) if m.strip()}
            pred_ids = json.loads(str(brow["Predicted_MONDO_IDs"]))
            ev = eval_predictions(gold_set, pred_ids, parents, children)
            tg_score, tg_tier = gene_score(meta["true_gene_id"], meta["true_gene_symbol"])
            p1 = pred_ids[0] if pred_ids else None
            omim_true = 1 if (p1 and p1 in gold_mondo_gids and (meta["true_gene_id"] in gold_mondo_gids[p1] or meta["true_gene_symbol"] in gold_mondo_gsyms[p1])) else 0
            b_rows.append({
                "case_id": cid,
                "MONDO_id": meta["MONDO_id"],
                "true_gene_tier": tg_tier,
                "true_gene_score": tg_score,
                "min_score": tg_score,
                "mean_score": tg_score,
                "median_score": tg_score,
                "max_score": tg_score,
                "bystander_hijack_top1": 0,
                "omim_match_true": omim_true,
                "omim_match_any_cand": omim_true,
                "omim_false_pass": 0,
                **ev,
            })
        arm_dfs["baseline_k0"] = pd.DataFrame(b_rows)

        # Multi-gene arms
        unmapped_mentions = 0
        total_mg_mentions = 0
        for arm_id, _, _, _ in ARM_META[1:]:
            rows = []
            for cid, meta in cases_meta.items():
                item_id = f"{cid}__{arm_id}"
                if item_id not in mg_raw:
                    continue
                it = q_items[item_id]
                raw_preds = json.loads(mg_raw[item_id]["response_json"])["ranked_diagnoses"][:10]
                pred_ids = []
                for p in raw_preds:
                    total_mg_mentions += 1
                    kl = normalize_text(p).lower()
                    mid = str_to_mondo.get(kl, "No Match")
                    if kl not in str_to_mondo:
                        unmapped_mentions += 1
                    pred_ids.append(mid)

                gold_set = {m.strip() for m in re.split(r"[;,]\s*", str(it["MONDO_id"]).strip()) if m.strip()}
                ev = eval_predictions(gold_set, pred_ids, parents, children)
                tg_score, tg_tier = gene_score(it["true_gene_id"], it["true_gene_symbol"])
                cand_scores = [gene_score(gid, gsym)[0] for gid, gsym in zip(it["candidate_gene_ids"], it["candidate_gene_symbols"])]

                p1 = pred_ids[0] if pred_ids else None
                dist_gids = set(it["distractor_gene_ids"])
                dist_syms = {s.upper() for s in it["distractor_gene_symbols"]}
                cand_gids = set(it["candidate_gene_ids"])
                cand_syms = {s.upper() for s in it["candidate_gene_symbols"]}

                omim_true = 1 if (p1 and p1 in gold_mondo_gids and (it["true_gene_id"] in gold_mondo_gids[p1] or it["true_gene_symbol"].upper() in gold_mondo_gsyms[p1])) else 0
                omim_dist = 1 if (p1 and p1 in gold_mondo_gids and (bool(dist_gids & gold_mondo_gids[p1]) or bool(dist_syms & gold_mondo_gsyms[p1]))) else 0
                omim_any = 1 if (p1 and p1 in gold_mondo_gids and (bool(cand_gids & gold_mondo_gids[p1]) or bool(cand_syms & gold_mondo_gsyms[p1]))) else 0
                # Bystander hijacking: Top-1 prediction is NOT the true disease/gene, and IS a disease linked to one of the distractor genes!
                hijack = 1 if (ev["Top1_Hit"] == 0 and omim_true == 0 and omim_dist == 1) else 0
                # Stage 2 false pass: shortlist HPO/OMIM check passes because Top-1 matches a bystander gene (yet prediction is wrong!)
                s2_false_pass = 1 if (ev["Top1_Hit"] == 0 and omim_any == 1) else 0

                rows.append({
                    "case_id": cid,
                    "MONDO_id": it["MONDO_id"],
                    "true_gene_tier": tg_tier,
                    "true_gene_score": tg_score,
                    "min_score": float(np.min(cand_scores)),
                    "mean_score": float(np.mean(cand_scores)),
                    "median_score": float(np.median(cand_scores)),
                    "max_score": float(np.max(cand_scores)),
                    "bystander_hijack_top1": hijack,
                    "omim_match_true": omim_true,
                    "omim_match_any_cand": omim_any,
                    "omim_false_pass": s2_false_pass,
                    **ev,
                })
            arm_dfs[arm_id] = pd.DataFrame(rows)

        if unmapped_mentions > 0:
            print(f"  [WARN] {m_lbl}: {unmapped_mentions:,}/{total_mg_mentions:,} mentions still not in mapping dictionary!")

        # 1. Summarize accuracy, hijacking, and Stage 2 check per arm
        base_df_m = arm_dfs["baseline_k0"].set_index("case_id")
        for arm_id, pool_lbl, k_dist, n_genes in ARM_META:
            df = arm_dfs[arm_id]
            if len(df) == 0:
                continue
            cl = df["MONDO_id"].to_numpy()
            t1_m, t1_lo, t1_hi = cluster_bootstrap_mean_ci(df["Top1_Hit"].to_numpy() * 100.0, cl, n_boot=2000, seed=42)
            t10_m, t10_lo, t10_hi = cluster_bootstrap_mean_ci(df["Top10_Hit"].to_numpy() * 100.0, cl, n_boot=2000, seed=42)
            mrr_m, mrr_lo, mrr_hi = cluster_bootstrap_mean_ci(df["MRR"].to_numpy(), cl, n_boot=2000, seed=42)
            hj_m, hj_lo, hj_hi = cluster_bootstrap_mean_ci(df["bystander_hijack_top1"].to_numpy() * 100.0, cl, n_boot=2000, seed=42)

            acc_rows.append({
                "model": m_lbl,
                "arm": arm_id,
                "distractor_pool": pool_lbl,
                "n_distractor_genes": k_dist,
                "total_candidate_genes": n_genes,
                "n_cases": len(df),
                "n_unique_mondo": int(df["MONDO_id"].nunique()),
                "exact_top1": round(t1_m, 2),
                "top1_ci_low": round(t1_lo, 2),
                "top1_ci_high": round(t1_hi, 2),
                "exact_top10": round(t10_m, 2),
                "top10_ci_low": round(t10_lo, 2),
                "top10_ci_high": round(t10_hi, 2),
                "exact_mrr": round(mrr_m, 4),
                "mrr_ci_low": round(mrr_lo, 4),
                "mrr_ci_high": round(mrr_hi, 4),
                "hier1_top10": round(float(df["Hier1_Top10"].mean()) * 100.0, 2),
                "bystander_hijack_rate": round(hj_m, 2),
                "hijack_ci_low": round(hj_lo, 2),
                "hijack_ci_high": round(hj_hi, 2),
                "stage2_any_match_rate": round(float(df["omim_match_any_cand"].mean()) * 100.0, 2),
                "stage2_true_match_rate": round(float(df["omim_match_true"].mean()) * 100.0, 2),
                "stage2_false_pass_rate_all": round(float(df["omim_false_pass"].mean()) * 100.0, 2),
            })

            # Paired drop vs baseline_k0
            if arm_id != "baseline_k0":
                common = df["case_id"].tolist()
                b_sub = base_df_m.loc[common].reset_index()
                d_t1 = (df["Top1_Hit"].to_numpy() - b_sub["Top1_Hit"].to_numpy()) * 100.0
                d_t10 = (df["Top10_Hit"].to_numpy() - b_sub["Top10_Hit"].to_numpy()) * 100.0
                d_mrr = df["MRR"].to_numpy() - b_sub["MRR"].to_numpy()
                dt1_m, dt1_lo, dt1_hi = cluster_bootstrap_mean_ci(d_t1, cl, n_boot=2000, seed=42)
                dt10_m, dt10_lo, dt10_hi = cluster_bootstrap_mean_ci(d_t10, cl, n_boot=2000, seed=42)
                dmrr_m, dmrr_lo, dmrr_hi = cluster_bootstrap_mean_ci(d_mrr, cl, n_boot=2000, seed=42)
                drop_rows.append({
                    "model": m_lbl,
                    "arm": arm_id,
                    "distractor_pool": pool_lbl,
                    "total_candidate_genes": n_genes,
                    "n_paired": len(df),
                    "delta_top1_pp": round(dt1_m, 2),
                    "delta_top1_ci_low": round(dt1_lo, 2),
                    "delta_top1_ci_high": round(dt1_hi, 2),
                    "delta_top10_pp": round(dt10_m, 2),
                    "delta_top10_ci_low": round(dt10_lo, 2),
                    "delta_top10_ci_high": round(dt10_hi, 2),
                    "delta_mrr": round(dmrr_m, 4),
                    "delta_mrr_ci_low": round(dmrr_lo, 4),
                    "delta_mrr_ci_high": round(dmrr_hi, 4),
                })

            # Bystander hijacking & accuracy stratified by True-Gene Stage 1 Risk Tier
            for tier_lbl in ["Tier 1 (Low risk)", "Tier 2 (Moderate)", "Tier 3 (Blind spot)"]:
                sub_t = df[df["true_gene_tier"] == tier_lbl]
                if len(sub_t) == 0:
                    continue
                hijack_tier_rows.append({
                    "model": m_lbl,
                    "arm": arm_id,
                    "distractor_pool": pool_lbl,
                    "total_candidate_genes": n_genes,
                    "true_gene_tier": tier_lbl,
                    "n_cases": len(sub_t),
                    "exact_top1": round(float(sub_t["Top1_Hit"].mean()) * 100.0, 2),
                    "exact_top10": round(float(sub_t["Top10_Hit"].mean()) * 100.0, 2),
                    "bystander_hijack_rate": round(float(sub_t["bystander_hijack_top1"].mean()) * 100.0, 2),
                    "stage2_any_match_rate": round(float(sub_t["omim_match_any_cand"].mean()) * 100.0, 2),
                })

            # Real-inference Failure Prediction AUROC / AUPRC (Min/Mean/Median/Max Gene PPL + Stage 2 shortlist check + Two-Stage)
            y10 = (1 - df["Top10_Hit"].to_numpy()).astype(int)
            y1 = (1 - df["Top1_Hit"].to_numpy()).astype(int)
            s2_shortlist_score = (1.0 - df["omim_match_any_cand"].to_numpy(dtype=float))
            two_stage_mean = s2_shortlist_score * 100.0 + df["mean_score"].to_numpy(dtype=float)
            two_stage_max = s2_shortlist_score * 100.0 + df["max_score"].to_numpy(dtype=float)

            agg_map = {
                "min_across_genes": df["min_score"].to_numpy(dtype=float),
                "mean_across_genes": df["mean_score"].to_numpy(dtype=float),
                "median_across_genes": df["median_score"].to_numpy(dtype=float),
                "max_across_genes": df["max_score"].to_numpy(dtype=float),
                "true_gene_oracle": df["true_gene_score"].to_numpy(dtype=float),
                "stage2_shortlist_omim": s2_shortlist_score,
                "two_stage_mean_plus_shortlist_omim": two_stage_mean,
                "two_stage_max_plus_shortlist_omim": two_stage_max,
            }
            for agg_lbl, sc in agg_map.items():
                a10, _, lo10, hi10 = delong_roc_ci(y10, sc)
                a1, _, lo1, hi1 = delong_roc_ci(y1, sc)
                ap10 = float(average_precision_score(y10, sc)) if len(np.unique(y10)) > 1 else np.nan
                ap1 = float(average_precision_score(y1, sc)) if len(np.unique(y1)) > 1 else np.nan
                _, _, c10_lo, c10_hi = cluster_bootstrap_auroc_ci(y10, sc, cl, n_boot=1000, seed=42)
                auroc_rows.append({
                    "model": m_lbl,
                    "arm": arm_id,
                    "distractor_pool": pool_lbl,
                    "n_distractor_genes": k_dist,
                    "total_candidate_genes": n_genes,
                    "aggregation": agg_lbl,
                    "n_cases": len(df),
                    "top10_fail_auroc": round(a10, 4),
                    "top10_delong_ci_low": round(lo10, 4),
                    "top10_delong_ci_high": round(hi10, 4),
                    "top10_cluster_ci_low": round(c10_lo, 4),
                    "top10_cluster_ci_high": round(c10_hi, 4),
                    "top10_fail_auprc": round(ap10, 4),
                    "top1_fail_auroc": round(a1, 4),
                    "top1_delong_ci_low": round(lo1, 4),
                    "top1_delong_ci_high": round(hi1, 4),
                    "top1_fail_auprc": round(ap1, 4),
                })

            # Paired DeLong tests between aggregation rules on multi-gene arms
            if arm_id != "baseline_k0":
                for sa, sb in [
                    ("mean_across_genes", "min_across_genes"),
                    ("max_across_genes", "min_across_genes"),
                    ("max_across_genes", "mean_across_genes"),
                    ("mean_across_genes", "stage2_shortlist_omim"),
                    ("max_across_genes", "stage2_shortlist_omim"),
                    ("two_stage_mean_plus_shortlist_omim", "stage2_shortlist_omim"),
                    ("two_stage_max_plus_shortlist_omim", "stage2_shortlist_omim"),
                ]:
                    res = delong_roc_test(y10, agg_map[sa], agg_map[sb])
                    delong_rows.append({
                        "model": m_lbl,
                        "arm": arm_id,
                        "distractor_pool": pool_lbl,
                        "total_candidate_genes": n_genes,
                        "signal_a": sa,
                        "signal_b": sb,
                        "auroc_a": round(res["auc_a"], 4),
                        "auroc_b": round(res["auc_b"], 4),
                        "delta_auroc": round(res["delta_auc"], 4),
                        "ci_low": round(res["ci_low"], 4),
                        "ci_high": round(res["ci_high"], 4),
                        "delong_p_value": res["p_value"],
                    })

            # Stage 2 verification precision under shortlist
            passed_s2 = df[df["omim_match_any_cand"] == 1]
            failed_s2 = df[df["omim_match_any_cand"] == 0]
            stage2_rows.append({
                "model": m_lbl,
                "arm": arm_id,
                "distractor_pool": pool_lbl,
                "total_candidate_genes": n_genes,
                "n_passed_s2": len(passed_s2),
                "pct_passed_s2": round(100.0 * len(passed_s2) / len(df), 2),
                "passed_s2_top1_acc": round(float(passed_s2["Top1_Hit"].mean()) * 100.0, 2) if len(passed_s2) else np.nan,
                "passed_s2_top10_acc": round(float(passed_s2["Top10_Hit"].mean()) * 100.0, 2) if len(passed_s2) else np.nan,
                "passed_s2_bystander_hijack_pct": round(float(passed_s2["bystander_hijack_top1"].mean()) * 100.0, 2) if len(passed_s2) else np.nan,
                "failed_s2_top1_acc": round(float(failed_s2["Top1_Hit"].mean()) * 100.0, 2) if len(failed_s2) else np.nan,
                "failed_s2_top10_acc": round(float(failed_s2["Top10_Hit"].mean()) * 100.0, 2) if len(failed_s2) else np.nan,
            })

    acc_df = pd.DataFrame(acc_rows)
    drop_df = pd.DataFrame(drop_rows)
    hj_df = pd.DataFrame(hijack_tier_rows)
    auroc_df = pd.DataFrame(auroc_rows)
    delong_df = pd.DataFrame(delong_rows)
    s2_df = pd.DataFrame(stage2_rows)

    tmp = OUT_XLSX.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        acc_df.to_excel(writer, sheet_name="accuracy_and_hijacking", index=False)
        drop_df.to_excel(writer, sheet_name="paired_drop_vs_1gene", index=False)
        hj_df.to_excel(writer, sheet_name="hijacking_by_true_tier", index=False)
        auroc_df.to_excel(writer, sheet_name="real_multigene_auroc", index=False)
        delong_df.to_excel(writer, sheet_name="delong_tests", index=False)
        s2_df.to_excel(writer, sheet_name="stage2_shortlist_degradation", index=False)
    os.replace(tmp, OUT_XLSX)
    print(f"\nSaved complete real multi-gene evaluation -> {OUT_XLSX}\n")

    print("=== 1. REAL ACCURACY & BYSTANDER HIJACKING BY ARM ===")
    print(acc_df[["model", "arm", "exact_top1", "exact_top10", "exact_mrr", "bystander_hijack_rate", "stage2_any_match_rate"]].to_string(index=False))

    print("\n=== 2. REAL MULTI-GENE TOP-10 FAILURE AUROC (Min/Mean/Median/Max vs Stage2 Shortlist) ===")
    piv = auroc_df[auroc_df["aggregation"].isin(["min_across_genes", "mean_across_genes", "median_across_genes", "max_across_genes", "stage2_shortlist_omim"])].pivot(
        index=["arm", "aggregation"], columns="model", values="top10_fail_auroc"
    )
    print(piv.to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--oar-only", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--rpm", type=int, default=0)
    args = parser.parse_args()
    if args.standardize:
        run_standardize(workers=args.workers, rpm=args.rpm, oar_only=args.oar_only)
    if args.evaluate:
        run_evaluate()
    if not args.standardize and not args.evaluate:
        print("Specify --standardize and/or --evaluate")


if __name__ == "__main__":
    main()
