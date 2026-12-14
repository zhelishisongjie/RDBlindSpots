"""Standardize all 4 models' predicted phenotypes to HPO using the full OntologyAligner
pipeline (OAR Top-5 + LCR + selective HGR) with explicit No-Match abstention.

Resolution hierarchy (no historical OA mapping cache; 100% resumable):
1. `hpo_exact_name`: unambiguous case-insensitive match to active HPO canonical name.
2. `hpo_exact_synonym`: unambiguous case-insensitive match to active HPO `hasExactSynonym`.
3. Full OntologyAligner (`OAR Top-5` -> `LCR` -> selective `HGR` via `gpt-6.1-sol`)
   with explicit `{"ranking": null}` abstention (`"No Match"`).

Usage:
  # Prepare clean input tables only
  python code/knowledge_probing/standardize_phenotypes_full_oa.py --prepare-inputs-only

  # Full run (default concurrency=10, rpm=0; add --apply to export mapping & update *_standardized.jsonl)
  python code/knowledge_probing/standardize_phenotypes_full_oa.py --apply
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "results"
TOOL_DIR = CODE_DIR / "HPO_standardlization_tools"
CONFIG_FILE = TOOL_DIR / "config.local.json"
HPO_JSONL = TOOL_DIR / "resources" / "hpo" / "hp260623.jsonl"
INPUT_DIR = RESULTS_DIR / "full_oa_inputs"
DEFAULT_INPUT_CSV = INPUT_DIR / "phenotype_unique_all.csv"
OAR_TOP1_CSV = RESULTS_DIR / "phenotype_oar_top1_mapping.csv"

EXCLUDED_EXACT_IDS = {"HP:0000001"}  # Root "All"
MODELS = ["deepseek-v4-flash", "kimi-k3.1-pro", "llama-4-maverick", "qwen4-max"]

sys.path.insert(0, str(TOOL_DIR))
from hpo_tools.common import RequestRateLimiter, load_settings  # noqa: E402
from hpo_tools.ontology_aligner import OntologyAligner, _build_graph_context  # noqa: E402
from hpo_tools.retry import RetryableResponseError, run_with_retry  # noqa: E402

HPO_LCR_SYSTEM_PROMPT = """\
You are an expert biomedical ontology curator performing phenotype concept normalization to Human Phenotype Ontology.

# Instructions
1. Rank every candidate concept from the best semantic match to the worst semantic match for the original biomedical text.
2. Evaluate each candidate independently using its preferred name, synonyms, and definition. Prefer exact semantic equivalence and the most specific concept that fully captures the text over broader, narrower, or merely related concepts.
3. Preserve distinctions such as anatomical site, clinical quality, severity, laterality, and disease versus phenotype.
4. Do not infer clinical details that are not stated in the original text, and do not treat the input candidate order as evidence.
5. If none of the 5 candidate concepts is a sound semantic match for the original text (or if you are uncertain whether any candidate accurately matches the text), return {"ranking": null} instead of forcing a match.

# Output format
1. Return exactly one JSON object: either {"ranking":["ID1","ID2","ID3","ID4","ID5"]} (containing every provided candidate ID exactly once) or {"ranking":null} if no candidate is a valid match.
2. Return JSON only. Do not include explanations, scores, comments, or Markdown.
"""

HPO_LCR_USER_PROMPT = """\
The JSON below contains an original biomedical phrase and 5 candidate ontology concepts.

Rank all 5 candidates from best to worst according to how precisely and completely each concept represents the meaning of the original phrase, or return {"ranking": null} if none of the candidates is a sound match.

{input_payload}

Return only the required JSON object (either a complete ranking of all 5 candidate IDs or {"ranking": null}).
"""

HPO_HGR_SYSTEM_PROMPT = """\
You are an expert biomedical ontology curator refining phenotype concept normalization to Human Phenotype Ontology with hierarchy evidence.

# Instructions
1. Use the supplied HPO graph context together with preferred names, synonyms, and definitions to refine the ordering of every candidate concept.
2. The graph context contains explicit is_a paths for highly similar HPO concepts. Do not infer clinical details that are not stated in the original text, and do not treat the input candidate order as evidence.
3. If none of the 5 candidate concepts is a sound semantic match for the original text (or if you are uncertain whether any candidate accurately matches the text), return {"ranking": null} instead of forcing a match.

# Output format
1. Return exactly one JSON object: either {"ranking":["ID1","ID2","ID3","ID4","ID5"]} (containing every provided candidate ID exactly once) or {"ranking":null} if no candidate is a valid match.
2. Return JSON only. Do not include explanations, scores, comments, or Markdown.
"""

HPO_HGR_USER_PROMPT = """\
The JSON below contains an original biomedical phrase, 5 candidate HPO concepts, and additional HPO graph context for several highly similar concepts.

Rank all 5 candidates from best to worst according to how precisely and completely each concept represents the meaning of the original phrase, or return {"ranking": null} if none of the candidates is a sound match.

Some candidates are highly similar. Pay particular attention to the HPO graph relationships and definitions provided for these concepts, and use this information to distinguish them carefully.

{input_payload}

Return only the required JSON object (either a complete ranking of all 5 candidate IDs or {"ranking": null}).
"""


def norm_key(text: str) -> str:
    return " ".join(str(text).strip().split()).lower()


def atomic_save_excel(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.xlsx")
    df.to_excel(tmp, index=False)
    os.replace(tmp, path)


def load_hpo_exact_maps() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Return (id_to_name, exact_name_to_id, exact_synonym_to_id) from hp260623.jsonl."""
    id_to_name: dict[str, str] = {}
    name_cands: dict[str, set[str]] = defaultdict(set)
    syn_cands: dict[str, set[str]] = defaultdict(set)

    with HPO_JSONL.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("is_obsolete"):
                continue
            hid = str(item["HPOid"]).strip()
            name = str(item.get("name") or "").strip()
            if not hid or hid in EXCLUDED_EXACT_IDS:
                continue
            id_to_name[hid] = name
            if name:
                name_cands[norm_key(name)].add(hid)
            for syn in item.get("synonyms", []):
                if not isinstance(syn, dict):
                    continue
                is_exact = (
                    str(syn.get("predicate", "")).strip() == "hasExactSynonym"
                    or str(syn.get("scope", "")).upper() == "EXACT"
                )
                if is_exact and syn.get("text"):
                    sk = norm_key(syn["text"])
                    if sk:
                        syn_cands[sk].add(hid)

    exact_name = {k: next(iter(v)) for k, v in name_cands.items() if len(v) == 1}
    exact_syn = {k: next(iter(v)) for k, v in syn_cands.items() if len(v) == 1 and k not in exact_name}
    return id_to_name, exact_name, exact_syn


def collect_all_model_phenotypes(slugs: list[str]) -> tuple[dict[str, dict[int, list[str]]], dict[str, Counter]]:
    """Read untruncated `answer_phenotypes` from all *_checkpoint.jsonl files."""
    model_rows: dict[str, dict[int, list[str]]] = {}
    key_variants: dict[str, Counter] = {}

    for slug in slugs:
        ckpt = RESULTS_DIR / f"{slug}_checkpoint.jsonl"
        rows_map: dict[int, list[str]] = {}
        with ckpt.open("r", encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not rec.get("ok"):
                    continue
                idx = int(rec["idx"])
                plist = [str(x).strip() for x in json.loads(rec["answer_phenotypes"]) if str(x).strip()]
                rows_map[idx] = plist
                for p in plist:
                    k = norm_key(p)
                    if k:
                        key_variants.setdefault(k, Counter())[p] += 1
        model_rows[slug] = rows_map
        print(f"Loaded {slug}: {len(rows_map):,} rows", flush=True)

    return model_rows, key_variants


def parse_ranking_or_nomatch(content: str, allowed_ids: Sequence[str]) -> list[str] | None:
    """Strictly parse ranking permutation or explicit No-Match abstention (`None`)."""
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        str(content or "").strip(),
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        raise RetryableResponseError("Empty LLM response")
    if cleaned.lower() in {"null", "no match", '"no match"', "none"}:
        return None
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise RetryableResponseError(f"LLM response is not valid JSON: {cleaned!r}") from error

    if payload is None:
        return None
    if isinstance(payload, str):
        if payload.strip().lower() in {"no match", "no_match", "none", "null"}:
            return None
        raise RetryableResponseError(f"Unexpected string JSON payload: {cleaned!r}")
    if not isinstance(payload, dict):
        raise RetryableResponseError(f"LLM response must be JSON object: {cleaned!r}")
    if "ranking" not in payload:
        raise RetryableResponseError(f"LLM response has no 'ranking' key: {cleaned!r}")

    ranking = payload["ranking"]
    if ranking is None:
        return None
    if isinstance(ranking, str):
        if ranking.strip().lower() in {"no match", "no_match", "none", "null"}:
            return None
        raise RetryableResponseError(f"Unexpected string ranking value: {cleaned!r}")
    if isinstance(ranking, list):
        if len(ranking) == 0:
            return None
        values = [str(v).strip() for v in ranking]
        if len(values) == 1 and values[0].lower() in {"no match", "no_match", "none", "null"}:
            return None
        if len(values) != len(allowed_ids) or set(values) != set(allowed_ids):
            raise RetryableResponseError(
                f"LLM ranking is not a complete permutation of supplied candidates: {cleaned!r}"
            )
        return values

    raise RetryableResponseError(f"Invalid 'ranking' type in response: {cleaned!r}")


class FullPhenotypeOAWorker:
    def __init__(self, aligner: OntologyAligner, rpm: int, max_attempts: int = 8) -> None:
        self.aligner = aligner
        self.llm_settings = aligner.settings.ontology_aligner_llm_api
        self.rate_limiter = RequestRateLimiter(rpm) if rpm > 0 else None
        self.max_attempts = max_attempts
        self.thread_local = threading.local()

    def _client(self) -> OpenAI:
        if not hasattr(self.thread_local, "client"):
            kwargs: dict[str, Any] = {
                "api_key": self.llm_settings.api_key,
                "max_retries": 0,
                "timeout": 90.0,
            }
            if self.llm_settings.base_url:
                kwargs["base_url"] = self.llm_settings.base_url
            self.thread_local.client = OpenAI(**kwargs)
        return self.thread_local.client

    def _call_stage(
        self,
        *,
        phenotype: str,
        candidate_ids: Sequence[str],
        graph_context: list[dict[str, Any]] | None,
    ) -> tuple[list[str] | None, dict[str, int]]:
        input_payload: dict[str, Any] = {
            "original_text": phenotype,
            "candidates": self.aligner._candidate_payloads(candidate_ids),
        }
        if graph_context is None:
            system_prompt = HPO_LCR_SYSTEM_PROMPT
            user_template = HPO_LCR_USER_PROMPT
            stage = "LCR"
        else:
            input_payload["hpo_graph_context"] = graph_context
            system_prompt = HPO_HGR_SYSTEM_PROMPT
            user_template = HPO_HGR_USER_PROMPT
            stage = "HGR"

        user_prompt = user_template.replace(
            "{input_payload}",
            json.dumps(input_payload, ensure_ascii=False, indent=2),
        )
        attempts_box = {"attempts": 0}

        def request() -> tuple[list[str] | None, dict[str, int]]:
            attempts_box["attempts"] += 1
            if self.rate_limiter is not None:
                self.rate_limiter.acquire()
            started = time.perf_counter()
            response = self._client().chat.completions.create(
                model=self.llm_settings.model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            elapsed = time.perf_counter() - started
            content = response.choices[0].message.content or ""
            ranking = parse_ranking_or_nomatch(content, candidate_ids)
            usage = response.usage
            meta = {
                "attempts": attempts_box["attempts"],
                "api_seconds": round(elapsed, 4),
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            }
            return ranking, meta

        return run_with_retry(
            request,
            context=f"HPO-FullOA {stage} | {phenotype}",
            max_attempts=self.max_attempts,
        )

    def process_item(self, item: dict[str, Any]) -> dict[str, Any]:
        k = item["phenotype_key"]
        phenotype = item["phenotype_text"]
        candidates = item["candidates"]
        candidate_ids = [str(c["id"]) for c in candidates]
        oar_top1_id = candidate_ids[0]
        oar_top1_score = float(candidates[0]["score"])
        oar_top1_surface = str(candidates[0].get("matched_surface", ""))

        try:
            lcr_ranking, lcr_meta = self._call_stage(
                phenotype=phenotype,
                candidate_ids=candidate_ids,
                graph_context=None,
            )
        except Exception as err:
            return {
                "phenotype_key": k,
                "phenotype_text": phenotype,
                "total_mentions": item["total_mentions"],
                "ok": False,
                "error": f"LCR {type(err).__name__}: {err}",
                "oar_top1_id": oar_top1_id,
                "oar_top1_score": round(oar_top1_score, 6),
                "oar_top1_surface": oar_top1_surface,
                "candidate_ids": candidate_ids,
            }

        hgr_triggered = False
        hgr_meta = {"attempts": 0, "api_seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        final_ranking = lcr_ranking

        if lcr_ranking is not None and lcr_ranking[0] != oar_top1_id:
            graph_context = _build_graph_context(
                lcr_ranking, oar_top1_id, self.aligner.terms, self.aligner.graph
            )
            if graph_context:
                hgr_triggered = True
                try:
                    final_ranking, hgr_meta = self._call_stage(
                        phenotype=phenotype,
                        candidate_ids=lcr_ranking,
                        graph_context=graph_context,
                    )
                except Exception as err:
                    return {
                        "phenotype_key": k,
                        "phenotype_text": phenotype,
                        "total_mentions": item["total_mentions"],
                        "ok": False,
                        "error": f"HGR {type(err).__name__}: {err}",
                        "oar_top1_id": oar_top1_id,
                        "oar_top1_score": round(oar_top1_score, 6),
                        "oar_top1_surface": oar_top1_surface,
                        "candidate_ids": candidate_ids,
                        "lcr_ranking": lcr_ranking,
                    }

        if final_ranking is None:
            pred_id = "No Match"
            pred_name = "No Match"
            source = "ontology_aligner_full_no_match"
        else:
            pred_id = final_ranking[0]
            pred_name = self.aligner.terms[pred_id].name if pred_id in self.aligner.terms else ""
            source = "ontology_aligner_full"

        return {
            "phenotype_key": k,
            "phenotype_text": phenotype,
            "total_mentions": item["total_mentions"],
            "ok": True,
            "hpo_id": pred_id,
            "hpo_name": pred_name,
            "source": source,
            "oar_top1_id": oar_top1_id,
            "oar_top1_score": round(oar_top1_score, 6),
            "oar_top1_surface": oar_top1_surface,
            "candidate_ids": candidate_ids,
            "lcr_ranking": lcr_ranking,
            "final_ranking": final_ranking,
            "hgr_triggered": hgr_triggered,
            "lcr_attempts": lcr_meta["attempts"],
            "hgr_attempts": hgr_meta["attempts"],
            "prompt_tokens": lcr_meta["prompt_tokens"] + hgr_meta["prompt_tokens"],
            "completion_tokens": lcr_meta["completion_tokens"] + hgr_meta["completion_tokens"],
            "total_tokens": lcr_meta["total_tokens"] + hgr_meta["total_tokens"],
            "api_seconds": round(lcr_meta["api_seconds"] + hgr_meta["api_seconds"], 4),
        }


def select_stratified_smoke_keys(need_keys: list[str], n_total: int, seed: int = 42) -> list[str]:
    """Stratify pending HPO items across 4 OAR Top-1 cosine score buckets."""
    rng = random.Random(seed)
    need_set = set(need_keys)
    buckets: dict[str, list[str]] = {
        "<0.50": [],
        "[0.50,0.65)": [],
        "[0.65,0.80)": [],
        ">=0.80": [],
    }
    if OAR_TOP1_CSV.exists():
        df = pd.read_csv(OAR_TOP1_CSV)
        for _, r in df.iterrows():
            k = str(r["phenotype_key"]).strip().lower()
            if k not in need_set:
                continue
            sc = r["oar_score"]
            if pd.isna(sc):
                continue
            val = float(sc)
            if val < 0.50:
                buckets["<0.50"].append(k)
            elif val < 0.65:
                buckets["[0.50,0.65)"].append(k)
            elif val < 0.80:
                buckets["[0.65,0.80)"].append(k)
            else:
                buckets[">=0.80"].append(k)
        for b in buckets:
            buckets[b].sort()
        per_bucket = n_total // len(buckets)
        selected: list[str] = []
        for b, keys_list in buckets.items():
            take = min(per_bucket, len(keys_list))
            selected.extend(rng.sample(keys_list, take))
        if len(selected) < n_total:
            rem = sorted(need_set - set(selected))
            selected.extend(rng.sample(rem, min(n_total - len(selected), len(rem))))
        return selected
    return rng.sample(sorted(need_keys), min(n_total, len(need_keys)))


def oar_bucket_label(score: float) -> str:
    if score < 0.50:
        return "<0.50"
    if score < 0.65:
        return "[0.50,0.65)"
    if score < 0.80:
        return "[0.65,0.80)"
    return ">=0.80"


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("ok"):
                records[str(rec["phenotype_key"])] = rec
    return records


def print_run_summary(
    records: list[dict[str, Any]],
    total_pending: int,
    elapsed_seconds: float,
    failures: int,
) -> None:
    ok_recs = [r for r in records if r.get("ok")]
    n_ok = len(ok_recs)
    if n_ok == 0:
        print("No successful records to summarize.")
        return

    n_hgr = sum(1 for r in ok_recs if r.get("hgr_triggered"))
    n_nomatch = sum(1 for r in ok_recs if r.get("hpo_id") == "No Match")
    n_changed = sum(1 for r in ok_recs if r.get("hpo_id") != "No Match" and r.get("hpo_id") != r.get("oar_top1_id"))
    n_retries = sum(max(0, int(r.get("lcr_attempts", 1)) - 1) + max(0, int(r.get("hgr_attempts", 0)) - (1 if r.get("hgr_triggered") else 0)) for r in ok_recs)

    avg_prompt = float(np.mean([r["prompt_tokens"] for r in ok_recs]))
    avg_comp = float(np.mean([r["completion_tokens"] for r in ok_recs]))
    avg_tot = float(np.mean([r["total_tokens"] for r in ok_recs]))
    items_per_min = (n_ok / elapsed_seconds * 60.0) if elapsed_seconds > 0 else 0.0
    est_hours = (total_pending / items_per_min / 60.0) if items_per_min > 0 else float("nan")
    est_total_tokens_m = total_pending * avg_tot / 1e6

    print("\n" + "=" * 72)
    print(f"HPO Full OntologyAligner Summary (ok={n_ok}/{len(records)}, failures={failures})")
    print("=" * 72)
    print(f"Wall time            : {elapsed_seconds:.2f} s ({items_per_min:.2f} items/min)")
    print(f"API calls            : {n_ok + n_hgr} (LCR={n_ok}, HGR={n_hgr} [{100*n_hgr/n_ok:.1f}%]), extra_retries={n_retries}")
    print(f"Tokens / item (avg)  : prompt={avg_prompt:.1f}, completion={avg_comp:.1f}, total={avg_tot:.1f}")
    print(f"No Match rate        : {n_nomatch}/{n_ok} ({100*n_nomatch/n_ok:.1f}%)")
    print(f"Top-1 changed vs OAR : {n_changed}/{n_ok} ({100*n_changed/n_ok:.1f}%) [among matched]")
    print(f"Projected full ({total_pending:,} items): ~{est_hours:.2f} hours, ~{est_total_tokens_m:.2f}M total tokens")

    print("\nBreakdown by OAR Top-1 score bucket:")
    bucket_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ok_recs:
        bucket_rows[oar_bucket_label(float(r["oar_top1_score"]))].append(r)
    for b in ["<0.50", "[0.50,0.65)", "[0.65,0.80)", ">=0.80"]:
        lst = bucket_rows.get(b, [])
        if not lst:
            continue
        nm = sum(1 for r in lst if r["hpo_id"] == "No Match")
        ch = sum(1 for r in lst if r["hpo_id"] != "No Match" and r["hpo_id"] != r["oar_top1_id"])
        hg = sum(1 for r in lst if r.get("hgr_triggered"))
        print(
            f"  {b:12s} n={len(lst):3d} | NoMatch={nm:2d} ({100*nm/len(lst):5.1f}%) | "
            f"Changed={ch:2d} ({100*ch/len(lst):5.1f}%) | HGR={hg:2d} ({100*hg/len(lst):5.1f}%)"
        )

    print("\nSample mappings (first 10 stratified rows):")
    for r in ok_recs[:10]:
        print(
            f"  [{r['oar_top1_score']:.3f}] {r['phenotype_text']!r} -> "
            f"OA={r['hpo_id']} ({r['hpo_name']}) | OAR_Top1={r['oar_top1_id']} | HGR={r['hgr_triggered']}"
        )


def export_and_apply(
    mapping: dict[str, dict[str, Any]],
    all_keys: list[str],
    slugs: list[str],
) -> None:
    map_df = pd.DataFrame([mapping[k] for k in all_keys])
    json_path = RESULTS_DIR / "phenotype_full_oa_mapping.json"
    csv_path = RESULTS_DIR / "phenotype_full_oa_mapping.csv"
    xlsx_path = RESULTS_DIR / "phenotype_full_oa_mapping.xlsx"

    json_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    map_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    atomic_save_excel(map_df, xlsx_path)
    print(f"\nSaved HPO full OA mapping ({len(map_df):,} rows) to:\n  {xlsx_path}\n  {csv_path}\n  {json_path}")

    for slug in slugs:
        jsonl_path = RESULTS_DIR / f"{slug}_standardized.jsonl"
        updated_lines: list[str] = []
        id_strs_for_xlsx: list[str] = []
        n_no_match = 0
        with jsonl_path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                obj = json.loads(line)
                raw_p = obj.get("answer_phenotypes", [])
                new_pids = []
                for p in raw_p:
                    k = norm_key(p)
                    pid = mapping[k]["hpo_id"] if k in mapping else "No Match"
                    if pid == "No Match":
                        n_no_match += 1
                    new_pids.append(pid)
                obj["phenotype_ids"] = new_pids
                updated_lines.append(json.dumps(obj, ensure_ascii=False))
                id_strs_for_xlsx.append(json.dumps(new_pids, ensure_ascii=False))
        jsonl_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")

        x_path = RESULTS_DIR / f"{slug}_parsed_with_phenotype_ids.xlsx"
        if x_path.exists():
            xdf = pd.read_excel(x_path)
            assert len(xdf) == len(id_strs_for_xlsx), f"Row mismatch in {x_path}"
            xdf["phenotype_ids"] = id_strs_for_xlsx
            atomic_save_excel(xdf, x_path)
        print(f"  Updated {slug}: No Match mentions = {n_no_match:,}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full HPO OntologyAligner with No-Match abstention")
    parser.add_argument("--prepare-inputs-only", action="store_true", help="Generate clean input CSV/Excel files and exit")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV, help="Path to prepared phenotype_unique_all.csv")
    parser.add_argument("--smoke", type=int, default=None, help="Run stratified smoke test of N items without touching production outputs")
    parser.add_argument("--concurrency", type=int, default=10, help="Max concurrent LLM requests")
    parser.add_argument("--rpm", type=int, default=0, help="Client-side requests-per-minute limit (0 = unlimited)")
    parser.add_argument("--max-attempts", type=int, default=8, help="Max retry attempts per LLM call")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for smoke sampling")
    parser.add_argument("--no-resume", action="store_true", help="Ignore any existing checkpoint and overwrite it cleanly")
    parser.add_argument("--apply", action="store_true", help="Export full mapping & propagate to *_standardized.jsonl (ignored in --smoke mode)")
    return parser.parse_args(argv)


def prepare_input_tables(slugs: list[str]) -> pd.DataFrame:
    """Build and export full unique & pending phenotype input tables (no historical OA cache)."""
    _, key_variants = collect_all_model_phenotypes(slugs)
    all_keys = sorted(key_variants.keys())
    id_to_name, exact_name_map, exact_syn_map = load_hpo_exact_maps()

    rows: list[dict[str, Any]] = []
    for k in all_keys:
        canonical = key_variants[k].most_common(1)[0][0]
        mentions = int(sum(key_variants[k].values()))
        if k in exact_name_map:
            hid = exact_name_map[k]
            status = "hpo_exact_name"
            hname = id_to_name.get(hid, "")
        elif k in exact_syn_map:
            hid = exact_syn_map[k]
            status = "hpo_exact_synonym"
            hname = id_to_name.get(hid, "")
        else:
            hid = ""
            status = "pending_full_oa"
            hname = ""
        rows.append(
            {
                "phenotype_key": k,
                "phenotype_text": canonical,
                "total_mentions": mentions,
                "pre_match_status": status,
                "exact_hpo_id": hid,
                "exact_hpo_name": hname,
            }
        )

    df_all = pd.DataFrame(rows)
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_csv = INPUT_DIR / "phenotype_unique_all.csv"
    all_xlsx = INPUT_DIR / "phenotype_unique_all.xlsx"
    df_all.to_csv(all_csv, index=False, encoding="utf-8-sig")
    atomic_save_excel(df_all, all_xlsx)

    df_pending = (
        df_all[df_all["pre_match_status"] == "pending_full_oa"]
        .sort_values(by=["total_mentions", "phenotype_key"], ascending=[False, True])
        .reset_index(drop=True)
    )
    pend_csv = INPUT_DIR / "phenotype_pending_full_oa.csv"
    pend_xlsx = INPUT_DIR / "phenotype_pending_full_oa.xlsx"
    df_pending.to_csv(pend_csv, index=False, encoding="utf-8-sig")
    atomic_save_excel(df_pending, pend_xlsx)

    print(
        f"Prepared HPO input files in {INPUT_DIR}:\n"
        f"  phenotype_unique_all    : {len(df_all):,} rows ({all_csv.name}, {all_xlsx.name})\n"
        f"  phenotype_pending_full_oa: {len(df_pending):,} rows ({pend_csv.name}, {pend_xlsx.name})",
        flush=True,
    )
    return df_all


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ckpts = sorted(RESULTS_DIR.glob("*_checkpoint.jsonl"))
    slugs = [p.name.replace("_checkpoint.jsonl", "") for p in ckpts]
    if not slugs:
        raise FileNotFoundError(f"No *_checkpoint.jsonl found in {RESULTS_DIR}")

    print(f"Models detected: {slugs}", flush=True)
    input_path = Path(args.input)
    if args.prepare_inputs_only or not input_path.exists():
        df_all = prepare_input_tables(slugs)
        if args.prepare_inputs_only:
            counts = df_all["pre_match_status"].value_counts().to_dict()
            print(f"Pre-OntologyAligner breakdown: {counts}", flush=True)
            return
    else:
        df_all = pd.read_csv(input_path, dtype={"exact_hpo_id": str, "exact_hpo_name": str}).fillna("")
        print(f"Loaded HPO input table: {input_path} ({len(df_all):,} rows)", flush=True)

    mapping: dict[str, dict[str, Any]] = {}
    need_oa_keys: list[str] = []
    key_text_map: dict[str, str] = {}
    key_mentions_map: dict[str, int] = {}
    all_keys: list[str] = []

    c_exact_name = c_exact_syn = 0
    for _, row in df_all.iterrows():
        k = str(row["phenotype_key"]).strip().lower()
        canonical = str(row["phenotype_text"])
        mentions = int(row["total_mentions"])
        status = str(row["pre_match_status"])
        all_keys.append(k)
        key_text_map[k] = canonical
        key_mentions_map[k] = mentions

        if status == "hpo_exact_name":
            hid = str(row["exact_hpo_id"]).strip()
            hname = str(row["exact_hpo_name"]).strip()
            mapping[k] = {
                "phenotype_key": k,
                "phenotype_text": canonical,
                "hpo_id": hid,
                "hpo_name": hname,
                "source": "hpo_exact_name",
                "oar_score": 1.0,
                "matched_surface": hname,
                "total_mentions": mentions,
                "hgr_triggered": False,
            }
            c_exact_name += 1
        elif status == "hpo_exact_synonym":
            hid = str(row["exact_hpo_id"]).strip()
            hname = str(row["exact_hpo_name"]).strip()
            mapping[k] = {
                "phenotype_key": k,
                "phenotype_text": canonical,
                "hpo_id": hid,
                "hpo_name": hname,
                "source": "hpo_exact_synonym",
                "oar_score": 1.0,
                "matched_surface": canonical,
                "total_mentions": mentions,
                "hgr_triggered": False,
            }
            c_exact_syn += 1
        else:
            need_oa_keys.append(k)

    print(
        f"Pre-OntologyAligner resolution (no historical OA cache):\n"
        f"  hpo_exact_name            : {c_exact_name:,}\n"
        f"  hpo_exact_synonym         : {c_exact_syn:,}\n"
        f"  need Full OntologyAligner : {len(need_oa_keys):,}",
        flush=True,
    )

    if args.smoke is not None:
        target_keys = select_stratified_smoke_keys(need_oa_keys, args.smoke, seed=args.seed)
        ckpt_out = RESULTS_DIR / f"phenotype_full_oa_smoke{args.smoke}.jsonl"
    else:
        target_keys = need_oa_keys
        ckpt_out = RESULTS_DIR / "phenotype_full_oa_checkpoint.jsonl"

    if args.no_resume and ckpt_out.exists():
        ckpt_out.write_text("", encoding="utf-8")
        cached_oa = {}
    else:
        cached_oa = load_checkpoint(ckpt_out)

    pending_keys = [k for k in target_keys if k not in cached_oa]
    print(
        f"Target keys={len(target_keys):,} | Already checkpointed={len(target_keys) - len(pending_keys):,} | "
        f"Pending LLM calls={len(pending_keys):,}",
        flush=True,
    )

    t0 = time.perf_counter()
    failures = 0
    if pending_keys:
        base_settings = load_settings(CONFIG_FILE)
        settings = replace(
            base_settings,
            local_runtime=replace(base_settings.local_runtime, ontology_aligner_use_oar_top1=False),
        )
        aligner = OntologyAligner(settings)
        print(
            f"Initialized HPO OntologyAligner (device={aligner.projection.device}, "
            f"llm={settings.ontology_aligner_llm_api.model}, concurrency={args.concurrency}, rpm={args.rpm})",
            flush=True,
        )

        texts_to_embed = [key_text_map[k] for k in pending_keys]
        embeddings = aligner._embed_many(texts_to_embed)
        projected = aligner.projection.project(
            embeddings,
            batch_size=settings.local_runtime.oar_projection_batch_size,
        )
        retrieved = aligner._retrieve_many(projected)
        if aligner.embedding_cache is not None:
            aligner.embedding_cache.close()
            aligner.embedding_cache = None

        work_items = [
            {
                "phenotype_key": k,
                "phenotype_text": key_text_map[k],
                "total_mentions": key_mentions_map[k],
                "candidates": cands,
            }
            for k, cands in zip(pending_keys, retrieved)
        ]

        worker = FullPhenotypeOAWorker(aligner, rpm=args.rpm, max_attempts=args.max_attempts)
        write_lock = threading.Lock()
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)

        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {executor.submit(worker.process_item, it): it["phenotype_key"] for it in work_items}
            pbar = tqdm(total=len(work_items), desc="HPO Full OA")
            for fut in as_completed(futures):
                rec = fut.result()
                with write_lock:
                    with ckpt_out.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec.get("ok"):
                    cached_oa[rec["phenotype_key"]] = rec
                else:
                    failures += 1
                    tqdm.write(f"FAILED {rec['phenotype_key']}: {rec.get('error')}")
                pbar.update(1)
            pbar.close()

    elapsed = time.perf_counter() - t0
    ordered_records = [cached_oa[k] for k in target_keys if k in cached_oa]
    print_run_summary(ordered_records, len(need_oa_keys), elapsed, failures)

    if args.smoke is not None:
        smoke_rows = [
            {
                "phenotype_key": r["phenotype_key"],
                "phenotype_text": r["phenotype_text"],
                "total_mentions": r["total_mentions"],
                "oar_top1_score": r["oar_top1_score"],
                "oar_bucket": oar_bucket_label(float(r["oar_top1_score"])),
                "oar_top1_id": r["oar_top1_id"],
                "oa_hpo_id": r["hpo_id"],
                "oa_hpo_name": r["hpo_name"],
                "changed_vs_oar": r["hpo_id"] != r["oar_top1_id"],
                "hgr_triggered": r["hgr_triggered"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "api_seconds": r["api_seconds"],
                "candidates_json": json.dumps(r["candidate_ids"], ensure_ascii=False),
                "lcr_ranking_json": json.dumps(r["lcr_ranking"], ensure_ascii=False),
                "final_ranking_json": json.dumps(r["final_ranking"], ensure_ascii=False),
            }
            for r in ordered_records
        ]
        smoke_xlsx = RESULTS_DIR / f"phenotype_full_oa_smoke{args.smoke}.xlsx"
        atomic_save_excel(pd.DataFrame(smoke_rows), smoke_xlsx)
        print(f"\nSaved smoke results to:\n  {ckpt_out}\n  {smoke_xlsx}")
        return

    if failures > 0:
        raise RuntimeError(f"HPO Full OA finished with {failures} failures; rerun to resume before --apply.")

    if args.apply:
        for k in need_oa_keys:
            r = cached_oa[k]
            mapping[k] = {
                "phenotype_key": k,
                "phenotype_text": r["phenotype_text"],
                "hpo_id": r["hpo_id"],
                "hpo_name": r["hpo_name"],
                "source": r["source"],
                "oar_score": r["oar_top1_score"],
                "matched_surface": r["oar_top1_surface"],
                "total_mentions": r["total_mentions"],
                "hgr_triggered": r["hgr_triggered"],
            }
        export_and_apply(mapping, all_keys, slugs)


if __name__ == "__main__":
    main()
