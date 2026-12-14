"""Standardize all 4-model downstream rare-disease predictions to MONDO (2026-07-06)
using the full OntologyAligner pipeline (OAR Top-5 + LCR + selective HGR) with
explicit No-Match abstention.

Resolution hierarchy (no historical OA mapping cache; 100% resumable):
1. `exact_mondo_name`: case-insensitive match to MONDO_terms_260706.jsonl canonical `name`.
2. `exact_mondo_synonym`: case-insensitive match to `EXACT` synonym.
3. Full MONDO OntologyAligner (`OAR Top-5` -> `LCR` -> selective `HGR` via `gpt-6.1-sol`)
   with explicit `{"ranking": null}` abstention (`"No Match"`).

Usage:
  # Prepare clean input tables only
  python code/diagnosis/standardize_diagnosis_mondo_full_oa.py --prepare-inputs-only

  # Full run (default concurrency=10, rpm=0; add --apply to export mapping & update *_diagnosis_standardized.xlsx)
  python code/diagnosis/standardize_diagnosis_mondo_full_oa.py --apply
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import threading
import time
from typing import Any, Sequence

import chromadb
import numpy as np
import pandas as pd
import torch
from openai import OpenAI
from tqdm import tqdm

DIAGNOSIS_DIR = Path(__file__).resolve().parent
CODE_DIR = DIAGNOSIS_DIR.parent
RESULTS_ROOT = DIAGNOSIS_DIR / "Results"
MONDO_OA_ROOT = CODE_DIR / "MONDO_OntologyAligner"
TOOL_DIR = CODE_DIR / "HPO_standardlization_tools"
CONFIG_FILE = TOOL_DIR / "config.local.json"
EMBED_CACHE_PATH = MONDO_OA_ROOT / "cache" / "mondo_embeddings.sqlite3"
INPUT_DIR = RESULTS_ROOT / "full_oa_inputs"
DEFAULT_INPUT_CSV = INPUT_DIR / "disease_unique_all.csv"
OAR_TOP1_CSV = RESULTS_ROOT / "diagnosis_mondo_oar_top1_mapping.csv"

CANDIDATE_COUNT = 5
HGR_PROBE_TOP_K = 3
HGR_MAX_DISTANCE = 2
EMBED_BATCH_SIZE = 128
QUERY_BATCH_SIZE = 128

sys.path.insert(0, str(MONDO_OA_ROOT))
sys.path.insert(0, str(TOOL_DIR))
from external_ontology import config as oa_config  # noqa: E402
from external_ontology import oar as oa_oar  # noqa: E402
from external_ontology import resources as oa_resources  # noqa: E402
from hpo_tools.common import RequestRateLimiter, load_settings  # noqa: E402
from hpo_tools.retry import RetryableResponseError, run_with_retry  # noqa: E402

MONDO_LCR_SYSTEM_PROMPT = """\
You are an expert biomedical ontology curator performing disease concept normalization to Mondo Disease Ontology.

# Instructions
1. Rank every candidate Mondo Disease Ontology disease term from the best semantic match to the worst semantic match for the supplied raw mention.
2. Evaluate each candidate using its preferred name, synonyms, and definition. Select the most specific matching disease concept supported by the mention, and do not treat the input candidate order as evidence.
3. Treat equivalent clinical phrasing, minor wording variations, and redundant gene or etiology qualifiers (e.g., "(LTBP4-related)" or "GENE-associated") as valid matches when the core disease entity aligns with a candidate. Do not substitute a different numbered subtype (e.g., type 13 for type 12) when the matching subtype is present.
4. Return {"ranking": null} ONLY when the mention is clearly NOT a disease/disorder name (e.g., explanatory prose, a negated statement, or an isolated finding/gene) OR when all 5 candidates represent clearly different, unrelated diseases with no reasonable match. If a candidate reasonably matches the core disease concept (including a slightly broader disease family when exact subtype qualifiers differ), return the full ranking instead of null.

# Output format
1. Return exactly one JSON object: either {"ranking":["ID1","ID2","ID3","ID4","ID5"]} (containing every provided candidate ID exactly once) or {"ranking":null} only if no candidate is a reasonable match.
2. Return JSON only, without explanations, scores, comments, or Markdown.
"""

MONDO_LCR_USER_PROMPT = """\
The JSON below contains one raw disease mention and 5 candidate Mondo Disease Ontology terms.

Rank all 5 candidates from the best semantic match to the worst semantic match. Treat equivalent disease phrasings and gene/etiology qualifiers (such as "(GENE-related)") as matching the corresponding MONDO disease. Only return {"ranking": null} if the mention is not a valid disease or all 5 candidates are clearly unrelated diseases.

{input_payload}

Return only the required JSON object (either a complete ranking of all 5 candidate IDs or {"ranking": null}).
"""

MONDO_HGR_SYSTEM_PROMPT = """\
You are an expert biomedical ontology curator refining disease concept normalization to Mondo Disease Ontology with hierarchy evidence.

# Instructions
1. Use the supplied Mondo Disease Ontology graph context together with preferred names, synonyms, and definitions to refine the ordering of every candidate concept.
2. Do not treat the input candidate order as evidence. Treat equivalent clinical phrasing and redundant gene or etiology qualifiers (e.g., "(GENE-related)") as valid matches when the core disease entity aligns, while preserving exact numbered subtypes when present.
3. Return {"ranking": null} ONLY when the mention is clearly NOT a disease/disorder name OR when all 5 candidates represent clearly different, unrelated diseases with no reasonable match.

# Output format
1. Return exactly one JSON object: either {"ranking":["ID1","ID2","ID3","ID4","ID5"]} (containing every provided candidate ID exactly once) or {"ranking":null} only if no candidate is a reasonable match.
2. Return JSON only, without explanations, scores, comments, or Markdown.
"""

MONDO_HGR_USER_PROMPT = """\
The JSON below contains one raw disease mention, 5 candidate Mondo Disease Ontology terms, and Mondo Disease Ontology hierarchy context for several highly similar concepts.

Rank all 5 candidates from best to worst according to how well each concept represents the supplied disease mention. Treat equivalent phrasings and gene/etiology qualifiers as matching the core MONDO disease, and only return {"ranking": null} if the mention is not a valid disease or all 5 candidates are clearly unrelated diseases.

Pay particular attention to the Mondo Disease Ontology graph relationships and definitions provided for these concepts to distinguish closely related subtypes or parent-child terms.

{input_payload}

Return only the required JSON object (either a complete ranking of all 5 candidate IDs or {"ranking": null}).
"""


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


def atomic_save_excel(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.xlsx")
    df.to_excel(tmp, index=False)
    os.replace(tmp, path)


def clean_obo_synonym(raw: str) -> str:
    s = str(raw).strip()
    m = re.match(r'^"(.+?)"\s+(?:EXACT|RELATED|NARROW|BROAD)\b', s)
    if m:
        return normalize_text(m.group(1))
    return normalize_text(s)


def clean_obo_definition(raw: str) -> str:
    s = str(raw or "").strip()
    m = re.match(r'^"(.+?)"\s+\[.*\]$', s)
    if m:
        return normalize_text(m.group(1))
    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
        return normalize_text(s[1:-1])
    return normalize_text(s)


def load_mondo_catalog(terms_path: Path) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    id_to_name: dict[str, str] = {}
    exact_name: dict[str, str] = {}
    exact_syn: dict[str, str] = {}

    with terms_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            mid = str(obj["MONDO_id"]).strip()
            nm = normalize_text(obj.get("name", ""))
            if nm:
                id_to_name[mid] = nm
                exact_name.setdefault(nm.lower(), mid)
            for syn in obj.get("synonym", []) or []:
                if isinstance(syn, str):
                    m = re.match(r'^"(.+?)"\s+EXACT\b', syn)
                    if m:
                        s = normalize_text(m.group(1))
                        if s:
                            exact_syn.setdefault(s.lower(), mid)
    return id_to_name, exact_name, exact_syn


class LocalEmbeddingResolver:
    def __init__(self, emb_settings: Any, db_path: Path) -> None:
        self.api_key = emb_settings.api_key
        self.base_url = emb_settings.base_url or None
        self.model = str(emb_settings.model or oa_config.EMBEDDING_MODEL)
        if self.model != oa_config.EMBEDDING_MODEL:
            raise ValueError(f"Expected {oa_config.EMBEDDING_MODEL}, got {self.model}")
        self.max_concurrency = int(emb_settings.max_concurrency or 1)
        self.thread_local = threading.local()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            "cache_key TEXT PRIMARY KEY, vector BLOB NOT NULL, dimension INTEGER NOT NULL, model TEXT NOT NULL)"
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\0{text}".encode("utf-8")).hexdigest()

    def _client(self) -> OpenAI:
        if not hasattr(self.thread_local, "client"):
            kwargs: dict[str, Any] = {"api_key": self.api_key, "timeout": 90.0, "max_retries": 3}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self.thread_local.client = OpenAI(**kwargs)
        return self.thread_local.client

    def _fetch_batch(self, texts: Sequence[str]) -> np.ndarray:
        last_err: Exception | None = None
        for attempt in range(1, 7):
            try:
                resp = self._client().embeddings.create(model=self.model, input=list(texts))
                ordered = sorted(resp.data, key=lambda x: x.index)
                mat = np.asarray([x.embedding for x in ordered], dtype=np.float32)
                if mat.shape != (len(texts), oa_config.EMBEDDING_DIMENSION):
                    raise ValueError(f"Unexpected embedding shape {mat.shape}")
                return mat
            except Exception as exc:
                last_err = exc
                if attempt < 6:
                    time.sleep(min(2.0 * (1.8 ** (attempt - 1)), 30.0))
        raise RuntimeError(f"Embedding batch failed after 6 attempts: {last_err}")

    def resolve(self, texts: Sequence[str]) -> tuple[np.ndarray, dict[str, int]]:
        unique = list(dict.fromkeys(str(t) for t in texts))
        vectors: dict[str, np.ndarray] = {}
        missing: list[str] = []

        cur = self.conn.cursor()
        for t in unique:
            row = cur.execute(
                "SELECT vector, dimension FROM embeddings WHERE cache_key = ?", (self._key(t),)
            ).fetchone()
            if row is not None and int(row[1]) == oa_config.EMBEDDING_DIMENSION:
                vec = np.frombuffer(row[0], dtype=np.float32).copy()
                if vec.shape == (oa_config.EMBEDDING_DIMENSION,):
                    vectors[t] = vec
                    continue
            missing.append(t)

        stats = {"cache": len(vectors), "api": 0, "api_batches": 0}
        batches = [missing[i : i + EMBED_BATCH_SIZE] for i in range(0, len(missing), EMBED_BATCH_SIZE)]
        if batches:
            print(f"Fetching embeddings for {len(missing):,} missing texts ({len(batches)} batches)...", flush=True)
            with ThreadPoolExecutor(max_workers=self.max_concurrency) as ex:
                for batch, mat in zip(batches, ex.map(self._fetch_batch, batches)):
                    rows_to_insert = []
                    for text, vec in zip(batch, mat):
                        vectors[text] = vec
                        rows_to_insert.append(
                            (self._key(text), vec.tobytes(), oa_config.EMBEDDING_DIMENSION, self.model)
                        )
                    self.conn.executemany(
                        "INSERT OR REPLACE INTO embeddings(cache_key, vector, dimension, model) VALUES (?, ?, ?, ?)",
                        rows_to_insert,
                    )
                    self.conn.commit()
                    stats["api"] += len(batch)
                    stats["api_batches"] += 1

        matrix = np.vstack([vectors[str(t)] for t in texts]).astype(np.float32)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        return matrix, stats


def consolidate_candidates(
    documents: Sequence[str],
    metadatas: Sequence[dict[str, Any] | None],
    distances: Sequence[float],
    terms: dict[str, oa_resources.OntologyTerm],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for doc, meta, dist in zip(documents, metadatas, distances):
        meta = meta or {}
        mid = str(meta.get("ontology_id") or "")
        if not mid or mid in seen or mid not in terms or terms[mid].obsolete:
            continue
        seen.add(mid)
        candidates.append(
            {
                "id": mid,
                "score": round(1.0 - float(dist), 6),
                "matched_surface": str(doc),
            }
        )
        if len(candidates) == CANDIDATE_COUNT:
            break
    return candidates


def retrieve_top5_mondo(
    projected: np.ndarray,
    collection: chromadb.Collection,
    terms: dict[str, oa_resources.OntologyTerm],
) -> list[list[dict[str, Any]]]:
    output: list[list[dict[str, Any]]] = []
    requested = CANDIDATE_COUNT * 4  # 20
    total_count = collection.count()
    for start in tqdm(range(0, len(projected), QUERY_BATCH_SIZE), desc="MONDO OAR Top-5 Chroma"):
        batch = projected[start : start + QUERY_BATCH_SIZE]
        res = collection.query(
            query_embeddings=batch.tolist(),
            n_results=requested,
            include=["documents", "metadatas", "distances"],
        )
        for offset, (docs, metas, dists) in enumerate(zip(res["documents"], res["metadatas"], res["distances"])):
            cands = consolidate_candidates(docs, metas, dists, terms)
            expanded = min(total_count, requested * 2)
            while len(cands) < CANDIDATE_COUNT and expanded > requested:
                retry = collection.query(
                    query_embeddings=[projected[start + offset].tolist()],
                    n_results=expanded,
                    include=["documents", "metadatas", "distances"],
                )
                cands = consolidate_candidates(
                    retry["documents"][0], retry["metadatas"][0], retry["distances"][0], terms
                )
                if expanded >= total_count:
                    break
                expanded = min(total_count, expanded * 2)
            if len(cands) != CANDIDATE_COUNT:
                raise RuntimeError(f"Retrieved only {len(cands)} unique MONDO concepts")
            output.append(cands)
    return output


def _find_path(child: str, ancestor: str, terms: dict[str, oa_resources.OntologyTerm]) -> list[str]:
    queue = deque([(child, [child])])
    visited = {child}
    while queue:
        node, path = queue.popleft()
        if len(path) - 1 >= HGR_MAX_DISTANCE:
            continue
        term = terms.get(node)
        parents = sorted(term.parents) if term else []
        for parent in parents:
            next_path = [*path, parent]
            if parent == ancestor:
                return next_path
            if parent not in visited:
                visited.add(parent)
                queue.append((parent, next_path))
    return []


def _concept_dict(ontology_id: str, terms: dict[str, oa_resources.OntologyTerm]) -> dict[str, str]:
    term = terms.get(ontology_id)
    defn = clean_obo_definition(term.definition) if term and term.definition else ""
    return {
        "id": ontology_id,
        "preferred_name": term.name if term else ontology_id,
        "definition": defn or "No definition provided in this ontology release.",
    }


def build_mondo_graph_context(
    ranking: Sequence[str],
    oar_top1: str,
    terms: dict[str, oa_resources.OntologyTerm],
) -> list[dict[str, Any]]:
    if not ranking or ranking[0] == oar_top1:
        return []
    probe_ids = list(dict.fromkeys([*ranking[:HGR_PROBE_TOP_K], oar_top1]))
    contexts: list[dict[str, Any]] = []
    for left, right in combinations(probe_ids, 2):
        if oar_top1 not in {left, right}:
            continue
        path = _find_path(left, right, terms) or _find_path(right, left, terms)
        if path:
            contexts.append(
                {
                    "relationship": "ancestor_descendant",
                    "related_concepts": [_concept_dict(path[0], terms), _concept_dict(path[-1], terms)],
                    "is_a_path": [_concept_dict(value, terms) for value in path],
                }
            )
            continue
        left_parents = set(terms[left].parents) if left in terms else set()
        right_parents = set(terms[right].parents) if right in terms else set()
        shared = sorted(left_parents & right_parents)
        if shared:
            contexts.append(
                {
                    "relationship": "shared_parent",
                    "related_concepts": [_concept_dict(left, terms), _concept_dict(right, terms)],
                    "shared_parents": [_concept_dict(value, terms) for value in shared],
                }
            )
    return contexts


def candidate_payloads(candidate_ids: Sequence[str], terms: dict[str, oa_resources.OntologyTerm]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for mid in candidate_ids:
        term = terms[mid]
        cleaned_syns: list[str] = []
        seen_s: set[str] = set()
        for raw_syn in term.synonyms:
            cs = clean_obo_synonym(raw_syn)
            if cs and cs.lower() not in seen_s and cs.lower() != term.name.lower():
                seen_s.add(cs.lower())
                cleaned_syns.append(cs)
            if len(cleaned_syns) >= 20:
                break
        defn = clean_obo_definition(term.definition)[:2000]
        payloads.append(
            {
                "id": mid,
                "preferred_name": term.name,
                "synonyms": cleaned_syns,
                "definition": defn,
            }
        )
    return payloads


def parse_ranking_or_nomatch(content: str, allowed_ids: Sequence[str]) -> list[str] | None:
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


class FullMondoOAWorker:
    def __init__(
        self,
        llm_settings: Any,
        terms: dict[str, oa_resources.OntologyTerm],
        rpm: int,
        max_attempts: int = 8,
    ) -> None:
        self.llm_settings = llm_settings
        self.terms = terms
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
        mention: str,
        candidate_ids: Sequence[str],
        graph_context: list[dict[str, Any]] | None,
    ) -> tuple[list[str] | None, dict[str, Any]]:
        input_payload: dict[str, Any] = {
            "original_text": mention,
            "candidates": candidate_payloads(candidate_ids, self.terms),
        }
        if graph_context is None:
            system_prompt = MONDO_LCR_SYSTEM_PROMPT
            user_template = MONDO_LCR_USER_PROMPT
            stage = "LCR"
        else:
            input_payload["ontology_graph_context"] = graph_context
            system_prompt = MONDO_HGR_SYSTEM_PROMPT
            user_template = MONDO_HGR_USER_PROMPT
            stage = "HGR"

        user_prompt = user_template.replace(
            "{input_payload}",
            json.dumps(input_payload, ensure_ascii=False, indent=2),
        )
        attempts_box = {"attempts": 0}

        def request() -> tuple[list[str] | None, dict[str, Any]]:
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
            context=f"MONDO-FullOA {stage} | {mention}",
            max_attempts=self.max_attempts,
        )

    def process_item(self, item: dict[str, Any]) -> dict[str, Any]:
        low = item["diagnosis_key"]
        rep = item["raw_diagnosis"]
        candidates = item["candidates"]
        candidate_ids = [str(c["id"]) for c in candidates]
        oar_top1_id = candidate_ids[0]
        oar_top1_score = float(candidates[0]["score"])
        oar_top1_surface = str(candidates[0].get("matched_surface", ""))

        try:
            lcr_ranking, lcr_meta = self._call_stage(
                mention=rep,
                candidate_ids=candidate_ids,
                graph_context=None,
            )
        except Exception as err:
            return {
                "diagnosis_key": low,
                "raw_diagnosis": rep,
                "mention_count": item["mention_count"],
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
            graph_context = build_mondo_graph_context(lcr_ranking, oar_top1_id, self.terms)
            if graph_context:
                hgr_triggered = True
                try:
                    final_ranking, hgr_meta = self._call_stage(
                        mention=rep,
                        candidate_ids=lcr_ranking,
                        graph_context=graph_context,
                    )
                except Exception as err:
                    return {
                        "diagnosis_key": low,
                        "raw_diagnosis": rep,
                        "mention_count": item["mention_count"],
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
            source = "mondo_ontology_aligner_full_no_match"
        else:
            pred_id = final_ranking[0]
            pred_name = self.terms[pred_id].name if pred_id in self.terms else ""
            source = "mondo_ontology_aligner_full"

        return {
            "diagnosis_key": low,
            "raw_diagnosis": rep,
            "mention_count": item["mention_count"],
            "ok": True,
            "MONDO_id": pred_id,
            "MONDO_name": pred_name,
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


def mondo_bucket_label(score: float) -> str:
    if score < 0.65:
        return "<0.65"
    if score < 0.75:
        return "[0.65,0.75)"
    if score < 0.85:
        return "[0.75,0.85)"
    return ">=0.85"


def select_stratified_smoke_keys(need_lowers: list[str], n_total: int, seed: int = 42) -> list[str]:
    """Stratify across 4 OAR score buckets, explicitly including <0.50 tail inside <0.65."""
    rng = random.Random(seed)
    need_set = set(need_lowers)
    if OAR_TOP1_CSV.exists():
        df = pd.read_csv(OAR_TOP1_CSV)
        very_low: list[str] = []
        buckets: dict[str, list[str]] = {
            "<0.65": [],
            "[0.65,0.75)": [],
            "[0.75,0.85)": [],
            ">=0.85": [],
        }
        for _, r in df.iterrows():
            low = normalize_text(r["raw_diagnosis"]).lower()
            if low not in need_set:
                continue
            sc = r["score"]
            if pd.isna(sc):
                continue
            val = float(sc)
            if val < 0.50:
                very_low.append(low)
            elif val < 0.65:
                buckets["<0.65"].append(low)
            elif val < 0.75:
                buckets["[0.65,0.75)"].append(low)
            elif val < 0.85:
                buckets["[0.75,0.85)"].append(low)
            else:
                buckets[">=0.85"].append(low)

        very_low.sort()
        for b in buckets:
            buckets[b].sort()

        per_bucket = n_total // 4
        selected: list[str] = []
        # Include up to 10 <0.50 items inside the <0.65 quota to verify abstention behavior
        n_very_low = min(10, len(very_low), per_bucket)
        selected.extend(rng.sample(very_low, n_very_low))
        rem_low = per_bucket - n_very_low
        selected.extend(rng.sample(buckets["<0.65"], min(rem_low, len(buckets["<0.65"]))))

        for b in ["[0.65,0.75)", "[0.75,0.85)", ">=0.85"]:
            selected.extend(rng.sample(buckets[b], min(per_bucket, len(buckets[b]))))

        if len(selected) < n_total:
            rem = sorted(need_set - set(selected))
            selected.extend(rng.sample(rem, min(n_total - len(selected), len(rem))))
        return selected
    return rng.sample(sorted(need_lowers), min(n_total, len(need_lowers)))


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
                records[str(rec["diagnosis_key"])] = rec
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
    n_nomatch = sum(1 for r in ok_recs if r.get("MONDO_id") == "No Match")
    n_changed = sum(1 for r in ok_recs if r.get("MONDO_id") != "No Match" and r.get("MONDO_id") != r.get("oar_top1_id"))
    n_retries = sum(max(0, int(r.get("lcr_attempts", 1)) - 1) + max(0, int(r.get("hgr_attempts", 0)) - (1 if r.get("hgr_triggered") else 0)) for r in ok_recs)

    avg_prompt = float(np.mean([r["prompt_tokens"] for r in ok_recs]))
    avg_comp = float(np.mean([r["completion_tokens"] for r in ok_recs]))
    avg_tot = float(np.mean([r["total_tokens"] for r in ok_recs]))
    items_per_min = (n_ok / elapsed_seconds * 60.0) if elapsed_seconds > 0 else 0.0
    est_hours = (total_pending / items_per_min / 60.0) if items_per_min > 0 else float("nan")
    est_total_tokens_m = total_pending * avg_tot / 1e6

    print("\n" + "=" * 72)
    print(f"MONDO Full OntologyAligner Summary (ok={n_ok}/{len(records)}, failures={failures})")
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
        bucket_rows[mondo_bucket_label(float(r["oar_top1_score"]))].append(r)
    for b in ["<0.65", "[0.65,0.75)", "[0.75,0.85)", ">=0.85"]:
        lst = bucket_rows.get(b, [])
        if not lst:
            continue
        nm = sum(1 for r in lst if r["MONDO_id"] == "No Match")
        ch = sum(1 for r in lst if r["MONDO_id"] != "No Match" and r["MONDO_id"] != r["oar_top1_id"])
        hg = sum(1 for r in lst if r.get("hgr_triggered"))
        print(
            f"  {b:12s} n={len(lst):3d} | NoMatch={nm:2d} ({100*nm/len(lst):5.1f}%) | "
            f"Changed={ch:2d} ({100*ch/len(lst):5.1f}%) | HGR={hg:2d} ({100*hg/len(lst):5.1f}%)"
        )

    print("\nSample mappings (first 10 stratified rows):")
    for r in ok_recs[:10]:
        print(
            f"  [{r['oar_top1_score']:.3f}] {r['raw_diagnosis']!r} -> "
            f"OA={r['MONDO_id']} ({r['MONDO_name']}) | OAR_Top1={r['oar_top1_id']} | HGR={r['hgr_triggered']}"
        )


def export_and_apply(
    mapping: dict[str, dict[str, Any]],
    result_files: list[Path],
) -> None:
    map_rows = sorted(mapping.values(), key=lambda x: (-x["mention_count"], x["raw_diagnosis"].lower()))
    map_df = pd.DataFrame(map_rows)
    map_json_path = RESULTS_ROOT / "diagnosis_mondo_full_oa_mapping.json"
    map_csv_path = RESULTS_ROOT / "diagnosis_mondo_full_oa_mapping.csv"
    map_xlsx_path = RESULTS_ROOT / "diagnosis_mondo_full_oa_mapping.xlsx"

    map_json_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    map_df.to_csv(map_csv_path, index=False, encoding="utf-8-sig")
    atomic_save_excel(map_df, map_xlsx_path)
    print(f"\nSaved MONDO full OA mapping ({len(map_df):,} rows) to:\n  {map_xlsx_path}")

    for fpath in result_files:
        df = pd.read_excel(fpath)
        pred_ids_col, pred_names_col, pred_scores_col = [], [], []
        hit_ranks, top1_hits, top3_hits, top5_hits, top10_hits, rrs = [], [], [], [], [], []
        for _, row in df.iterrows():
            gold_set = {m.strip() for m in re.split(r"[;,]\s*", str(row["MONDO_id"]).strip()) if m.strip()}
            ranked_raw = json.loads(str(row["Diagnosis_Response"]))["ranked_diagnoses"]
            p_ids, p_names, p_scores = [], [], []
            for item in ranked_raw:
                rec = mapping[normalize_text(item).lower()]
                p_ids.append(rec["MONDO_id"])
                p_names.append(rec["MONDO_name"])
                p_scores.append(rec["score"])
            hit_rank = next((idx for idx, pid in enumerate(p_ids, 1) if pid in gold_set), None)
            pred_ids_col.append(json.dumps(p_ids, ensure_ascii=False))
            pred_names_col.append(json.dumps(p_names, ensure_ascii=False))
            pred_scores_col.append(json.dumps(p_scores, ensure_ascii=False))
            hit_ranks.append(hit_rank)
            top1_hits.append(1 if hit_rank == 1 else 0)
            top3_hits.append(1 if (hit_rank is not None and hit_rank <= 3) else 0)
            top5_hits.append(1 if (hit_rank is not None and hit_rank <= 5) else 0)
            top10_hits.append(1 if (hit_rank is not None and hit_rank <= 10) else 0)
            rrs.append(1.0 / hit_rank if hit_rank is not None else 0.0)

        df["Predicted_MONDO_IDs"] = pred_ids_col
        df["Predicted_MONDO_Names"] = pred_names_col
        df["Predicted_MONDO_Scores"] = pred_scores_col
        df["Exact_Hit_Rank"] = hit_ranks
        df["Top1_Hit"] = top1_hits
        df["Top3_Hit"] = top3_hits
        df["Top5_Hit"] = top5_hits
        df["Top10_Hit"] = top10_hits
        df["MRR"] = rrs

        out_path = fpath.with_name(fpath.name.replace("_diagnosis_results.xlsx", "_diagnosis_standardized.xlsx"))
        atomic_save_excel(df, out_path)
        print(
            f"  {fpath.parent.name:18s} | {out_path.name:46s} | "
            f"Top1={100*np.mean(top1_hits):5.1f}% Top10={100*np.mean(top10_hits):5.1f}% MRR={np.mean(rrs):.3f}",
            flush=True,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full MONDO OntologyAligner with No-Match abstention")
    parser.add_argument("--prepare-inputs-only", action="store_true", help="Generate clean input CSV/Excel files and exit")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV, help="Path to prepared disease_unique_all.csv")
    parser.add_argument("--smoke", type=int, default=None, help="Run stratified smoke test of N items without touching production outputs")
    parser.add_argument("--smoke-tag", type=str, default="", help="Optional suffix tag for smoke output files (e.g. v2)")
    parser.add_argument("--concurrency", type=int, default=10, help="Max concurrent LLM requests")
    parser.add_argument("--rpm", type=int, default=0, help="Client-side requests-per-minute limit (0 = unlimited)")
    parser.add_argument("--max-attempts", type=int, default=8, help="Max retry attempts per LLM call")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for smoke sampling")
    parser.add_argument("--no-resume", action="store_true", help="Ignore any existing checkpoint and overwrite it cleanly")
    parser.add_argument("--apply", action="store_true", help="Export full mapping & propagate to *_diagnosis_standardized.xlsx (ignored in --smoke mode)")
    return parser.parse_args(argv)


def prepare_input_tables(
    result_files: list[Path],
    id_to_name: dict[str, str],
    exact_name: dict[str, str],
    exact_syn: dict[str, str],
) -> pd.DataFrame:
    unique_lower_to_rep: dict[str, str] = {}
    mention_counts: dict[str, int] = {}
    for fpath in result_files:
        df = pd.read_excel(fpath)
        for s in df["Diagnosis_Response"].dropna():
            lst = json.loads(str(s))["ranked_diagnoses"]
            for item in lst:
                rep = normalize_text(item)
                if not rep:
                    continue
                low = rep.lower()
                unique_lower_to_rep.setdefault(low, rep)
                mention_counts[low] = mention_counts.get(low, 0) + 1

    print(
        f"Collected {sum(mention_counts.values()):,} total mentions across {len(unique_lower_to_rep):,} unique diagnosis strings.",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    for low in sorted(unique_lower_to_rep.keys()):
        rep = unique_lower_to_rep[low]
        cnt = int(mention_counts[low])
        if low in exact_name:
            mid = exact_name[low]
            status = "exact_mondo_name"
            mname = id_to_name.get(mid, "")
        elif low in exact_syn:
            mid = exact_syn[low]
            status = "exact_mondo_synonym"
            mname = id_to_name.get(mid, "")
        else:
            mid = ""
            status = "pending_full_oa"
            mname = ""
        rows.append(
            {
                "diagnosis_key": low,
                "raw_diagnosis": rep,
                "mention_count": cnt,
                "pre_match_status": status,
                "exact_mondo_id": mid,
                "exact_mondo_name": mname,
            }
        )

    df_all = pd.DataFrame(rows)
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_csv = INPUT_DIR / "disease_unique_all.csv"
    all_xlsx = INPUT_DIR / "disease_unique_all.xlsx"
    df_all.to_csv(all_csv, index=False, encoding="utf-8-sig")
    atomic_save_excel(df_all, all_xlsx)

    df_pending = (
        df_all[df_all["pre_match_status"] == "pending_full_oa"]
        .sort_values(by=["mention_count", "diagnosis_key"], ascending=[False, True])
        .reset_index(drop=True)
    )
    pend_csv = INPUT_DIR / "disease_pending_full_oa.csv"
    pend_xlsx = INPUT_DIR / "disease_pending_full_oa.xlsx"
    df_pending.to_csv(pend_csv, index=False, encoding="utf-8-sig")
    atomic_save_excel(df_pending, pend_xlsx)

    print(
        f"Prepared MONDO input files in {INPUT_DIR}:\n"
        f"  disease_unique_all     : {len(df_all):,} rows ({all_csv.name}, {all_xlsx.name})\n"
        f"  disease_pending_full_oa: {len(df_pending):,} rows ({pend_csv.name}, {pend_xlsx.name})",
        flush=True,
    )
    return df_all


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    spec = oa_config.ONTOLOGIES["mondo"]
    print(f"Loading MONDO catalog: {spec.terms_path}", flush=True)
    id_to_name, exact_name, exact_syn = load_mondo_catalog(spec.terms_path)
    terms = oa_resources.load_terms("mondo")
    print(f"  Catalog terms={len(terms):,}, exact_names={len(exact_name):,}, exact_syns={len(exact_syn):,}", flush=True)

    result_files = sorted(RESULTS_ROOT.glob("*/*_diagnosis_results.xlsx"))
    assert len(result_files) == 16, f"Expected 16 result files, got {len(result_files)}"

    input_path = Path(args.input)
    if args.prepare_inputs_only or not input_path.exists():
        df_all = prepare_input_tables(result_files, id_to_name, exact_name, exact_syn)
        if args.prepare_inputs_only:
            counts = df_all["pre_match_status"].value_counts().to_dict()
            print(f"Pre-OntologyAligner breakdown: {counts}", flush=True)
            return
    else:
        df_all = pd.read_csv(input_path, dtype={"exact_mondo_id": str, "exact_mondo_name": str}).fillna("")
        print(f"Loaded MONDO input table: {input_path} ({len(df_all):,} rows)", flush=True)

    mapping: dict[str, dict[str, Any]] = {}
    need_oa_lowers: list[str] = []
    unique_lower_to_rep: dict[str, str] = {}
    mention_counts: dict[str, int] = {}

    c_exact_name = c_exact_syn = 0
    for _, row in df_all.iterrows():
        low = str(row["diagnosis_key"]).strip().lower()
        rep = str(row["raw_diagnosis"])
        cnt = int(row["mention_count"])
        status = str(row["pre_match_status"])
        unique_lower_to_rep[low] = rep
        mention_counts[low] = cnt

        if status == "exact_mondo_name":
            mid = str(row["exact_mondo_id"]).strip()
            mname = str(row["exact_mondo_name"]).strip()
            mapping[low] = {
                "raw_diagnosis": rep,
                "MONDO_id": mid,
                "MONDO_name": mname,
                "source": "exact_mondo_name",
                "score": 1.0,
                "matched_surface": mname,
                "mention_count": cnt,
                "hgr_triggered": False,
            }
            c_exact_name += 1
        elif status == "exact_mondo_synonym":
            mid = str(row["exact_mondo_id"]).strip()
            mname = str(row["exact_mondo_name"]).strip()
            mapping[low] = {
                "raw_diagnosis": rep,
                "MONDO_id": mid,
                "MONDO_name": mname,
                "source": "exact_mondo_synonym",
                "score": 1.0,
                "matched_surface": rep,
                "mention_count": cnt,
                "hgr_triggered": False,
            }
            c_exact_syn += 1
        else:
            need_oa_lowers.append(low)

    print(
        f"Pre-OntologyAligner resolution (no historical OA cache):\n"
        f"  exact_mondo_name          : {c_exact_name:,}\n"
        f"  exact_mondo_synonym       : {c_exact_syn:,}\n"
        f"  need Full OntologyAligner : {len(need_oa_lowers):,}",
        flush=True,
    )

    if args.smoke is not None:
        target_lowers = select_stratified_smoke_keys(need_oa_lowers, args.smoke, seed=args.seed)
        tag = f"_{args.smoke_tag}" if args.smoke_tag else ""
        ckpt_out = RESULTS_ROOT / f"diagnosis_mondo_full_oa_smoke{args.smoke}{tag}.jsonl"
    else:
        target_lowers = need_oa_lowers
        ckpt_out = RESULTS_ROOT / "diagnosis_mondo_full_oa_checkpoint.jsonl"

    if args.no_resume and ckpt_out.exists():
        ckpt_out.write_text("", encoding="utf-8")
        cached_oa = {}
    else:
        cached_oa = load_checkpoint(ckpt_out)
    pending_lowers = [low for low in target_lowers if low not in cached_oa]
    print(
        f"Target keys={len(target_lowers):,} | Already checkpointed={len(target_lowers) - len(pending_lowers):,} | "
        f"Pending LLM calls={len(pending_lowers):,}",
        flush=True,
    )

    settings = load_settings(CONFIG_FILE)
    t0 = time.perf_counter()
    failures = 0

    if pending_lowers:
        query_texts = [unique_lower_to_rep[low] for low in pending_lowers]
        resolver = LocalEmbeddingResolver(settings.embedding_api, EMBED_CACHE_PATH)
        try:
            raw_matrix, emb_stats = resolver.resolve(query_texts)
        finally:
            resolver.close()
        print(f"MONDO embedding stats: {emb_stats}", flush=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = oa_oar.load_projection("mondo", device=device)
        projected = oa_oar.project_matrix(model, raw_matrix, batch_size=1024)
        del raw_matrix
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        client = chromadb.PersistentClient(path=str(spec.index_path))
        col = client.get_collection(spec.collection_name)
        retrieved = retrieve_top5_mondo(projected, col, terms)

        work_items = [
            {
                "diagnosis_key": low,
                "raw_diagnosis": rep,
                "mention_count": mention_counts[low],
                "candidates": cands,
            }
            for low, rep, cands in zip(pending_lowers, query_texts, retrieved)
        ]

        print(
            f"Running MONDO Full OA (llm={settings.ontology_aligner_llm_api.model}, "
            f"concurrency={args.concurrency}, rpm={args.rpm})...",
            flush=True,
        )
        worker = FullMondoOAWorker(
            settings.ontology_aligner_llm_api,
            terms=terms,
            rpm=args.rpm,
            max_attempts=args.max_attempts,
        )
        write_lock = threading.Lock()
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)

        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {executor.submit(worker.process_item, it): it["diagnosis_key"] for it in work_items}
            pbar = tqdm(total=len(work_items), desc="MONDO Full OA")
            for fut in as_completed(futures):
                rec = fut.result()
                with write_lock:
                    with ckpt_out.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec.get("ok"):
                    cached_oa[rec["diagnosis_key"]] = rec
                else:
                    failures += 1
                    tqdm.write(f"FAILED {rec['diagnosis_key']}: {rec.get('error')}")
                pbar.update(1)
            pbar.close()

    elapsed = time.perf_counter() - t0
    ordered_records = [cached_oa[low] for low in target_lowers if low in cached_oa]
    print_run_summary(ordered_records, len(need_oa_lowers), elapsed, failures)

    if args.smoke is not None:
        smoke_rows = [
            {
                "diagnosis_key": r["diagnosis_key"],
                "raw_diagnosis": r["raw_diagnosis"],
                "mention_count": r["mention_count"],
                "oar_top1_score": r["oar_top1_score"],
                "oar_bucket": mondo_bucket_label(float(r["oar_top1_score"])),
                "oar_top1_id": r["oar_top1_id"],
                "oa_mondo_id": r["MONDO_id"],
                "oa_mondo_name": r["MONDO_name"],
                "changed_vs_oar": r["MONDO_id"] != r["oar_top1_id"],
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
        tag = f"_{args.smoke_tag}" if args.smoke_tag else ""
        smoke_xlsx = RESULTS_ROOT / f"diagnosis_mondo_full_oa_smoke{args.smoke}{tag}.xlsx"
        atomic_save_excel(pd.DataFrame(smoke_rows), smoke_xlsx)
        print(f"\nSaved smoke results to:\n  {ckpt_out}\n  {smoke_xlsx}")
        return

    if failures > 0:
        raise RuntimeError(f"MONDO Full OA finished with {failures} failures; rerun to resume before --apply.")

    if args.apply:
        for low in need_oa_lowers:
            r = cached_oa[low]
            mapping[low] = {
                "raw_diagnosis": r["raw_diagnosis"],
                "MONDO_id": r["MONDO_id"],
                "MONDO_name": r["MONDO_name"],
                "source": r["source"],
                "score": r["oar_top1_score"],
                "matched_surface": r["oar_top1_surface"],
                "mention_count": r["mention_count"],
                "hgr_triggered": r["hgr_triggered"],
            }
        export_and_apply(mapping, result_files)


if __name__ == "__main__":
    main()
