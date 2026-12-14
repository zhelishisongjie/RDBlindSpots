"""Build reproducible 1,000-case real multi-gene diagnosis benchmark from PhenopacketStore.

Design (Option C, 4,000 prompts per model x 4 models = 16,000 real LLM calls):
- Case sampling (seed=42):
  - All 771 unique MONDO_ids in PhenopacketStore (1 case per unique MONDO_id)
  - Plus 229 additional cases randomly sampled without replacement from remaining 2,211 cases
  - Total: 1,000 unique clinical cases covering 100% of PhenopacketStore's 771 rare diseases.
- 4 arms per case (paired nested distractors, 1-gene baseline reused from full PhenopacketStore run):
  1. random_k5  : 1 true gene + 5 random rare-disease genes (6 total)
  2. random_k10 : 1 true gene + 10 random rare-disease genes (11 total; first 5 identical to random_k5)
  3. tier1_k5   : 1 true gene + 5 consensus 4/4 Tier-1 familiar bystander genes (6 total)
  4. tier1_k10  : 1 true gene + 10 consensus 4/4 Tier-1 familiar bystander genes (11 total; first 5 identical to tier1_k5)
- Strict exclusion: for each case, distractors exclude the patient's true variant gene AND every causal gene
  annotated to the case's true MONDO_id(s) in the 7,559-disease benchmark.
- Candidate gene order is randomly shuffled per prompt (position recorded) to prevent ordering bias.

Outputs:
- code/diagnosis/Questions/PhenopacketStore_multigene_1000_questions.jsonl
- code/diagnosis/Questions/PhenopacketStore_multigene_1000_cases.csv
- code/diagnosis/Questions/PhenopacketStore_multigene_1000_metadata.json
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

DIAGNOSIS_DIR = Path(__file__).resolve().parent
CODE_DIR = DIAGNOSIS_DIR.parent
REPO_ROOT = CODE_DIR.parent
KP_RES = CODE_DIR / "knowledge_probing" / "results"
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
BENCHMARKS_DIR = REPO_ROOT / "data" / "benchmarks"
QUESTIONS_DIR = DIAGNOSIS_DIR / "Questions"

PS_PATH = BENCHMARKS_DIR / "PhenopacketStore_questions.xlsx"
DKS_PATH = SUMMARY_DIR / "all_models_dks_and_states.xlsx"
CONSENSUS_PATH = SUMMARY_DIR / "cross_model_comparison.xlsx"
OBO_PATH = DIAGNOSIS_DIR / "mondo-260706.obo"

OUT_JSONL = QUESTIONS_DIR / "PhenopacketStore_multigene_1000_questions.jsonl"
OUT_CASES_CSV = QUESTIONS_DIR / "PhenopacketStore_multigene_1000_cases.csv"
OUT_META_JSON = QUESTIONS_DIR / "PhenopacketStore_multigene_1000_metadata.json"

MODELS = ["qwen4-max", "kimi-k3.1-pro", "deepseek-v4-flash", "llama-4-maverick"]
SEED = 42
TARGET_N_CASES = 1000


def parse_id_set(val: Any) -> list[str]:
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    out = []
    for part in re.split(r"[;,|\s]+", s):
        part = part.strip()
        if part and part.lower() != "nan":
            if re.fullmatch(r"\d+\.0", part):
                part = part[:-2]
            out.append(part)
    return out


def parse_sym_set(val: Any) -> list[str]:
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [p.strip().upper() for p in re.split(r"[;,|\s]+", s) if p.strip() and p.strip().lower() != "nan"]


def parse_mondo_xrefs(obo_path: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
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
            elif cur_id and not cur_obs and line.startswith("xref: "):
                rest = line.split("xref: ", 1)[1]
                x = rest.split()[0].strip().replace("Orphanet:", "ORPHA:")
                if x.startswith(("OMIM:", "ORPHA:", "OMIMPS:")):
                    general_xref[x].add(cur_id)
                    if "equivalentTo" in rest or "exactMatch" in rest:
                        exact_xref[x].add(cur_id)
    return exact_xref, general_xref


def build_prompt(hpo_names: str, candidate_genes: list[str]) -> str:
    gene_str = ", ".join(candidate_genes)
    return (
        "You are an expert in the field of rare disease. You will be provided and asked about a complicated clinical case;\n"
        "Based on the patient's phenotype information and candidate variant genes from sequencing "
        "(only one candidate gene may be causal, while the others are bystander variants), "
        "provide the 10 most likely rare disease diagnoses.\n\n"
        "# Requirements:\n"
        "1. Return exactly 10 distinct diagnoses, ranked from most likely to least likely.\n"
        "2. Use the most specific disease names possible.\n"
        "3. Do not include explanations, comments, or probabilities.\n"
        "4. Return valid JSON only.\n\n"
        "# Patient phenotype information:\n"
        f"{hpo_names}\n\n"
        "# Patient's candidate variant genes:\n"
        f"{gene_str}\n\n"
        "# Output format:\n"
        "{\n"
        '  "ranked_diagnoses": [\n'
        '    "diagnosis 1",\n'
        '    "diagnosis 2",\n'
        '    "diagnosis 3",\n'
        '    "diagnosis 4",\n'
        '    "diagnosis 5",\n'
        '    "diagnosis 6",\n'
        '    "diagnosis 7",\n'
        '    "diagnosis 8",\n'
        '    "diagnosis 9",\n'
        '    "diagnosis 10"\n'
        "  ]\n"
        "}"
    )


def main() -> None:
    print("Loading MONDO xrefs and 7,559-disease gene pools...")
    exact_xref, general_xref = parse_mondo_xrefs(OBO_PATH)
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

    gid_to_sym: dict[str, str] = {}
    gold_mondo_gids: dict[str, set[str]] = defaultdict(set)
    gold_mondo_gsyms: dict[str, set[str]] = defaultdict(set)
    model_tier1_gids: dict[str, set[str]] = {}
    cat_gids: set[str] = set()

    for m_slug in MODELS:
        dks_df = pd.read_excel(DKS_PATH, sheet_name=m_slug)
        did_gpct = {}
        for _, r in dks_df.iterrows():
            did = str(r["disease_id"]).strip().replace("Orphanet:", "ORPHA:")
            did_gpct[did] = float(r["gene_ppl_pct"]) if pd.notna(r["gene_ppl_pct"]) else np.nan

        model_gid_gpct: dict[str, list[float]] = defaultdict(list)
        with open(KP_RES / f"{m_slug}_standardized.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                did = str(obj["disease_id"]).strip().replace("Orphanet:", "ORPHA:")
                mid = str(obj.get("MONDO_id") or "").strip() or did_to_mondo.get(did, "")
                gpct = did_gpct.get(did, np.nan)
                pred_gids = {str(x).strip() for x in (obj.get("gene_ids") or []) if x is not None and str(x).strip()}
                g_ids = parse_id_set(obj.get("gold_ncbi_gene_id"))
                g_syms = parse_sym_set(obj.get("gold_gene_symbol"))
                for gid, gsym in zip(g_ids, g_syms):
                    cat_gids.add(gid)
                    gid_to_sym.setdefault(gid, gsym)
                if mid:
                    gold_mondo_gids[mid].update(g_ids)
                    gold_mondo_gsyms[mid].update(g_syms)
                if pd.notna(gpct):
                    for g in pred_gids:
                        model_gid_gpct[g].append(gpct)

        model_tier1_gids[m_slug] = {
            g for g in cat_gids if model_gid_gpct.get(g) and float(np.min(model_gid_gpct[g])) <= 50.0
        }

    random_pool = sorted(gid_to_sym.keys())
    tier1_pool = sorted(set.intersection(*model_tier1_gids.values()) & set(gid_to_sym.keys()))
    print(f"Random rare-disease gene pool: {len(random_pool):,} genes")
    print(f"Consensus 4/4 Tier-1 bystander gene pool: {len(tier1_pool):,} genes")

    # Load PhenopacketStore and sample 1,000 cases (all 771 unique MONDOs + 229 random extras)
    ps = pd.read_excel(PS_PATH)
    ps["orig_row_idx"] = np.arange(len(ps))
    rng = np.random.default_rng(SEED)

    # Step 1: 1 case per unique MONDO_id (sorted deterministically)
    selected_indices: list[int] = []
    for mid, grp in ps.groupby("MONDO_id", sort=True):
        idxs = grp["orig_row_idx"].to_numpy()
        pick = int(rng.choice(idxs))
        selected_indices.append(pick)

    selected_set = set(selected_indices)
    remaining_indices = np.array([i for i in range(len(ps)) if i not in selected_set], dtype=int)
    n_extra = TARGET_N_CASES - len(selected_indices)
    assert n_extra > 0
    extra_picks = rng.choice(remaining_indices, size=n_extra, replace=False).tolist()
    final_indices = sorted(selected_indices + extra_picks)
    sampled = ps.iloc[final_indices].copy().reset_index(drop=True)
    sampled["is_primary_mondo_rep"] = sampled["orig_row_idx"].isin(selected_set).astype(int)

    print(
        f"Sampled {len(sampled):,} PhenopacketStore cases covering "
        f"{sampled['MONDO_id'].nunique():,}/{ps['MONDO_id'].nunique():,} unique MONDO diseases."
    )

    # Save sampled cases manifest
    QUESTIONS_DIR.mkdir(parents=True, exist_ok=True)
    sampled.drop(columns=["Question_Diagnosis"]).to_csv(OUT_CASES_CSV, index=False, encoding="utf-8-sig")

    # Generate 4 paired arms per case
    records: list[dict[str, Any]] = []
    for row_i, row in sampled.iterrows():
        case_id = str(row["case_id"]).strip()
        true_gid = parse_id_set(row["variation gene id"])[0]
        true_sym = parse_sym_set(row["variation gene name"])[0]
        gold_mondos = [m.strip() for m in re.split(r"[;,]\s*", str(row["MONDO_id"]).strip()) if m.strip()]
        hpo_names = str(row["HPO names"]).strip()

        # Exclude true gene and all gold genes associated with the true MONDO_id(s)
        excl_gids = {true_gid}
        excl_syms = {true_sym}
        for gm in gold_mondos:
            excl_gids.update(gold_mondo_gids.get(gm, set()))
            excl_syms.update(gold_mondo_gsyms.get(gm, set()))

        elig_rand = [g for g in random_pool if g not in excl_gids and gid_to_sym[g] not in excl_syms]
        elig_t1 = [g for g in tier1_pool if g not in excl_gids and gid_to_sym[g] not in excl_syms]

        rand_10 = rng.choice(elig_rand, size=10, replace=False).tolist()
        t1_10 = rng.choice(elig_t1, size=10, replace=False).tolist()

        arm_specs = [
            ("random_k5", "Random rare-disease gene pool", 5, rand_10[:5]),
            ("random_k10", "Random rare-disease gene pool", 10, rand_10[:10]),
            ("tier1_k5", "Consensus 4/4 Tier-1 bystander pool", 5, t1_10[:5]),
            ("tier1_k10", "Consensus 4/4 Tier-1 bystander pool", 10, t1_10[:10]),
        ]

        for arm_id, pool_name, k_dist, dist_gids in arm_specs:
            dist_syms = [gid_to_sym[g] for g in dist_gids]
            pairs = [(true_gid, true_sym)] + list(zip(dist_gids, dist_syms))
            perm = rng.permutation(len(pairs))
            shuffled_pairs = [pairs[j] for j in perm]
            cand_gids = [p[0] for p in shuffled_pairs]
            cand_syms = [p[1] for p in shuffled_pairs]
            true_pos = cand_gids.index(true_gid) + 1  # 1-indexed

            records.append(
                {
                    "item_id": f"{case_id}__{arm_id}",
                    "case_id": case_id,
                    "orig_row_idx": int(row["orig_row_idx"]),
                    "arm": arm_id,
                    "distractor_pool": pool_name,
                    "n_distractor_genes": k_dist,
                    "total_candidate_genes": 1 + k_dist,
                    "true_gene_id": true_gid,
                    "true_gene_symbol": true_sym,
                    "true_gene_position": true_pos,
                    "distractor_gene_ids": dist_gids,
                    "distractor_gene_symbols": dist_syms,
                    "candidate_gene_ids": cand_gids,
                    "candidate_gene_symbols": cand_syms,
                    "MONDO_id": str(row["MONDO_id"]).strip(),
                    "MONDO_name": str(row["MONDO_name"]).strip(),
                    "disease_id": str(row["disease_id"]).strip(),
                    "disease_name": str(row["disease_name"]).strip(),
                    "hpo_count": int(row["hpo_count"]),
                    "HPO_names": hpo_names,
                    "prompt": build_prompt(hpo_names, cand_syms),
                }
            )

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "seed": SEED,
        "n_cases": len(sampled),
        "n_unique_mondo": int(sampled["MONDO_id"].nunique()),
        "n_arms": 4,
        "n_prompts_per_model": len(records),
        "total_calls_4_models": len(records) * len(MODELS),
        "random_pool_size": len(random_pool),
        "consensus_tier1_pool_size": len(tier1_pool),
        "arms": ["random_k5", "random_k10", "tier1_k5", "tier1_k10"],
    }
    with open(OUT_META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(records):,} multi-gene prompts -> {OUT_JSONL}")
    print(f"Sample prompt (item 0, {records[0]['item_id']}):\n{records[0]['prompt'][:520]}...")


if __name__ == "__main__":
    main()
