"""Clean and deduplicate the 9,172-row HPO rare-disease probing table to 7,559
unique active MONDO rare-disease entities (Option B).

Source of truth (immutable backup):
  - `archive/pre_7559_dedup_backup/code/questions/disease_to_phenotype_to_gene*.xlsx`
  - `archive/pre_7559_dedup_backup/code/disease_features/disease_meta_features.csv`
  - `archive/pre_7559_dedup_backup/code/knowledge_probing/results/{slug}_standardized.jsonl`
  - `archive/pre_7559_dedup_backup/code/knowledge_probing/results/gene_ncbi_mapping.csv`
  - `archive/pre_7559_dedup_backup/code/knowledge_probing/results/phenotype_full_oa_mapping.csv`

Deduplication rules (100% deterministic, zero LLM API calls required):
  1. Resolve obsolete MONDO IDs via `replaced_by` in `code/diagnosis/mondo-260706.obo`
     (e.g., MONDO:0014866 -> MONDO:0044640; MONDO:0859244 -> MONDO:0859003).
  2. Drop rows without an active `MONDO_id` (68 rows, predominantly non-disease
     physiological traits such as ear wax, blood groups, pigmentation variants, QTLs).
  3. Among rows sharing the same active `MONDO_id` (1,519 duplicated MONDOs across
     3,064 rows: 1,487 OMIM+ORPHA pairs + 52 duplicate OMIM IDs + minor same-registry
     duplicates), retain exactly 1 canonical representative row by strict priority:
       (a) Primary registry OMIM over ORPHA;
       (b) Exact case-insensitive match to the official MONDO canonical `name`;
       (c) Absence of malformed ", included" concatenation artifacts;
       (d) Higher reference HPO phenotype count, then higher causal gene count;
       (e) Original row index (`orig_idx`) ascending.
  4. Filter all 4 models' `{slug}_standardized.jsonl` to the exact 7,559 kept rows,
     storing the resolved active `MONDO_id` and `orig_idx`, and re-indexing `idx` 0..7558.
  5. Recompute exact `total_mentions` (and drop 0-mention tail strings) for
     `gene_ncbi_mapping.csv` and `phenotype_full_oa_mapping.csv` strictly over the
     7,559 kept diseases.

Outputs:
  - `code/questions/benchmark_dedup_audit_7559.xlsx` (full audit log)
  - Updated `code/questions/disease_to_phenotype_to_gene.xlsx` (7,559 rows)
  - Updated `code/questions/disease_to_phenotype_to_gene_with_questions.xlsx` (7,559 rows)
  - Updated `code/knowledge_probing/results/{slug}_standardized.jsonl` (7,559 rows each)
  - Updated `code/knowledge_probing/results/gene_ncbi_mapping.csv` & `phenotype_full_oa_mapping.csv`
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
ROOT_DIR = CODE_DIR.parent
BENCHMARKS_DIR = ROOT_DIR / "data" / "benchmarks"
BAK_DIR = ROOT_DIR / "archive" / "pre_7559_dedup_backup"
OBO_PATH = CODE_DIR / "diagnosis" / "mondo-260706.obo"

MODELS = ["deepseek-v4-flash", "kimi-k3.1-pro", "llama-4-maverick", "qwen4-max"]


def atomic_save_sheets(sheets: dict[str, pd.DataFrame], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    os.replace(tmp, path)


def parse_mondo_obo(obo_path: Path) -> tuple[set[str], set[str], dict[str, str], dict[str, str]]:
    active: set[str] = set()
    obsolete: set[str] = set()
    replaced_by: dict[str, str] = {}
    names: dict[str, str] = {}

    cur_id: str | None = None
    cur_obs = False
    with open(obo_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "[Term]":
                if cur_id:
                    (obsolete if cur_obs else active).add(cur_id)
                cur_id = None
                cur_obs = False
            elif line.startswith("id: MONDO:"):
                cur_id = line.split("id: ", 1)[1].strip()
            elif cur_id and line.startswith("name: "):
                names[cur_id] = line.split("name: ", 1)[1].strip()
            elif cur_id and line == "is_obsolete: true":
                cur_obs = True
            elif cur_id and line.startswith("replaced_by: MONDO:"):
                replaced_by[cur_id] = line.split("replaced_by: ", 1)[1].strip()
    if cur_id:
        (obsolete if cur_obs else active).add(cur_id)
    return active, obsolete, replaced_by, names


def resolve_active_mondo(mid: str, active: set[str], obsolete: set[str], replaced_by: dict[str, str]) -> str:
    s = str(mid).strip() if pd.notna(mid) else ""
    if not s or s.lower() == "nan":
        return ""
    seen: set[str] = set()
    cur = s
    while cur in obsolete and cur not in seen:
        seen.add(cur)
        if cur in replaced_by:
            cur = replaced_by[cur]
        else:
            return ""
    return cur if cur in active else ""


def norm_gene_key(s: Any) -> str:
    return " ".join(str(s).strip().split()).upper()


def norm_phen_key(s: Any) -> str:
    return " ".join(str(s).strip().split()).lower()


def main() -> None:
    assert BAK_DIR.exists(), f"Backup directory missing: {BAK_DIR}"
    active, obsolete, replaced_by, mondo_names = parse_mondo_obo(OBO_PATH)
    print(f"Loaded MONDO OBO: {len(active):,} active, {len(obsolete):,} obsolete terms")

    meta_raw = pd.read_csv(BAK_DIR / "code" / "disease_features" / "disease_meta_features.csv", encoding="utf-8-sig")
    q_raw = pd.read_excel(BAK_DIR / "code" / "questions" / "disease_to_phenotype_to_gene.xlsx")
    qq_raw = pd.read_excel(BAK_DIR / "code" / "questions" / "disease_to_phenotype_to_gene_with_questions.xlsx")

    assert len(meta_raw) == len(q_raw) == len(qq_raw) == 9172
    assert (meta_raw["disease_id"].values == q_raw["disease_id"].values).all()
    assert (meta_raw["disease_name"].values == q_raw["disease_name"].values).all()

    work = meta_raw[["disease_id", "disease_name", "MONDO_id", "source_registry", "gold_phenotype_count", "gold_gene_count"]].copy()
    work["orig_idx"] = range(len(work))
    work["orig_MONDO_id"] = work["MONDO_id"].fillna("").astype(str).str.strip()
    work["active_MONDO_id"] = work["orig_MONDO_id"].apply(lambda m: resolve_active_mondo(m, active, obsolete, replaced_by))
    work["MONDO_name"] = work["active_MONDO_id"].map(lambda m: mondo_names.get(m, ""))
    work["was_obsolete_replaced"] = (work["orig_MONDO_id"] != "") & (work["orig_MONDO_id"] != work["active_MONDO_id"]) & (work["active_MONDO_id"] != "")

    n_replaced = int(work["was_obsolete_replaced"].sum())
    print(f"Resolved obsolete MONDO IDs via replaced_by: {n_replaced}")

    # Step 1: drop rows without an active MONDO_id
    no_mondo_mask = work["active_MONDO_id"] == ""
    dropped_no_mondo = work[no_mondo_mask].copy()
    dropped_no_mondo["drop_reason"] = "no_active_mondo_id"
    dropped_no_mondo["kept_orig_idx"] = pd.NA
    dropped_no_mondo["kept_disease_id"] = ""

    valid = work[~no_mondo_mask].copy()
    print(f"Rows with active MONDO_id: {len(valid):,} (dropped {len(dropped_no_mondo)} empty/inactive)")

    # Step 2: deterministic ranking within each active_MONDO_id
    valid["is_omim_rank"] = (valid["source_registry"] != "OMIM").astype(int)  # 0 for OMIM, 1 for ORPHA
    valid["exact_mondo_name_rank"] = (
        valid["disease_name"].astype(str).str.strip().str.lower()
        != valid["MONDO_name"].astype(str).str.strip().str.lower()
    ).astype(int)
    valid["has_included_artifact"] = valid["disease_name"].astype(str).str.lower().str.contains(", included", regex=False).astype(int)
    valid["neg_phen_cnt"] = -valid["gold_phenotype_count"].fillna(0).astype(int)
    valid["neg_gene_cnt"] = -valid["gold_gene_count"].fillna(0).astype(int)

    ranked = valid.sort_values(
        by=["active_MONDO_id", "is_omim_rank", "exact_mondo_name_rank", "has_included_artifact", "neg_phen_cnt", "neg_gene_cnt", "orig_idx"],
        ascending=[True, True, True, True, True, True, True],
    )

    kept_rows = ranked.drop_duplicates(subset=["active_MONDO_id"], keep="first").sort_values("orig_idx").copy()
    kept_set = set(kept_rows["orig_idx"].tolist())
    mondo_to_kept = dict(zip(kept_rows["active_MONDO_id"], zip(kept_rows["orig_idx"], kept_rows["disease_id"])))

    dropped_dup = valid[~valid["orig_idx"].isin(kept_set)].copy()
    dup_reasons = []
    kept_orig_idxs = []
    kept_dids = []
    for _, r in dropped_dup.iterrows():
        k_idx, k_did = mondo_to_kept[r["active_MONDO_id"]]
        kept_orig_idxs.append(k_idx)
        kept_dids.append(k_did)
        if str(r["disease_id"]).strip() == str(k_did).strip():
            dup_reasons.append("duplicate_same_disease_id")
        else:
            dup_reasons.append(f"duplicate_mondo_cross_entry ({r['source_registry']}_dropped_for_canonical)")
    dropped_dup["drop_reason"] = dup_reasons
    dropped_dup["kept_orig_idx"] = kept_orig_idxs
    dropped_dup["kept_disease_id"] = kept_dids

    dropped_all = pd.concat([dropped_no_mondo, dropped_dup], ignore_index=True).sort_values("orig_idx")

    # Strict invariants
    assert len(kept_rows) == 7559, f"Expected 7559 unique active MONDOs, got {len(kept_rows)}"
    assert kept_rows["active_MONDO_id"].nunique() == 7559
    assert kept_rows["disease_id"].nunique() == 7559
    assert len(dropped_all) == 9172 - 7559 == 1613
    assert all(m in active for m in kept_rows["active_MONDO_id"])

    kept_orig_order = kept_rows["orig_idx"].tolist()
    orig_to_new_idx = {orig_i: new_i for new_i, orig_i in enumerate(kept_orig_order)}
    orig_to_active_mondo = dict(zip(kept_rows["orig_idx"], kept_rows["active_MONDO_id"]))
    orig_to_mondo_name = dict(zip(kept_rows["orig_idx"], kept_rows["MONDO_name"]))

    # Save audit workbook
    reason_vc = dropped_all["drop_reason"].value_counts().reset_index()
    reason_vc.columns = ["Drop_Reason", "Count"]
    summary_df = pd.DataFrame([
        {"Metric": "Original HPO disease records", "Value": 9172},
        {"Metric": "Dropped: no active MONDO ID (mostly non-disease traits/QTLs)", "Value": len(dropped_no_mondo)},
        {"Metric": "Dropped: duplicate same disease_id (OMIM)", "Value": int((dropped_dup["drop_reason"] == "duplicate_same_disease_id").sum())},
        {"Metric": "Dropped: duplicate active MONDO across OMIM/ORPHA entries", "Value": int((dropped_dup["drop_reason"] != "duplicate_same_disease_id").sum())},
        {"Metric": "Total dropped records", "Value": len(dropped_all)},
        {"Metric": "Retained unique active MONDO rare diseases", "Value": len(kept_rows)},
        {"Metric": "Retained OMIM primary entries", "Value": int((kept_rows["source_registry"] == "OMIM").sum())},
        {"Metric": "Retained ORPHA primary entries", "Value": int((kept_rows["source_registry"] == "ORPHA").sum())},
        {"Metric": "Obsolete MONDO IDs updated via replaced_by", "Value": n_replaced},
    ])
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = BENCHMARKS_DIR / "benchmark_dedup_audit_7559.xlsx"
    atomic_save_sheets(
        {
            "Summary": summary_df,
            "Drop_Reason_Counts": reason_vc,
            "Kept_7559_Unique_MONDO": kept_rows[["orig_idx", "disease_id", "source_registry", "disease_name", "active_MONDO_id", "MONDO_name", "gold_phenotype_count", "gold_gene_count", "was_obsolete_replaced"]],
            "Dropped_1613_Rows": dropped_all[["orig_idx", "disease_id", "source_registry", "disease_name", "orig_MONDO_id", "active_MONDO_id", "gold_phenotype_count", "gold_gene_count", "drop_reason", "kept_orig_idx", "kept_disease_id"]],
        },
        audit_path,
    )
    print(f"Saved deduplication audit -> {audit_path}")

    # Step 3: Save cleaned question tables (7,559 rows)
    q_clean = q_raw.iloc[kept_orig_order].copy().reset_index(drop=True)
    q_clean.insert(0, "MONDO_id", [orig_to_active_mondo[i] for i in kept_orig_order])
    q_clean.insert(1, "MONDO_name", [orig_to_mondo_name[i] for i in kept_orig_order])
    q_clean.to_excel(BENCHMARKS_DIR / "disease_to_phenotype_to_gene.xlsx", index=False)

    qq_clean = qq_raw.iloc[kept_orig_order].copy().reset_index(drop=True)
    qq_clean.insert(0, "MONDO_id", [orig_to_active_mondo[i] for i in kept_orig_order])
    qq_clean.insert(1, "MONDO_name", [orig_to_mondo_name[i] for i in kept_orig_order])
    qq_clean.to_excel(BENCHMARKS_DIR / "disease_to_phenotype_to_gene_with_questions.xlsx", index=False)
    print(f"Updated {BENCHMARKS_DIR / 'disease_to_phenotype_to_gene*.xlsx'} -> 7,559 rows")

    # Step 4: Filter all 4 models' standardized JSONLs & recount exact mentions for Gene and Phenotype
    gene_counter: Counter[str] = Counter()
    gene_spellings: dict[str, set[str]] = defaultdict(set)
    phen_counter: Counter[str] = Counter()

    kp_res_bak = BAK_DIR / "code" / "knowledge_probing" / "results"
    kp_res_out = CODE_DIR / "knowledge_probing" / "results"

    for slug in MODELS:
        src = kp_res_bak / f"{slug}_standardized.jsonl"
        dst = kp_res_out / f"{slug}_standardized.jsonl"
        kept_recs = []
        with open(src, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                oidx = int(rec["idx"])
                if oidx not in orig_to_new_idx:
                    continue
                rec["orig_idx"] = oidx
                rec["idx"] = orig_to_new_idx[oidx]
                rec["MONDO_id"] = orig_to_active_mondo[oidx]
                kept_recs.append(rec)

                for raw_g in rec.get("answer_genes", []):
                    gk = norm_gene_key(raw_g)
                    if gk:
                        gene_counter[gk] += 1
                        gene_spellings[gk].add(str(raw_g).strip())
                for raw_p in rec.get("answer_phenotypes", []):
                    pk = norm_phen_key(raw_p)
                    if pk:
                        phen_counter[pk] += 1

        kept_recs.sort(key=lambda x: x["idx"])
        assert len(kept_recs) == 7559, f"{slug} kept {len(kept_recs)} != 7559"
        tmp = dst.with_suffix(".tmp.jsonl")
        with open(tmp, "w", encoding="utf-8") as f:
            for rec in kept_recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, dst)
        print(f"Filtered {slug}_standardized.jsonl -> 7,559 rows")

    # Step 5: Recompute exact mention counts in gene_ncbi_mapping.csv and phenotype_full_oa_mapping.csv
    g_map_bak = pd.read_csv(kp_res_bak / "gene_ncbi_mapping.csv")
    g_map_bak["gene_key_norm"] = g_map_bak["gene_key"].astype(str).apply(norm_gene_key)
    g_map_bak["total_mentions"] = g_map_bak["gene_key_norm"].map(lambda k: int(gene_counter.get(k, 0)))
    g_map_new = g_map_bak[g_map_bak["total_mentions"] > 0].drop(columns=["gene_key_norm"]).copy()
    g_map_new["variant_spellings"] = g_map_new["gene_key"].astype(str).apply(
        lambda k: "; ".join(sorted(gene_spellings.get(norm_gene_key(k), set())))
    )
    g_map_new.to_csv(kp_res_out / "gene_ncbi_mapping.csv", index=False, encoding="utf-8-sig")

    p_map_bak = pd.read_csv(kp_res_bak / "phenotype_full_oa_mapping.csv")
    p_map_bak["phen_key_norm"] = p_map_bak["phenotype_key"].astype(str).apply(norm_phen_key)
    p_map_bak["total_mentions"] = p_map_bak["phen_key_norm"].map(lambda k: int(phen_counter.get(k, 0)))
    p_map_new = p_map_bak[p_map_bak["total_mentions"] > 0].drop(columns=["phen_key_norm"]).copy()
    p_map_new.to_csv(kp_res_out / "phenotype_full_oa_mapping.csv", index=False, encoding="utf-8-sig")

    print(
        f"Updated gene_ncbi_mapping.csv: {len(g_map_bak):,} -> {len(g_map_new):,} unique strings, "
        f"{int(g_map_new['total_mentions'].sum()):,} total mentions (JSONL sum={sum(gene_counter.values()):,})"
    )
    print(
        f"Updated phenotype_full_oa_mapping.csv: {len(p_map_bak):,} -> {len(p_map_new):,} unique strings, "
        f"{int(p_map_new['total_mentions'].sum()):,} total mentions (JSONL sum={sum(phen_counter.values()):,})"
    )
    assert int(g_map_new["total_mentions"].sum()) == sum(gene_counter.values()), "Gene mention count mismatch!"
    assert int(p_map_new["total_mentions"].sum()) == sum(phen_counter.values()), "Phenotype mention count mismatch!"
    print("ALL INVARIANTS PASSED!")


if __name__ == "__main__":
    main()
