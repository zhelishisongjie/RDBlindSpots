"""Clean and standardize the 4 downstream rare-disease diagnosis question datasets.

Operations performed:
1. Back up raw input Excel files to `Questions/raw_backup/` (first run only; never overwrites backup).
2. Map gold `OMIM` / `ORPHA` disease IDs to active MONDO IDs using `code/diagnosis/mondo-260706.obo`:
   - Priority 1: `equivalentTo` / `exactMatch` xref -> active MONDO ID (following `replaced_by`).
   - Priority 2: General OMIM/ORPHA xref -> active MONDO ID (following `replaced_by`).
   - Priority 3: Obsolete MONDO term with a unique `consider` target (e.g., OMIM:190351 -> MONDO:0008596).
3. Remove `# Requirements` item #3 (`Rank diagnoses primarily according to the patient's phenotype information.`)
   and renumber items 4->3, 5->4 across all 4 cohorts.
4. Fill missing `disease_name` for `RareBench` `HMS_67` (`OMIM:607665`) from MONDO canonical name.
5. Add metadata columns (`MONDO_id`, `MONDO_name`, `MONDO_mapping_source`, `hpo_count`, `in_9172_benchmark`)
   while keeping original `disease_id` untouched.
6. Drop rows whose gold disease ID cannot map to any active MONDO term (logged to `cleaning_audit_report.xlsx`).
7. Keep within-dataset duplicates untouched as requested; for `PhenopacketStore`, save both the full cleaned
   dataset (`PhenopacketStore_questions_full_cleaned.xlsx`) and the stratified-cap subset (max 5 cases per
   MONDO_id, `seed=42`) as `PhenopacketStore_questions.xlsx`.
"""

from __future__ import annotations

import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

DIAGNOSIS_DIR = Path(__file__).resolve().parent
CODE_DIR = DIAGNOSIS_DIR.parent
REPO_ROOT = CODE_DIR.parent
QUESTIONS_DIR = REPO_ROOT / "data" / "benchmarks"
RAW_BACKUP_DIR = QUESTIONS_DIR / "raw_backup"
OBO_PATH = DIAGNOSIS_DIR / "mondo-260706.obo"
BENCHMARK_PATH = REPO_ROOT / "data" / "summary_metrics" / "cross_model_comparison.xlsx"

PHENOPACKET_CAP_PER_DISEASE = 5
RANDOM_SEED = 42

DATASETS = [
    ("FGDD", "FGDD_questions.xlsx"),
    ("RareBench", "RareBench_questions.xlsx"),
    ("PhenopacketStore", "PhenopacketStore_questions.xlsx"),
    ("SHEPHERD_MyGene2", "SHEPHERD_MyGene2_questions.xlsx"),
]


def parse_mondo_obo(obo_path: Path) -> dict[str, Any]:
    exact_xref: dict[str, set[str]] = defaultdict(set)
    general_xref: dict[str, set[str]] = defaultdict(set)
    obsolete_xref: dict[str, set[str]] = defaultdict(set)
    names: dict[str, str] = {}
    obsolete: set[str] = set()
    replaced_by: dict[str, str] = {}
    considers: dict[str, list[str]] = defaultdict(list)

    cur_id: str | None = None
    cur_obsolete = False
    cur_exact: list[str] = []
    cur_general: list[str] = []

    def flush() -> None:
        if not cur_id:
            return
        if cur_obsolete:
            for x in cur_exact + cur_general:
                obsolete_xref[x].add(cur_id)
        else:
            for x in cur_exact:
                exact_xref[x].add(cur_id)
            for x in cur_general:
                general_xref[x].add(cur_id)

    with open(obo_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "[Term]":
                flush()
                cur_id = None
                cur_obsolete = False
                cur_exact = []
                cur_general = []
            elif line.startswith("id: MONDO:"):
                cur_id = line.split("id: ", 1)[1].strip()
            elif cur_id and line.startswith("name: "):
                names[cur_id] = line.split("name: ", 1)[1].strip()
            elif cur_id and line == "is_obsolete: true":
                obsolete.add(cur_id)
                cur_obsolete = True
            elif cur_id and line.startswith("replaced_by: MONDO:"):
                replaced_by[cur_id] = line.split("replaced_by: ", 1)[1].strip()
            elif cur_id and line.startswith("consider: MONDO:"):
                considers[cur_id].append(line.split("consider: ", 1)[1].strip())
            elif cur_id and line.startswith("xref: "):
                rest = line.split("xref: ", 1)[1]
                xref_id = rest.split()[0].strip().replace("Orphanet:", "ORPHA:")
                if xref_id.startswith(("OMIM:", "ORPHA:", "OMIMPS:")):
                    cur_general.append(xref_id)
                    if "equivalentTo" in rest or "exactMatch" in rest:
                        cur_exact.append(xref_id)
            elif cur_id and line.startswith("property_value: skos:exactMatch "):
                rest = line.split("property_value: skos:exactMatch ", 1)[1]
                xref_id = rest.split()[0].strip().replace("Orphanet:", "ORPHA:")
                if xref_id.startswith(("OMIM:", "ORPHA:", "OMIMPS:")):
                    cur_exact.append(xref_id)
                    cur_general.append(xref_id)
        flush()

    return {
        "exact_xref": exact_xref,
        "general_xref": general_xref,
        "obsolete_xref": obsolete_xref,
        "names": names,
        "obsolete": obsolete,
        "replaced_by": replaced_by,
        "considers": considers,
    }


def resolve_obsolete(mid: str, obo: dict[str, Any], allow_single_consider: bool = False) -> str | None:
    seen: set[str] = set()
    cur = mid
    while cur in obo["obsolete"] and cur not in seen:
        seen.add(cur)
        if cur in obo["replaced_by"]:
            cur = obo["replaced_by"][cur]
        elif allow_single_consider and len(obo["considers"].get(cur, [])) == 1:
            cur = obo["considers"][cur][0]
        else:
            return None
    return None if cur in obo["obsolete"] else cur


def map_disease_id_to_mondo(raw_did: str, obo: dict[str, Any]) -> tuple[list[str], str]:
    parts = [
        p.strip().replace("Orphanet:", "ORPHA:")
        for p in re.split(r"[;,]\s*", str(raw_did).strip())
        if p.strip()
    ]
    # 1. Active exact/equivalent xrefs
    mids: set[str] = set()
    for p in parts:
        mids.update(obo["exact_xref"].get(p, set()))
    if mids:
        return sorted(mids), "obo_exact"

    # 2. Active general xrefs
    for p in parts:
        mids.update(obo["general_xref"].get(p, set()))
    if mids:
        return sorted(mids), "obo_xref"

    # 3. Obsolete xrefs with replaced_by
    for p in parts:
        for obs_m in obo["obsolete_xref"].get(p, set()):
            res = resolve_obsolete(obs_m, obo, allow_single_consider=False)
            if res:
                mids.add(res)
    if mids:
        return sorted(mids), "obo_obsolete_replaced"

    # 4. Obsolete xrefs with unique consider target (e.g., OMIM:190351 -> MONDO:0008596)
    for p in parts:
        for obs_m in obo["obsolete_xref"].get(p, set()):
            res = resolve_obsolete(obs_m, obo, allow_single_consider=True)
            if res:
                mids.add(res)
    if mids:
        return sorted(mids), "obo_obsolete_consider"

    return [], "unmapped"


def clean_prompt(prompt: str) -> str:
    text = str(prompt).replace("\r\n", "\n")
    # Remove rule 3 and renumber 4->3, 5->4
    rule3_pattern = (
        r"\n3\. Rank diagnoses primarily according to the patient's phenotype information\.\n"
        r"4\. Do not include explanations, comments, or probabilities\.\n"
        r"5\. Return valid JSON only\."
    )
    replacement = (
        "\n3. Do not include explanations, comments, or probabilities.\n"
        "4. Return valid JSON only."
    )
    new_text, n_sub = re.subn(rule3_pattern, replacement, text)
    if n_sub == 0:
        # Check if already cleaned
        if "3. Do not include explanations, comments, or probabilities.\n4. Return valid JSON only." in text:
            return text
        raise ValueError(f"Unexpected prompt requirements block:\n{text[:400]}")
    assert "Rank diagnoses primarily according to the patient's phenotype information" not in new_text
    return new_text


def count_hpo_terms(hpo_str: Any) -> int:
    if pd.isna(hpo_str):
        return 0
    return len(re.findall(r"HP:\d+", str(hpo_str)))


def main() -> None:
    print(f"Parsing {OBO_PATH} ...")
    obo = parse_mondo_obo(OBO_PATH)
    print(
        f"  Loaded {len(obo['names']):,} MONDO terms "
        f"({len(obo['obsolete']):,} obsolete, {len(obo['exact_xref']):,} exact xrefs, {len(obo['general_xref']):,} general xrefs)"
    )

    # Load 9,172 benchmark diseases (map benchmark disease_ids with mondo-260706.obo too for consistent matching)
    bench = pd.read_excel(BENCHMARK_PATH, sheet_name="all_diseases_cross_model")
    bench_dids = set(bench["disease_id"].dropna().astype(str).str.strip())
    bench_mondos = set(bench["MONDO_id"].dropna().astype(str).str.strip())
    for did in bench_dids:
        mids, _ = map_disease_id_to_mondo(did, obo)
        bench_mondos.update(mids)
    print(f"  9,172 benchmark lookup ready: {len(bench_dids):,} disease_ids, {len(bench_mondos):,} MONDO_ids")

    # Ensure raw backups exist before touching any question file
    RAW_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for _, fname in DATASETS:
        src = QUESTIONS_DIR / fname
        bak = RAW_BACKUP_DIR / fname
        if not bak.exists():
            shutil.copy2(src, bak)
            print(f"  Backed up raw {fname} -> {bak}")
        else:
            print(f"  Using existing raw backup {bak}")

    summary_rows: list[dict[str, Any]] = []
    dropped_rows: list[pd.DataFrame] = []

    for ds_name, fname in DATASETS:
        raw_path = RAW_BACKUP_DIR / fname
        df = pd.read_excel(raw_path)
        n_raw = len(df)

        # Clean prompt
        df["Question_Diagnosis"] = df["Question_Diagnosis"].apply(clean_prompt)

        # Map MONDO
        mondo_ids: list[str | None] = []
        mondo_names: list[str | None] = []
        mondo_sources: list[str] = []
        in_bench_flags: list[bool] = []

        for _, row in df.iterrows():
            raw_did = str(row["disease_id"]).strip()
            parts = [p.strip().replace("Orphanet:", "ORPHA:") for p in re.split(r"[;,]\s*", raw_did) if p.strip()]
            mids, src_tag = map_disease_id_to_mondo(raw_did, obo)
            if mids:
                mondo_ids.append("; ".join(mids))
                mondo_names.append("; ".join(obo["names"].get(m, "") for m in mids))
                in_b = any(m in bench_mondos for m in mids) or any(p in bench_dids for p in parts)
            else:
                mondo_ids.append(None)
                mondo_names.append(None)
                in_b = any(p in bench_dids for p in parts)
            mondo_sources.append(src_tag)
            in_bench_flags.append(in_b)

        # Insert new columns right after disease_id (keep original disease_id untouched)
        df["MONDO_id"] = mondo_ids
        df["MONDO_name"] = mondo_names
        df["MONDO_mapping_source"] = mondo_sources
        df["hpo_count"] = df["HPO ids"].apply(count_hpo_terms)
        df["in_9172_benchmark"] = in_bench_flags

        # Fill missing disease_name (RareBench HMS_67) from MONDO_name
        missing_name_mask = df["disease_name"].isna() & df["MONDO_name"].notna()
        n_filled_names = int(missing_name_mask.sum())
        if n_filled_names > 0:
            df.loc[missing_name_mask, "disease_name"] = df.loc[missing_name_mask, "MONDO_name"]
            filled_ids = df.loc[missing_name_mask, "case_id"].tolist()
            print(f"  [{ds_name}] Filled {n_filled_names} missing disease_name(s): {filled_ids}")

        # Reorder columns nicely
        preferred_order = [
            "case_id",
            "subset",
            "pmid",
            "variation gene name",
            "variation gene id",
            "HPO ids",
            "HPO names",
            "hpo_count",
            "disease_name",
            "disease_id",
            "MONDO_id",
            "MONDO_name",
            "MONDO_mapping_source",
            "in_9172_benchmark",
            "Question_Diagnosis",
        ]
        ordered_cols = [c for c in preferred_order if c in df.columns] + [
            c for c in df.columns if c not in preferred_order
        ]
        df = df[ordered_cols]

        # Separate unmapped rows
        unmapped_df = df[df["MONDO_id"].isna()].copy()
        cleaned_df = df[df["MONDO_id"].notna()].reset_index(drop=True)
        if len(unmapped_df) > 0:
            unmapped_df.insert(0, "dataset", ds_name)
            dropped_rows.append(unmapped_df[["dataset", "case_id", "disease_id", "disease_name", "in_9172_benchmark"]])

        n_mapped = len(cleaned_df)
        n_unique_mondo = int(cleaned_df["MONDO_id"].nunique())

        if ds_name == "PhenopacketStore":
            # Save full cleaned version
            full_out = QUESTIONS_DIR / "PhenopacketStore_questions_full_cleaned.xlsx"
            cleaned_df.to_excel(full_out, index=False)

            # Stratified cap: max 5 cases per MONDO_id (deterministic seed=42, preserve original order)
            sampled_indices: list[int] = []
            for _, grp in cleaned_df.groupby("MONDO_id", sort=False):
                if len(grp) <= PHENOPACKET_CAP_PER_DISEASE:
                    sampled_indices.extend(grp.index.tolist())
                else:
                    sampled_indices.extend(
                        grp.sample(n=PHENOPACKET_CAP_PER_DISEASE, random_state=RANDOM_SEED).index.tolist()
                    )
            sampled_indices.sort()
            final_df = cleaned_df.loc[sampled_indices].reset_index(drop=True)
            final_out = QUESTIONS_DIR / fname
            final_df.to_excel(final_out, index=False)
            note = f"Stratified cap={PHENOPACKET_CAP_PER_DISEASE}/MONDO_id (seed={RANDOM_SEED}); full cleaned saved separately"
        else:
            final_df = cleaned_df
            final_out = QUESTIONS_DIR / fname
            final_df.to_excel(final_out, index=False)
            note = "All MONDO-mapped cases retained"

        summary_rows.append(
            {
                "dataset": ds_name,
                "raw_rows": n_raw,
                "dropped_unmapped_mondo": len(unmapped_df),
                "mapped_rows": n_mapped,
                "final_rows_for_inference": len(final_df),
                "unique_MONDO_diseases": int(final_df["MONDO_id"].nunique()),
                "all_mapped_unique_MONDO": n_unique_mondo,
                "in_9172_benchmark_rows": int(final_df["in_9172_benchmark"].sum()),
                "in_9172_benchmark_pct": round(100.0 * final_df["in_9172_benchmark"].mean(), 2),
                "filled_missing_disease_name": n_filled_names,
                "max_cases_per_disease": int(final_df["MONDO_id"].value_counts().max()),
                "note": note,
            }
        )
        print(
            f"  [{ds_name}] raw={n_raw} -> mapped={n_mapped} (dropped={len(unmapped_df)}) -> "
            f"final={len(final_df)} | unique_MONDO={final_df['MONDO_id'].nunique()} | "
            f"in_9172={final_df['in_9172_benchmark'].sum()} ({100*final_df['in_9172_benchmark'].mean():.1f}%)"
        )

    # Save audit report
    audit_path = QUESTIONS_DIR / "cleaning_audit_report.xlsx"
    summary_df = pd.DataFrame(summary_rows)
    dropped_all = pd.concat(dropped_rows, ignore_index=True) if dropped_rows else pd.DataFrame()
    with pd.ExcelWriter(audit_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="cleaning_summary", index=False)
        dropped_all.to_excel(writer, sheet_name="dropped_unmapped_rows", index=False)

    print(f"\nSaved cleaning audit report to {audit_path}")
    print(f"Total final cases across 4 cohorts: {summary_df['final_rows_for_inference'].sum():,}")


if __name__ == "__main__":
    main()
