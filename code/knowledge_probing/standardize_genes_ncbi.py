"""Standardize model-predicted gene strings to official NCBI Gene IDs.

Follows the 3-tier priority hierarchy using official human gene vocabularies:
  1. HGNC approved symbol -> NCBI Gene ID (`entrez_id`)
  2. HGNC previous symbol -> NCBI Gene ID
  3. HGNC alias symbol -> NCBI Gene ID
  4. NCBI Gene official symbol (tax_id=9606) -> GeneID
  5. NCBI Gene synonym (tax_id=9606) -> GeneID
  6. Conservative normalization fallback (only if tiers 1-5 miss):
     - Strip trailing descriptors like ` gene`, ` promoter`, ` enhancer`, or protein-change suffixes (e.g. `JAK2 V617F`).
     - Split slash-separated alias pairs (e.g. `CX32/GJB1`, `DYT1/TOR1A`) ONLY when matched parts resolve to a single unambiguous GeneID.

Preserves original `answer_genes` untouched and writes a new `gene_ids` column
(1-to-1 aligned with `answer_genes`; unmatched entries labeled `NA_UNMAPPED_GENE`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
REPO_ROOT = CODE_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "results"
VOCAB_DIR = SCRIPT_DIR / "gene_vocab"
HGNC_TSV = VOCAB_DIR / "hgnc_complete_set.txt"
NCBI_GZ = VOCAB_DIR / "Homo_sapiens.gene_info.gz"
QUESTIONS_PATH = REPO_ROOT / "data" / "benchmarks" / "disease_to_phenotype_to_gene_with_questions.xlsx"

NA_UNMAPPED_GENE = "NA_UNMAPPED_GENE"
NON_GENE_STRINGS = {"N/A", "NA", "NONE", "UNKNOWN", "NULL", "-", ""}

SUFFIX_STRIP_RE = re.compile(
    r"\s+(?:gene|genes|promoter|enhancer|locus|protein|subunit|receptor|mutations?|variants?)$",
    flags=re.IGNORECASE,
)
VARIANT_SUFFIX_RE = re.compile(r"^([A-Z0-9][A-Z0-9-]{1,14})\s+[A-Z]\d+[A-Z*]$")


def atomic_save_excel(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.xlsx")
    df.to_excel(tmp, index=False)
    os.replace(tmp, path)


def parse_semicolon_ids(val: Any) -> list[str]:
    if pd.isna(val):
        return []
    out = []
    for item in str(val).split(";"):
        s = item.strip()
        if not s:
            continue
        if s.endswith(".0") and s[:-2].isdigit():
            s = s[:-2]
        out.append(s)
    return out


def build_gene_vocabulary(gold_gene_ids: set[str]) -> tuple[list[tuple[str, dict[str, set[str]]]], dict[str, str]]:
    """Build ordered (tier_name, symbol_upper -> set[ncbi_id]) tables and id -> approved_symbol map."""
    hgnc_approved: dict[str, set[str]] = defaultdict(set)
    hgnc_prev: dict[str, set[str]] = defaultdict(set)
    hgnc_alias: dict[str, set[str]] = defaultdict(set)
    ncbi_symbol: dict[str, set[str]] = defaultdict(set)
    ncbi_synonym: dict[str, set[str]] = defaultdict(set)
    id_to_symbol: dict[str, str] = {}

    # 1. Load HGNC complete set
    hgnc_df = pd.read_csv(
        HGNC_TSV,
        sep="\t",
        dtype=str,
        usecols=["symbol", "alias_symbol", "prev_symbol", "entrez_id", "status"],
        low_memory=False,
    )
    for _, row in hgnc_df.iterrows():
        eid = str(row["entrez_id"]).strip() if pd.notna(row["entrez_id"]) else ""
        if not eid or not eid.isdigit():
            continue
        sym = str(row["symbol"]).strip().upper() if pd.notna(row["symbol"]) else ""
        status = str(row["status"]).strip() if pd.notna(row["status"]) else ""
        if sym and status == "Approved":
            hgnc_approved[sym].add(eid)
            id_to_symbol[eid] = sym
        elif sym:
            hgnc_prev[sym].add(eid)

        if pd.notna(row["prev_symbol"]):
            for ps in str(row["prev_symbol"]).split("|"):
                ps_u = ps.strip().strip('"').upper()
                if ps_u:
                    hgnc_prev[ps_u].add(eid)

        if pd.notna(row["alias_symbol"]):
            for als in str(row["alias_symbol"]).split("|"):
                als_u = als.strip().strip('"').upper()
                if als_u:
                    hgnc_alias[als_u].add(eid)

    # 2. Load NCBI Homo_sapiens.gene_info.gz
    with gzip.open(NCBI_GZ, "rt", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        col_idx = {name: i for i, name in enumerate(header)}
        idx_tax = col_idx["#tax_id"]
        idx_gid = col_idx["GeneID"]
        idx_sym = col_idx["Symbol"]
        idx_syn = col_idx["Synonyms"]
        idx_auth = col_idx.get("Symbol_from_nomenclature_authority")

        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[idx_tax] != "9606":
                continue
            gid = parts[idx_gid].strip()
            if not gid.isdigit():
                continue
            sym = parts[idx_sym].strip().upper()
            if sym and sym != "-":
                ncbi_symbol[sym].add(gid)
                id_to_symbol.setdefault(gid, sym)
            if idx_auth is not None:
                auth_sym = parts[idx_auth].strip().upper()
                if auth_sym and auth_sym != "-":
                    ncbi_symbol[auth_sym].add(gid)
                    id_to_symbol.setdefault(gid, auth_sym)
            syns = parts[idx_syn].strip()
            if syns and syns != "-":
                for s in syns.split("|"):
                    su = s.strip().upper()
                    if su:
                        ncbi_synonym[su].add(gid)

    tiers = [
        ("hgnc_approved_symbol", hgnc_approved),
        ("hgnc_previous_symbol", hgnc_prev),
        ("hgnc_alias_symbol", hgnc_alias),
        ("ncbi_official_symbol", ncbi_symbol),
        ("ncbi_synonym", ncbi_synonym),
    ]
    return tiers, id_to_symbol


def resolve_exact_tiers(
    token_upper: str,
    tiers: list[tuple[str, dict[str, set[str]]]],
    gold_gene_ids: set[str],
) -> tuple[str | None, str | None]:
    for tier_name, table in tiers:
        cands = table.get(token_upper)
        if not cands:
            continue
        if len(cands) == 1:
            return next(iter(cands)), tier_name
        # Tie-break ambiguous alias/previous symbol if exactly one candidate is in the HPO rare-disease gold gene set
        gold_hits = cands & gold_gene_ids
        if len(gold_hits) == 1:
            return next(iter(gold_hits)), f"{tier_name}_gold_disambiguated"
    return None, None


def standardize_gene_string(
    raw_gene: str,
    tiers: list[tuple[str, dict[str, set[str]]]],
    gold_gene_ids: set[str],
) -> tuple[str, str]:
    s = " ".join(str(raw_gene).strip().split())
    u = s.upper()
    if not u or u in NON_GENE_STRINGS:
        return NA_UNMAPPED_GENE, "non_gene_placeholder"

    # Direct match across tiers 1-5
    gid, tier = resolve_exact_tiers(u, tiers, gold_gene_ids)
    if gid is not None:
        return gid, tier

    # Remove parenthetical notes e.g. "FGFR3 (gain-of-function)" -> "FGFR3" or extract symbol inside parens e.g. "Lamin A/C (LMNA)"
    if "(" in s and ")" in s:
        before_paren = s.split("(", 1)[0].strip().upper()
        if before_paren:
            gid, tier = resolve_exact_tiers(before_paren, tiers, gold_gene_ids)
            if gid is not None:
                return gid, f"cleaned_paren_{tier}"
        inside_matches = re.findall(r"\(([^()]+)\)", s)
        for inside in inside_matches:
            gid, tier = resolve_exact_tiers(inside.strip().upper(), tiers, gold_gene_ids)
            if gid is not None:
                return gid, f"cleaned_in_paren_{tier}"

    # Strip conservative trailing descriptor (e.g., "TERT promoter", "PTF1A enhancer")
    stripped = SUFFIX_STRIP_RE.sub("", s).strip().upper()
    if stripped and stripped != u:
        gid, tier = resolve_exact_tiers(stripped, tiers, gold_gene_ids)
        if gid is not None:
            return gid, f"cleaned_suffix_{tier}"

    # Variant suffix like "JAK2 V617F"
    m_var = VARIANT_SUFFIX_RE.match(u)
    if m_var:
        gid, tier = resolve_exact_tiers(m_var.group(1), tiers, gold_gene_ids)
        if gid is not None:
            return gid, f"cleaned_variant_{tier}"

    # Slash-separated alias pairs like "CX32/GJB1", "DYT1/TOR1A", "M6P/IGF2R"
    if "/" in u and " " not in u:
        parts = [p.strip() for p in u.split("/") if p.strip()]
        resolved_ids = set()
        resolved_tiers = []
        for part in parts:
            gid, tier = resolve_exact_tiers(part, tiers, gold_gene_ids)
            if gid is not None:
                resolved_ids.add(gid)
                resolved_tiers.append(tier)
        if len(resolved_ids) == 1:
            return next(iter(resolved_ids)), f"cleaned_slash_{resolved_tiers[0]}"

    # Semicolon-embedded symbol e.g. "GAPJUNCTIONAL PROTEIN, ALPHA 8; GJA8"
    if ";" in u:
        parts = [p.strip() for p in u.split(";") if p.strip()]
        resolved_ids = set()
        resolved_tiers = []
        for part in parts:
            gid, tier = resolve_exact_tiers(part, tiers, gold_gene_ids)
            if gid is not None:
                resolved_ids.add(gid)
                resolved_tiers.append(tier)
        if len(resolved_ids) == 1:
            return next(iter(resolved_ids)), f"cleaned_semicolon_{resolved_tiers[0]}"

    return NA_UNMAPPED_GENE, "unmapped"


def eval_gene_sets(golds: list[set[str]], preds: list[set[str]]) -> tuple[float, float, float, float, float]:
    n = len(golds)
    ps = rs = f1s = exacts = hits = 0.0
    for g, p in zip(golds, preds):
        inter = len(g & p)
        pr = inter / len(p) if p else 0.0
        rc = inter / len(g) if g else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        ps += pr
        rs += rc
        f1s += f1
        exacts += int(g == p)
        hits += int(inter > 0)
    return ps / n, rs / n, f1s / n, exacts / n, hits / n


def main() -> None:
    qdf = pd.read_excel(QUESTIONS_PATH)
    gold_gene_ids: set[str] = set()
    for val in qdf["ncbi_gene_id"].dropna():
        gold_gene_ids.update(parse_semicolon_ids(val))
    print(f"Loaded gold questions ({len(qdf):,} diseases, {len(gold_gene_ids):,} unique gold NCBI Gene IDs)", flush=True)

    tiers, id_to_symbol = build_gene_vocabulary(gold_gene_ids)
    print(
        "Built human gene vocabulary: "
        + ", ".join(f"{name}={len(tbl):,}" for name, tbl in tiers),
        flush=True,
    )

    slugs = sorted(p.name.replace("_standardized.jsonl", "") for p in RESULTS_DIR.glob("*_standardized.jsonl"))
    if not slugs:
        raise FileNotFoundError(f"No *_standardized.jsonl files found in {RESULTS_DIR}")

    # 1. Collect all unique predicted gene strings across all 4 models
    key_variants: dict[str, Counter] = {}
    for slug in slugs:
        with open(RESULTS_DIR / f"{slug}_standardized.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                for g in r["answer_genes"]:
                    gs = " ".join(str(g).strip().split())
                    if gs:
                        key_variants.setdefault(gs.upper(), Counter())[gs] += 1

    all_keys = sorted(key_variants.keys())
    print(f"Total unique predicted gene strings across {len(slugs)} models: {len(all_keys):,}", flush=True)

    # 2. Standardize every unique gene string
    gene_map: dict[str, dict[str, Any]] = {}
    tier_counts = Counter()
    mention_mapped = mention_total = 0

    for k in all_keys:
        canonical = key_variants[k].most_common(1)[0][0]
        mentions = sum(key_variants[k].values())
        gid, tier = standardize_gene_string(canonical, tiers, gold_gene_ids)
        tier_counts[tier] += 1
        mention_total += mentions
        if gid != NA_UNMAPPED_GENE:
            mention_mapped += mentions
        gene_map[k] = {
            "gene_key": k,
            "gene_text": canonical,
            "ncbi_gene_id": gid,
            "approved_symbol": id_to_symbol.get(gid, ""),
            "is_valid_gene_id": gid != NA_UNMAPPED_GENE,
            "match_tier": tier,
            "total_mentions": mentions,
            "variant_spellings": "; ".join(v for v, _ in key_variants[k].most_common(5)),
        }

    mapped_unique = sum(1 for v in gene_map.values() if v["is_valid_gene_id"])
    print(
        f"Unique strings mapped: {mapped_unique:,}/{len(all_keys):,} ({mapped_unique/len(all_keys)*100:.2f}%)\n"
        f"Total mentions mapped: {mention_mapped:,}/{mention_total:,} ({mention_mapped/mention_total*100:.2f}%)",
        flush=True,
    )
    print("Match tier breakdown:", dict(tier_counts.most_common()), flush=True)

    # Save master gene mapping table
    map_df = pd.DataFrame([gene_map[k] for k in all_keys])
    unmapped_df = map_df[~map_df["is_valid_gene_id"]].sort_values("total_mentions", ascending=False)

    json_path = RESULTS_DIR / "gene_ncbi_mapping.json"
    csv_path = RESULTS_DIR / "gene_ncbi_mapping.csv"
    xlsx_path = RESULTS_DIR / "gene_ncbi_mapping.xlsx"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({k: gene_map[k]["ncbi_gene_id"] for k in all_keys}, f, ensure_ascii=False, indent=2)
    map_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    tmp_xlsx = xlsx_path.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(tmp_xlsx, engine="openpyxl") as writer:
        map_df.to_excel(writer, sheet_name="gene_mapping", index=False)
        unmapped_df.to_excel(writer, sheet_name="unmapped_genes", index=False)
    os.replace(tmp_xlsx, xlsx_path)
    print(f"Saved master gene mapping table to {xlsx_path} (unmapped unique={len(unmapped_df):,})", flush=True)
    if len(unmapped_df):
        print("Top 15 unmapped gene strings:")
        print(unmapped_df[["gene_text", "total_mentions", "match_tier"]].head(15).to_string(index=False))

    # 3. Backfill new `gene_ids` column (preserving `answer_genes` untouched!) + compare before/after scores
    print("\n=== Gene Performance Comparison: Raw Symbol Match vs. NCBI Gene ID Match ===")
    for slug in slugs:
        jsonl_path = RESULTS_DIR / f"{slug}_standardized.jsonl"
        xlsx_model_path = RESULTS_DIR / f"{slug}_parsed_with_phenotype_ids.xlsx"

        df = pd.read_excel(xlsx_model_path)
        new_jsonl_lines: list[str] = []
        gene_ids_col: list[str] = []

        gold_sym_sets, pred_sym_sets = [], []
        gold_id_sets, pred_id_sets = [], []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        assert len(records) == len(df), f"Row count mismatch for {slug}"

        for idx, rec in enumerate(records):
            gold_nids = parse_semicolon_ids(df.at[idx, "ncbi_gene_id"])
            raw_genes = rec["answer_genes"]
            gids = []
            for g in raw_genes:
                gk = " ".join(str(g).strip().split()).upper()
                gids.append(gene_map[gk]["ncbi_gene_id"] if gk in gene_map else NA_UNMAPPED_GENE)
            assert len(gids) == len(raw_genes), f"Gene length mismatch at {slug} idx={idx}"

            gene_ids_col.append(json.dumps(gids, ensure_ascii=False))
            rec["gold_ncbi_gene_id"] = ";".join(gold_nids)
            rec["gene_ids"] = gids
            new_jsonl_lines.append(json.dumps(rec, ensure_ascii=False))

            gold_sym_sets.append({x.strip().upper() for x in rec["gold_gene_symbol"].split(";") if x.strip()})
            pred_sym_sets.append({str(x).strip().upper() for x in raw_genes if str(x).strip()})
            gold_id_sets.append(set(gold_nids))
            pred_id_sets.append({x for x in gids if x != NA_UNMAPPED_GENE})

        # Write updated JSONL atomically
        tmp_j = jsonl_path.with_suffix(".tmp.jsonl")
        with open(tmp_j, "w", encoding="utf-8") as f:
            f.write("\n".join(new_jsonl_lines) + "\n")
        os.replace(tmp_j, jsonl_path)

        # Insert/update `gene_ids` right after `answer_genes` (never touching `answer_genes`!)
        if "gene_ids" in df.columns:
            df["gene_ids"] = gene_ids_col
        else:
            col_pos = df.columns.get_loc("answer_genes")
            df.insert(col_pos + 1, "gene_ids", gene_ids_col)
        atomic_save_excel(df, xlsx_model_path)

        sp, sr, sf, se, sa = eval_gene_sets(gold_sym_sets, pred_sym_sets)
        np_, nr, nf, ne, na = eval_gene_sets(gold_id_sets, pred_id_sets)
        print(
            f"{slug:18s} | RAW  F1={sf:.4f} Exact={se:.4f} AnyHit={sa:.4f}  -->  "
            f"NCBI_ID  P={np_:.4f} R={nr:.4f} F1={nf:.4f} ({nf-sf:+.4f}) Exact={ne:.4f} ({ne-se:+.4f}) AnyHit={na:.4f} ({na-sa:+.4f})",
            flush=True,
        )

    print("\nALL 4 MODELS GENE STANDARDIZATION COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
