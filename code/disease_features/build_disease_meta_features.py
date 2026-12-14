"""Build comprehensive authoritative meta-feature table for all 7,559 unique active MONDO rare diseases.

Integrates 6 official biomedical sources (zero LLM cost):
  1. HPO DAG (`hp260623.json`): annotation depth, IC specificity, organ systems.
  2. HPO Annotations (`phenotype.hpoa`): curated PMIDs, earliest/latest curation year, inheritance mode.
  3. NCBI MedGen (`MedGenIDMappings.txt.gz` + `medgen_pubmed_lnk.txt.gz`): disease-level PubMed counts,
     recent 5-year PubMed count/ratio, earliest/latest PMIDs -> exact publication years via NCBI esummary.
  4. NCBI `gene2pubmed.gz`: causal-gene PubMed counts & recent 5-year activity.
  5. Orphanet Epidemiology (`en_product9_prev.xml`): official rare-disease prevalence class.
  6. MONDO (`MONDO_terms.csv`) & Nomenclature: cross-refs, synonym counts, numbered-subtype structure.

Outputs:
  - `code/disease_features/disease_meta_features.xlsx`
  - `code/disease_features/disease_meta_features.csv`
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict, deque
import gzip
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
REPO_ROOT = CODE_DIR.parent
BENCHMARKS_DIR = REPO_ROOT / "data" / "benchmarks"
RAW_DIR = SCRIPT_DIR / "raw_sources"

QUESTIONS_PATH = BENCHMARKS_DIR / "disease_to_phenotype_to_gene_with_questions.xlsx"
HPO_JSON_PATH = CODE_DIR / "HPO_standardlization_tools" / "resources" / "hpo" / "hp260623.json"
MONDO_CSV_PATH = CODE_DIR / "diagnosis" / "MONDO_terms.csv"
HPOA_PATH = RAW_DIR / "phenotype.hpoa"
ORPHA_PREV_XML = RAW_DIR / "en_product9_prev.xml"
GENE2PUBMED_GZ = RAW_DIR / "gene2pubmed.gz"
MEDGEN_MAP_GZ = RAW_DIR / "MedGenIDMappings.txt.gz"
MEDGEN_PUBMED_GZ = RAW_DIR / "medgen_pubmed_lnk.txt.gz"
PMID_YEAR_CACHE = RAW_DIR / "pmid_year_cache.json"

# Approximate PMID boundary for 2021-01-01 (calibrated via NCBI; refined dynamically below)
PMID_2021_CUTOFF = 33400000

PREVALENCE_ORDER = {
    "<1 / 1 000 000": 1,
    "1-9 / 1 000 000": 2,
    "1-9 / 100 000": 3,
    "1-5 / 10 000": 4,
    ">1 / 1 000": 5,
}

INHERITANCE_MAP = {
    "HP:0000006": "Autosomal dominant",
    "HP:0000007": "Autosomal recessive",
    "HP:0001417": "X-linked",
    "HP:0001419": "X-linked",
    "HP:0001423": "X-linked",
    "HP:0001427": "Mitochondrial",
    "HP:0001450": "Y-linked",
    "HP:0001426": "Multifactorial/Digenic",
    "HP:0010984": "Multifactorial/Digenic",
    "HP:0001428": "Somatic",
    "HP:0003745": "Sporadic",
}

SUBTYPE_ARABIC_RE = re.compile(
    r"(?:\btype\s+|\bsubtype\s+|\bgroup\s+|,\s*|\s+)(\d{1,3})([A-Za-z]?)(?:$|\s*,|\s*\()",
    flags=re.IGNORECASE,
)
SUBTYPE_ROMAN_RE = re.compile(
    r"(?:\btype\s+|,\s*|\s+)(I{1,3}|IV|V|VI{0,3}|IX|X|XI{0,3}|XIV|XV)([A-Za-z]?)(?:$|\s*,|\s*\()"
)
ROMAN_VALUES = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8,
    "IX": 9, "X": 10, "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15,
}


def norm_xref(val: Any) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip().upper()
    return re.sub(r"^ORPHANET:", "ORPHA:", s)


def parse_semicolon(val: Any) -> list[str]:
    if pd.isna(val):
        return []
    out = []
    for x in str(val).split(";"):
        s = x.strip()
        if s.endswith(".0") and s[:-2].isdigit():
            s = s[:-2]
        if s:
            out.append(s)
    return out


def parse_subtype_info(disease_name: str) -> tuple[int, float]:
    """Detect numbered genetic subtypes (e.g., 'Spastic paraplegia 90A', 'Type 2', 'type IV')."""
    name = str(disease_name).strip()
    m = SUBTYPE_ARABIC_RE.search(name)
    if m:
        num = int(m.group(1))
        # Exclude chromosome/gene-like numbers > 500 or years (1900-2026)
        if 1 <= num <= 400:
            return 1, float(num)
    m2 = SUBTYPE_ROMAN_RE.search(name)
    if m2:
        val = ROMAN_VALUES.get(m2.group(1))
        if val is not None:
            return 1, float(val)
    return 0, math.nan


def load_hpo_dag() -> tuple[dict[str, int], dict[str, set[str]], dict[str, str]]:
    """Compute shortest-path depth from HP:0000118 and top-level organ-system membership."""
    payload = json.loads(HPO_JSON_PATH.read_text(encoding="utf-8-sig"))
    g = payload["graphs"][0]

    def norm_uri(u: str) -> str:
        return str(u).rsplit("/", 1)[-1].replace("HP_", "HP:", 1)

    names: dict[str, str] = {}
    children: dict[str, list[str]] = defaultdict(list)
    parents: dict[str, list[str]] = defaultdict(list)

    for node in g.get("nodes", []):
        nid = norm_uri(node["id"])
        names[nid] = str(node.get("lbl") or nid)
    for edge in g.get("edges", []):
        if edge.get("pred") == "is_a":
            sub = norm_uri(edge["sub"])
            obj = norm_uri(edge["obj"])
            children[obj].append(sub)
            parents[sub].append(obj)

    root = "HP:0000118"
    depth: dict[str, int] = {root: 0}
    q = deque([root])
    while q:
        cur = q.popleft()
        for ch in children.get(cur, ()):
            if ch not in depth:
                depth[ch] = depth[cur] + 1
                q.append(ch)

    # Top-level organ systems are direct children of HP:0000118
    top_systems = set(children.get(root, ()))
    term_to_systems: dict[str, set[str]] = defaultdict(set)
    for sys_id in top_systems:
        sys_name = names.get(sys_id, sys_id)
        q2 = deque([sys_id])
        seen = {sys_id}
        while q2:
            cur = q2.popleft()
            term_to_systems[cur].add(sys_name)
            for ch in children.get(cur, ()):
                if ch not in seen:
                    seen.add(ch)
                    q2.append(ch)

    print(f"HPO DAG loaded: {len(depth):,} phenotypic terms, {len(top_systems)} organ systems", flush=True)
    return depth, term_to_systems, names


def load_mondo_info() -> tuple[dict[str, str], dict[str, int], dict[str, set[str]], dict[str, set[str]]]:
    """Map OMIM/ORPHA -> MONDO_id, MONDO synonym count, OMIM<->ORPHA links."""
    df = pd.read_csv(MONDO_CSV_PATH, dtype=str)
    xref_to_mondo: dict[str, str] = {}
    mondo_syn_count: dict[str, int] = {}
    omim_to_orpha: dict[str, set[str]] = defaultdict(set)
    orpha_to_omim: dict[str, set[str]] = defaultdict(set)

    for _, row in df.iterrows():
        mid = str(row.get("MONDO_id", "")).strip()
        if not mid:
            continue
        syns_raw = row.get("synonym")
        if pd.notna(syns_raw) and str(syns_raw).strip() not in ("", "[]"):
            try:
                mondo_syn_count[mid] = len(ast.literal_eval(str(syns_raw)))
            except Exception:
                mondo_syn_count[mid] = 0
        else:
            mondo_syn_count[mid] = 0

        xrefs = row.get("xref")
        if pd.isna(xrefs):
            continue
        tokens = [norm_xref(t) for t in re.findall(r"(?:OMIM|ORPHA|Orphanet):\d+", str(xrefs), flags=re.I)]
        omims = [t for t in tokens if t.startswith("OMIM:")]
        orphas = [t for t in tokens if t.startswith("ORPHA:")]
        for t in tokens:
            xref_to_mondo.setdefault(t, mid)
        for om in omims:
            for orp in orphas:
                omim_to_orpha[om].add(orp)
                orpha_to_omim[orp].add(om)

    return xref_to_mondo, mondo_syn_count, omim_to_orpha, orpha_to_omim


def load_hpoa_features() -> dict[str, dict[str, Any]]:
    """Parse phenotype.hpoa for curated PMIDs, biocuration years, and inheritance modes."""
    pmids_by_dis: dict[str, set[int]] = defaultdict(set)
    years_by_dis: dict[str, list[int]] = defaultdict(list)
    inh_by_dis: dict[str, set[str]] = defaultdict(set)
    date_re = re.compile(r"\[(\d{4})-\d{2}-\d{2}\]")

    with open(HPOA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or line.startswith("database_id"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 12:
                continue
            did = norm_xref(parts[0])
            hpo_id = parts[3].strip()
            ref = parts[4].strip()
            aspect = parts[10].strip()
            biocur = parts[11].strip()

            for pm in re.findall(r"PMID:(\d+)", ref):
                pmids_by_dis[did].add(int(pm))
            for yr in date_re.findall(biocur):
                y = int(yr)
                if 1990 <= y <= 2027:
                    years_by_dis[did].append(y)
            if aspect == "I" and hpo_id in INHERITANCE_MAP:
                inh_by_dis[did].add(INHERITANCE_MAP[hpo_id])

    out: dict[str, dict[str, Any]] = {}
    all_dids = set(pmids_by_dis) | set(years_by_dis) | set(inh_by_dis)
    for did in all_dids:
        yrs = years_by_dis.get(did, [])
        inhs = sorted(inh_by_dis.get(did, set()))
        if not inhs:
            inh_label = "Unspecified"
        elif len(inhs) == 1:
            inh_label = inhs[0]
        else:
            inh_label = "Multiple/Mixed"
        out[did] = {
            "hpo_curated_pmids": pmids_by_dis.get(did, set()),
            "hpo_first_curation_year": min(yrs) if yrs else math.nan,
            "hpo_latest_curation_year": max(yrs) if yrs else math.nan,
            "mode_of_inheritance": inh_label,
        }
    print(f"HPOA parsed: {len(out):,} diseases with curation/PMID/inheritance metadata", flush=True)
    return out


def load_orphanet_prevalence() -> dict[str, tuple[str, int]]:
    """Parse en_product9_prev.xml -> ORPHA:xxxx -> (best_prevalence_class, rank 1..5)."""
    tree = ET.parse(ORPHA_PREV_XML)
    root = tree.getroot()
    prev_map: dict[str, tuple[str, int]] = {}

    for disorder in root.iter("Disorder"):
        oc = disorder.find("OrphaCode")
        if oc is None or not oc.text:
            continue
        orpha_id = f"ORPHA:{oc.text.strip()}"
        candidates: list[tuple[int, int, str]] = []  # (priority_geo, rank, label)
        for prev in disorder.iter("Prevalence"):
            ptype_el = prev.find("./PrevalenceType/Name")
            pclass_el = prev.find("./PrevalenceClass/Name")
            geo_el = prev.find("./PrevalenceGeographic/Name")
            if pclass_el is None or not pclass_el.text:
                continue
            pclass = pclass_el.text.strip()
            if pclass not in PREVALENCE_ORDER:
                continue
            rank = PREVALENCE_ORDER[pclass]
            ptype = ptype_el.text.strip() if (ptype_el is not None and ptype_el.text) else ""
            geo = geo_el.text.strip() if (geo_el is not None and geo_el.text) else ""
            # Prefer Worldwide Point prevalence > Europe > others
            prio = 0
            if "Worldwide" in geo:
                prio += 4
            elif "Europe" in geo:
                prio += 2
            if "Point prevalence" in ptype:
                prio += 2
            candidates.append((prio, rank, pclass))
        if candidates:
            candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
            _, best_rank, best_label = candidates[0]
            prev_map[orpha_id] = (best_label, best_rank)

    print(f"Orphanet prevalence parsed: {len(prev_map):,} ORPHA disorders with ordinal prevalence class", flush=True)
    return prev_map


def load_medgen_pubmed(target_omims: set[str], target_orphas: set[str]) -> dict[str, set[int]]:
    """Map OMIM/ORPHA -> MedGen CUI -> all linked PubMed PMIDs."""
    id_to_cuis: dict[str, set[str]] = defaultdict(set)
    cui_needed: set[str] = set()

    with gzip.open(MEDGEN_MAP_GZ, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("|")
            if len(parts) < 4:
                continue
            cui, _, src_id, src = parts[0].strip(), parts[1], parts[2].strip(), parts[3].strip()
            key = ""
            if src == "OMIM":
                digits = src_id.replace("OMIM:", "").strip()
                cand = f"OMIM:{digits}"
                if cand in target_omims:
                    key = cand
            elif src in ("ORDO", "Orphanet"):
                digits = re.sub(r"^(?:ORPHA|Orphanet|ORDO)[:_]", "", src_id, flags=re.I).strip()
                cand = f"ORPHA:{digits}"
                if cand in target_orphas:
                    key = cand
            if key:
                id_to_cuis[key].add(cui)
                cui_needed.add(cui)

    print(f"MedGen CUI mapping: {len(id_to_cuis):,} target OMIM/ORPHA IDs -> {len(cui_needed):,} unique CUIs", flush=True)

    cui_to_pmids: dict[str, set[int]] = defaultdict(set)
    with gzip.open(MEDGEN_PUBMED_GZ, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("|")
            if len(parts) < 4:
                continue
            cui = parts[1].strip()
            if cui in cui_needed:
                pmid_s = parts[3].strip()
                if pmid_s.isdigit():
                    cui_to_pmids[cui].add(int(pmid_s))

    id_to_pmids: dict[str, set[int]] = {}
    for key, cuis in id_to_cuis.items():
        pmids: set[int] = set()
        for c in cuis:
            pmids |= cui_to_pmids.get(c, set())
        if pmids:
            id_to_pmids[key] = pmids

    print(f"MedGen PubMed linked: {len(id_to_pmids):,} target IDs have >=1 MedGen PMID", flush=True)
    return id_to_pmids


def load_gene2pubmed(target_gene_ids: set[str]) -> dict[str, tuple[int, int]]:
    """Scan NCBI gene2pubmed.gz (tax_id=9606) for target causal genes -> (total_pubs, recent_5y_pubs)."""
    total_cnt: dict[str, int] = defaultdict(int)
    recent_cnt: dict[str, int] = defaultdict(int)

    with gzip.open(GENE2PUBMED_GZ, "rt", encoding="utf-8", errors="ignore") as f:
        f.readline()  # header
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[0] != "9606":
                continue
            gid = parts[1]
            if gid in target_gene_ids:
                total_cnt[gid] += 1
                pmid_s = parts[2]
                if pmid_s.isdigit() and int(pmid_s) >= PMID_2021_CUTOFF:
                    recent_cnt[gid] += 1

    out = {gid: (total_cnt[gid], recent_cnt[gid]) for gid in total_cnt}
    print(f"gene2pubmed parsed: {len(out):,}/{len(target_gene_ids):,} gold causal genes matched", flush=True)
    return out


def fetch_exact_pmid_years(pmids: set[int]) -> dict[int, int]:
    """Fetch exact publication years for unique min/max PMIDs in batches of 400 via NCBI esummary."""
    cached: dict[str, int] = {}
    if PMID_YEAR_CACHE.exists():
        cached = json.loads(PMID_YEAR_CACHE.read_text(encoding="utf-8"))

    missing = sorted(p for p in pmids if str(p) not in cached)
    print(f"PMID publication years: {len(pmids) - len(missing):,} cached, {len(missing):,} to fetch via NCBI esummary", flush=True)

    batch_size = 350
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        id_str = ",".join(str(p) for p in batch)
        data = urllib.parse.urlencode({"db": "pubmed", "id": id_str, "retmode": "json"}).encode("utf-8")
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, data=data, headers={"User-Agent": "RareScopeDB/1.0"}, method="POST")
                with urllib.request.urlopen(req, timeout=45) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                result = res.get("result", {})
                for p in batch:
                    item = result.get(str(p))
                    if isinstance(item, dict):
                        pubdate = str(item.get("pubdate", "")) + " " + str(item.get("sortpubdate", ""))
                        m = re.search(r"(18\d{2}|19\d{2}|20\d{2})", pubdate)
                        if m:
                            cached[str(p)] = int(m.group(1))
                break
            except Exception as e:
                if attempt == 3:
                    print(f"  [WARN] esummary batch {start} failed: {e}", flush=True)
                time.sleep(1.5 * (attempt + 1))
        time.sleep(0.38)  # Respect NCBI 3 req/s guideline

    PMID_YEAR_CACHE.write_text(json.dumps(cached), encoding="utf-8")
    return {int(k): int(v) for k, v in cached.items()}


def main() -> None:
    qdf = pd.read_excel(QUESTIONS_PATH)
    print(f"Loaded {len(qdf):,} rare diseases from {QUESTIONS_PATH.name}", flush=True)

    hpo_depth, hpo_term_systems, _ = load_hpo_dag()
    xref_to_mondo, mondo_syn_count, omim_to_orpha, orpha_to_omim = load_mondo_info()
    hpoa_map = load_hpoa_features()
    orpha_prev_map = load_orphanet_prevalence()

    # Compute HPO IC across all 7,559 unique active MONDO diseases
    term_doc_freq = Counter()
    gold_hpo_lists = []
    gold_gene_lists = []
    all_target_omims: set[str] = set()
    all_target_orphas: set[str] = set()
    all_target_genes: set[str] = set()

    for _, row in qdf.iterrows():
        did = norm_xref(row["disease_id"])
        if did.startswith("OMIM:"):
            all_target_omims.add(did)
            all_target_orphas |= omim_to_orpha.get(did, set())
        elif did.startswith("ORPHA:"):
            all_target_orphas.add(did)
            all_target_omims |= orpha_to_omim.get(did, set())

        hpos = parse_semicolon(row["hpo_id"])
        genes = parse_semicolon(row["ncbi_gene_id"])
        gold_hpo_lists.append(hpos)
        gold_gene_lists.append(genes)
        all_target_genes.update(genes)
        for h in set(hpos):
            term_doc_freq[h] += 1

    n_total = len(qdf)
    hpo_ic = {h: -math.log2(cnt / n_total) for h, cnt in term_doc_freq.items()}

    medgen_pmids = load_medgen_pubmed(all_target_omims, all_target_orphas)
    gene_pubs = load_gene2pubmed(all_target_genes)

    # First pass: gather per-disease PMID union (MedGen + HPO curated PMIDs) and min/max PMIDs
    per_row_pmids: list[set[int]] = []
    per_row_medgen_n: list[int] = []
    per_row_hpoa_n: list[int] = []
    min_max_pmids_to_lookup: set[int] = set()

    for _, row in qdf.iterrows():
        did = norm_xref(row["disease_id"])
        # MedGen PMIDs from direct ID + MONDO cross-linked OMIM/ORPHA IDs
        mg_set = set(medgen_pmids.get(did, set()))
        if not mg_set:
            linked = omim_to_orpha.get(did, set()) if did.startswith("OMIM:") else orpha_to_omim.get(did, set())
            for lid in linked:
                mg_set |= medgen_pmids.get(lid, set())

        hpoa_rec = hpoa_map.get(did, {})
        hpoa_set = set(hpoa_rec.get("hpo_curated_pmids", set()))
        union_set = mg_set | hpoa_set

        per_row_pmids.append(union_set)
        per_row_medgen_n.append(len(mg_set))
        per_row_hpoa_n.append(len(hpoa_set))
        if union_set:
            min_max_pmids_to_lookup.add(min(union_set))
            min_max_pmids_to_lookup.add(max(union_set))

    pmid_to_year = fetch_exact_pmid_years(min_max_pmids_to_lookup)

    # Second pass: assemble final clean feature rows
    out_rows = []
    for idx, row in qdf.iterrows():
        did = norm_xref(row["disease_id"])
        dname = str(row["disease_name"]).strip()
        registry = "OMIM" if did.startswith("OMIM:") else ("ORPHA" if did.startswith("ORPHA:") else "OTHER")
        omim_num = int(did.split(":")[1]) if registry == "OMIM" and did.split(":")[1].isdigit() else math.nan

        mondo_id = (
            str(row["MONDO_id"]).strip()
            if "MONDO_id" in qdf.columns and pd.notna(row["MONDO_id"]) and str(row["MONDO_id"]).strip()
            else xref_to_mondo.get(did, "")
        )
        syn_cnt = mondo_syn_count.get(mondo_id, math.nan) if mondo_id else math.nan

        is_sub, sub_num = parse_subtype_info(dname)
        name_words = len(re.findall(r"[A-Za-z0-9]+", dname))

        # HPO depth, IC, organ systems
        hpos = gold_hpo_lists[idx]
        depths = [hpo_depth[h] for h in hpos if h in hpo_depth]
        ics = [hpo_ic[h] for h in hpos if h in hpo_ic]
        sys_counts = Counter()
        for h in hpos:
            for sname in hpo_term_systems.get(h, ()):
                sys_counts[sname] += 1
        primary_sys = sys_counts.most_common(1)[0][0] if sys_counts else "Unclassified"

        # HPOA curation & inheritance
        hpoa_rec = hpoa_map.get(did, {})
        inh_mode = hpoa_rec.get("mode_of_inheritance", "Unspecified")
        hpo_first_yr = hpoa_rec.get("hpo_first_curation_year", math.nan)
        hpo_latest_yr = hpoa_rec.get("hpo_latest_curation_year", math.nan)

        # Literature counts & exact earliest/latest publication years
        union_pmids = per_row_pmids[idx]
        dis_pub_total = len(union_pmids)
        dis_pub_recent = sum(1 for p in union_pmids if p >= PMID_2021_CUTOFF)
        dis_recent_ratio = (dis_pub_recent / dis_pub_total) if dis_pub_total > 0 else math.nan
        first_yr = pmid_to_year.get(min(union_pmids), math.nan) if union_pmids else math.nan
        latest_yr = pmid_to_year.get(max(union_pmids), math.nan) if union_pmids else math.nan

        # Causal gene literature counts (sum & max across associated genes)
        genes = gold_gene_lists[idx]
        g_tots = [gene_pubs.get(g, (0, 0))[0] for g in genes]
        g_recs = [gene_pubs.get(g, (0, 0))[1] for g in genes]
        gene_pub_sum = int(sum(g_tots))
        gene_pub_max = int(max(g_tots)) if g_tots else 0
        gene_pub_recent_sum = int(sum(g_recs))
        gene_recent_ratio = (gene_pub_recent_sum / gene_pub_sum) if gene_pub_sum > 0 else math.nan

        # Orphanet prevalence (direct ORPHA or cross-linked via MONDO)
        prev_label = "Unknown"
        prev_rank = math.nan
        if did in orpha_prev_map:
            prev_label, prev_rank = orpha_prev_map[did]
        elif did.startswith("OMIM:"):
            linked_prevs = [orpha_prev_map[orp] for orp in omim_to_orpha.get(did, set()) if orp in orpha_prev_map]
            if linked_prevs:
                linked_prevs.sort(key=lambda t: t[1], reverse=True)
                prev_label, prev_rank = linked_prevs[0]

        out_rows.append(
            {
                "disease_id": did,
                "disease_name": dname,
                "MONDO_id": mondo_id,
                "source_registry": registry,
                "omim_numeric_id": omim_num,
                "gold_phenotype_count": len(hpos),
                "gold_gene_count": len(genes),
                "mean_hpo_depth": float(np.mean(depths)) if depths else math.nan,
                "max_hpo_depth": int(max(depths)) if depths else math.nan,
                "mean_hpo_ic": float(np.mean(ics)) if ics else math.nan,
                "max_hpo_ic": float(max(ics)) if ics else math.nan,
                "n_organ_systems": len(sys_counts),
                "primary_organ_system": primary_sys,
                "mode_of_inheritance": inh_mode,
                "is_numbered_subtype": is_sub,
                "subtype_number": sub_num,
                "name_word_count": name_words,
                "name_char_length": len(dname),
                "mondo_synonym_count": syn_cnt,
                "medgen_pubmed_count": per_row_medgen_n[idx],
                "hpo_curated_pmid_count": per_row_hpoa_n[idx],
                "disease_pubmed_count": dis_pub_total,
                "disease_pubmed_recent_5y": dis_pub_recent,
                "disease_recent_5y_ratio": dis_recent_ratio,
                "disease_first_pub_year": first_yr,
                "disease_latest_pub_year": latest_yr,
                "disease_age_years": (2026 - first_yr) if not math.isnan(first_yr) else math.nan,
                "hpo_first_curation_year": hpo_first_yr,
                "hpo_latest_curation_year": hpo_latest_yr,
                "gene_pubmed_count_sum": gene_pub_sum,
                "gene_pubmed_count_max": gene_pub_max,
                "gene_pubmed_recent_5y": gene_pub_recent_sum,
                "gene_recent_5y_ratio": gene_recent_ratio,
                "orphanet_prevalence_class": prev_label,
                "orphanet_prevalence_rank": prev_rank,
            }
        )

    out_df = pd.DataFrame(out_rows)
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = BENCHMARKS_DIR / "disease_meta_features.csv"
    xlsx_path = SCRIPT_DIR / "disease_meta_features.xlsx"
    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    tmp_x = xlsx_path.with_suffix(".tmp.xlsx")
    out_df.to_excel(tmp_x, index=False)
    os.replace(tmp_x, xlsx_path)

    n_out = len(out_df)
    print(f"\n=== Disease Meta-Feature Coverage Summary (N={n_out:,}) ===")
    print(f"  HPO depth / IC / organ systems : {out_df['mean_hpo_depth'].notna().sum():,}/{n_out:,} ({out_df['mean_hpo_depth'].notna().mean()*100:.1f}%)")
    print(f"  Disease PubMed >= 1            : {(out_df['disease_pubmed_count'] > 0).sum():,}/{n_out:,} ({(out_df['disease_pubmed_count'] > 0).mean()*100:.1f}%)")
    print(f"  Disease first pub year         : {out_df['disease_first_pub_year'].notna().sum():,}/{n_out:,} ({out_df['disease_first_pub_year'].notna().mean()*100:.1f}%)")
    print(f"  HPO curation year              : {out_df['hpo_first_curation_year'].notna().sum():,}/{n_out:,} ({out_df['hpo_first_curation_year'].notna().mean()*100:.1f}%)")
    print(f"  Causal gene PubMed >= 1        : {(out_df['gene_pubmed_count_sum'] > 0).sum():,}/{n_out:,} ({(out_df['gene_pubmed_count_sum'] > 0).mean()*100:.1f}%)")
    print(f"  Orphanet prevalence class      : {out_df['orphanet_prevalence_rank'].notna().sum():,}/{n_out:,} ({out_df['orphanet_prevalence_rank'].notna().mean()*100:.1f}%)")
    print(f"  Numbered subtypes flagged      : {(out_df['is_numbered_subtype'] == 1).sum():,}/{n_out:,} ({(out_df['is_numbered_subtype'] == 1).mean()*100:.1f}%)")
    print(f"  MONDO synonym count            : {out_df['mondo_synonym_count'].notna().sum():,}/{n_out:,} ({out_df['mondo_synonym_count'].notna().mean()*100:.1f}%)")
    print(f"Saved: {xlsx_path}")


if __name__ == "__main__":
    main()
