"""Shared concurrent runner for rare-disease knowledge probing with token-level logprobs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from openai import OpenAI
import pandas as pd
from tqdm import tqdm

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
CONFIG_PATH = CODE_DIR / "LLM_config.json"
DEFAULT_INPUT_PATH = REPO_ROOT / "data" / "benchmarks" / "disease_to_phenotype_to_gene_with_questions.xlsx"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

SYSTEM_PROMPT = """Your task is to answer which phenotypes and genes are associated with a given disease.

Strict requirements:
1. Output exactly one JSON object and nothing else.
2. Output raw JSON as plain text, with no Markdown fencing and no surrounding backticks.
3. The JSON object must contain exactly two fields: "phenotypes" and "genes".
4. Both fields must be arrays of strings.
5. Put phenotype names in "phenotypes".
6. Put gene names in "genes", preferably using standard gene symbols.
7. Do not output the explanations, comments, numbering, or duplicate items.

Output format:
{
  "phenotypes": ["Phenotype A", "Phenotype B"],
  "genes": ["GENE1", "GENE2"]
}"""


def load_model_config(model_key: str, config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8-sig") as f:
        all_cfg = json.load(f)
    if model_key not in all_cfg:
        raise KeyError(f"Model key '{model_key}' not found in {config_path}. Available: {list(all_cfg.keys())}")
    cfg = dict(all_cfg[model_key])
    base_url = str(cfg["base_url"]).rstrip("/")
    if base_url.endswith("/chat/completions"):
        base_url = base_url[: -len("/chat/completions")]
    cfg["base_url"] = base_url
    cfg.setdefault("slug", re.sub(r"[^a-zA-Z0-9._-]+", "_", model_key).strip("_").lower())
    return cfg


def clean_json_text(text: str) -> str:
    text = str(text).strip().lstrip("\ufeff")
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    first_obj = text.find("{")
    last_obj = text.rfind("}")
    if first_obj != -1 and last_obj != -1 and last_obj > first_obj:
        text = text[first_obj : last_obj + 1]
    return text.strip()


def parse_and_validate_answer(raw_answer: str) -> tuple[list[str], list[str]]:
    cleaned = clean_json_text(raw_answer)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        # Handle responses where a model outputs a valid JSON object followed by extra text/object
        decoder = json.JSONDecoder()
        start = cleaned.find("{")
        if start == -1:
            raise
        obj, _ = decoder.raw_decode(cleaned, start)
    if not isinstance(obj, dict):
        raise ValueError("JSON root is not an object")
    if "phenotypes" not in obj or "genes" not in obj:
        raise ValueError("Missing required keys 'phenotypes' or 'genes'")
    phenotypes = obj["phenotypes"]
    genes = obj["genes"]
    if not isinstance(phenotypes, list) or not isinstance(genes, list):
        raise ValueError("'phenotypes' and 'genes' must be lists")
    phenotypes_clean = [str(x).strip() for x in phenotypes if str(x).strip()]
    genes_clean = [str(x).strip() for x in genes if str(x).strip()]
    return phenotypes_clean, genes_clean


def atomic_save_excel(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.xlsx")
    df.to_excel(tmp_path, index=False)
    os.replace(tmp_path, output_path)


def load_jsonl_checkpoint(df: pd.DataFrame, checkpoint_path: Path) -> int:
    if not checkpoint_path.exists():
        return 0
    restored = 0
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            idx = rec.get("idx")
            if idx is None or not (0 <= int(idx) < len(df)):
                continue
            idx = int(idx)
            if rec.get("ok"):
                df.at[idx, "answer"] = rec["answer"]
                df.at[idx, "token_info"] = rec["token_info"]
                df.at[idx, "answer_phenotypes"] = rec["answer_phenotypes"]
                df.at[idx, "answer_genes"] = rec["answer_genes"]
                df.at[idx, "error"] = pd.NA
                restored += 1
            elif pd.isna(df.at[idx, "answer"]):
                df.at[idx, "error"] = rec.get("error", "")
    return restored


def fetch_one(
    client: OpenAI,
    cfg: dict[str, Any],
    question: str,
    max_retries: int = 8,
    base_sleep: float = 2.0,
) -> tuple[str, list[list[Any]], list[str], list[str]]:
    extra_body = cfg.get("extra_body")
    temperature = cfg.get("temperature", 0.6)
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "model": cfg["model"],
                "temperature": temperature,
                "logprobs": True,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
            }
            if extra_body:
                kwargs["extra_body"] = extra_body

            response = client.chat.completions.create(**kwargs)
            choice = response.choices[0]
            raw_answer = choice.message.content or ""
            phenotypes, genes = parse_and_validate_answer(raw_answer)

            lp_obj = choice.logprobs
            if not lp_obj or not getattr(lp_obj, "content", None):
                raise ValueError("API response did not include token logprobs")

            token_info = [[item.token, float(item.logprob)] for item in lp_obj.content]
            return raw_answer, token_info, phenotypes, genes
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(base_sleep * (1.8 ** (attempt - 1)), 45.0))

    raise RuntimeError(f"Failed after {max_retries} attempts: {last_err}")


def is_row_done(row: pd.Series) -> bool:
    ans = row.get("answer")
    tok = row.get("token_info")
    return pd.notna(ans) and str(ans).strip() != "" and pd.notna(tok) and str(tok).strip() != ""


def run_pass(
    model_key: str,
    slug: str,
    client: OpenAI,
    cfg: dict[str, Any],
    df: pd.DataFrame,
    target_indices: list[int],
    workers: int,
    checkpoint_path: Path,
    output_raw_path: Path,
    save_every: int,
    pass_label: str,
) -> int:
    completed_since_save = 0
    error_count = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with open(checkpoint_path, "a", encoding="utf-8") as ckpt_f:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_idx = {
                executor.submit(fetch_one, client, cfg, str(df.at[idx, "question"])): idx
                for idx in target_indices
            }
            for future in tqdm(
                as_completed(future_to_idx),
                total=len(future_to_idx),
                desc=f"Probing {slug} ({pass_label})",
                mininterval=5.0,
            ):
                idx = future_to_idx[future]
                try:
                    raw_answer, token_info, phenotypes, genes = future.result()
                    tok_str = json.dumps(token_info, ensure_ascii=False)
                    phen_str = json.dumps(phenotypes, ensure_ascii=False)
                    gene_str = json.dumps(genes, ensure_ascii=False)

                    df.at[idx, "answer"] = raw_answer
                    df.at[idx, "token_info"] = tok_str
                    df.at[idx, "answer_phenotypes"] = phen_str
                    df.at[idx, "answer_genes"] = gene_str
                    df.at[idx, "error"] = pd.NA

                    ckpt_f.write(
                        json.dumps(
                            {
                                "idx": idx,
                                "ok": True,
                                "answer": raw_answer,
                                "token_info": tok_str,
                                "answer_phenotypes": phen_str,
                                "answer_genes": gene_str,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    ckpt_f.flush()
                except Exception as exc:
                    error_count += 1
                    err_str = str(exc)
                    df.at[idx, "error"] = err_str
                    ckpt_f.write(json.dumps({"idx": idx, "ok": False, "error": err_str}, ensure_ascii=False) + "\n")
                    ckpt_f.flush()

                completed_since_save += 1
                if completed_since_save >= save_every:
                    atomic_save_excel(df, output_raw_path)
                    completed_since_save = 0

    return error_count


def run_knowledge_probing(
    model_key: str,
    input_path: Path = DEFAULT_INPUT_PATH,
    output_raw_path: Path | None = None,
    output_parsed_path: Path | None = None,
    max_workers: int | None = None,
    save_every: int = 500,
    limit: int | None = None,
    retry_passes: int = 2,
) -> None:
    cfg = load_model_config(model_key)
    slug = cfg["slug"]
    workers = max_workers or int(cfg.get("max_concurrency", 4))

    if output_raw_path is None:
        output_raw_path = RESULTS_DIR / f"{slug}_raw.xlsx"
    if output_parsed_path is None:
        output_parsed_path = RESULTS_DIR / f"{slug}_parsed.xlsx"
    checkpoint_path = output_raw_path.with_name(f"{slug}_checkpoint.jsonl")

    if output_raw_path.exists():
        df = pd.read_excel(output_raw_path)
        print(f"[{model_key}] Loaded existing workbook {output_raw_path} ({len(df)} rows)", flush=True)
    else:
        df = pd.read_excel(input_path)
        print(f"[{model_key}] Starting from {input_path} ({len(df)} rows)", flush=True)

    for col in ("answer", "token_info", "error", "answer_phenotypes", "answer_genes"):
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = df[col].astype("object")

    restored = load_jsonl_checkpoint(df, checkpoint_path)
    if restored:
        print(f"[{model_key}] Restored {restored} completed rows from {checkpoint_path}", flush=True)

    max_row = min(limit, len(df)) if limit is not None else len(df)
    target_indices = [
        idx
        for idx in range(max_row)
        if pd.notna(df.at[idx, "question"]) and str(df.at[idx, "question"]).strip() != "" and not is_row_done(df.iloc[idx])
    ]

    print(
        f"[{model_key}] model={cfg['model']} | temp={cfg.get('temperature')} | "
        f"extra_body={cfg.get('extra_body')} | workers={workers} | pending={len(target_indices)}/{max_row}",
        flush=True,
    )

    if target_indices:
        client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=120.0)
        try:
            err_cnt = run_pass(
                model_key, slug, client, cfg, df, target_indices, workers, checkpoint_path, output_raw_path, save_every, "pass1"
            )
            atomic_save_excel(df, output_raw_path)
            print(f"[{model_key}] Pass 1 finished (errors={err_cnt})", flush=True)

            # Automatic retry passes for transient failures
            for rp in range(1, retry_passes + 1):
                remaining = [
                    idx
                    for idx in range(max_row)
                    if pd.notna(df.at[idx, "question"])
                    and str(df.at[idx, "question"]).strip() != ""
                    and not is_row_done(df.iloc[idx])
                ]
                if not remaining:
                    break
                print(f"[{model_key}] Sleeping 15s before retry pass {rp} for {len(remaining)} rows...", flush=True)
                time.sleep(15)
                err_cnt = run_pass(
                    model_key,
                    slug,
                    client,
                    cfg,
                    df,
                    remaining,
                    max(1, workers // 2),
                    checkpoint_path,
                    output_raw_path,
                    save_every,
                    f"retry{rp}",
                )
                atomic_save_excel(df, output_raw_path)
                print(f"[{model_key}] Retry pass {rp} finished (errors={err_cnt})", flush=True)
        except KeyboardInterrupt:
            print(f"\n[{model_key}] Interrupted by user. Saving checkpoint...", flush=True)
            atomic_save_excel(df, output_raw_path)
            raise

    done_total = sum(is_row_done(df.iloc[i]) for i in range(max_row))
    # Save lightweight Excel files without giant token_info (full token_info stays in *_checkpoint.jsonl)
    excel_df = df.drop(columns=["token_info"], errors="ignore")
    atomic_save_excel(excel_df, output_raw_path)
    atomic_save_excel(excel_df, output_parsed_path)
    print(f"[{model_key}] DONE! Completed {done_total}/{max_row} rows.", flush=True)
    print(f"[{model_key}] Checkpoint (with full token_info): {checkpoint_path}", flush=True)
    print(f"[{model_key}] Parsed (no token_info): {output_parsed_path}", flush=True)


def cli_main(model_key: str) -> None:
    parser = argparse.ArgumentParser(description=f"Run rare-disease knowledge probing for {model_key}")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="Path to questions Excel file")
    parser.add_argument("--output-raw", type=Path, default=None, help="Override raw output Excel path")
    parser.add_argument("--output-parsed", type=Path, default=None, help="Override parsed output Excel path")
    parser.add_argument("--workers", type=int, default=None, help="Override max_concurrency from LLM_config.json")
    parser.add_argument("--save-every", type=int, default=500, help="Excel checkpoint interval (rows; JSONL saves every row)")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows (for smoke testing)")
    args = parser.parse_args()

    run_knowledge_probing(
        model_key=model_key,
        input_path=args.input,
        output_raw_path=args.output_raw,
        output_parsed_path=args.output_parsed,
        max_workers=args.workers,
        save_every=args.save_every,
        limit=args.limit,
    )
