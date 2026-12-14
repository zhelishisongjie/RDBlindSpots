"""Shared concurrent runner for downstream rare-disease diagnosis evaluation."""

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

DIAGNOSIS_DIR = Path(__file__).resolve().parent
CODE_DIR = DIAGNOSIS_DIR.parent
REPO_ROOT = CODE_DIR.parent
CONFIG_PATH = CODE_DIR / "LLM_config.json"
QUESTIONS_DIR = REPO_ROOT / "data" / "benchmarks"
RESULTS_ROOT = DIAGNOSIS_DIR / "Results"

DEFAULT_DATASETS = {
    "FGDD": QUESTIONS_DIR / "FGDD_questions.xlsx",
    "RareBench": QUESTIONS_DIR / "RareBench_questions.xlsx",
    "PhenopacketStore": QUESTIONS_DIR / "PhenopacketStore_questions.xlsx",
    "SHEPHERD_MyGene2": QUESTIONS_DIR / "SHEPHERD_MyGene2_questions.xlsx",
}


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


def clean_diagnosis_prompt(prompt: str) -> str:
    """Remove leftover preliminary-triage rules or phenotype-primary rule #3 and keep numbering sequential."""
    text = str(prompt).replace("\r\n", "\n")
    text = re.sub(
        r"\n4\. Use the preliminary triage assessment as supplementary context only\.\n"
        r"5\. The preliminary triage assessment may be imperfect and should not override phenotype-diagnosis consistency\.",
        "",
        text,
    )
    text = text.replace(
        "\n6. Do not include explanations, comments, or probabilities.\n7. Return valid JSON only.",
        "\n4. Do not include explanations, comments, or probabilities.\n5. Return valid JSON only.",
    )
    text = text.replace(
        "\n3. Rank diagnoses primarily according to the patient's phenotype information.\n"
        "4. Do not include explanations, comments, or probabilities.\n"
        "5. Return valid JSON only.",
        "\n3. Do not include explanations, comments, or probabilities.\n"
        "4. Return valid JSON only.",
    )
    return text


def clean_json_text(text: str) -> str:
    text = str(text).strip().lstrip("\ufeff")
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    first_obj = text.find("{")
    last_obj = text.rfind("}")
    if first_obj != -1 and last_obj != -1 and last_obj > first_obj:
        text = text[first_obj : last_obj + 1]
    return text.strip()


def validate_diagnosis_json(raw_text: str) -> str:
    cleaned = clean_json_text(raw_text)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        obj, _ = decoder.raw_decode(cleaned)
    if not isinstance(obj, dict) or "ranked_diagnoses" not in obj:
        raise ValueError("JSON missing 'ranked_diagnoses' key")
    ranked = obj["ranked_diagnoses"]
    if not isinstance(ranked, list) or len(ranked) == 0:
        raise ValueError("'ranked_diagnoses' must be a non-empty list")
    obj["ranked_diagnoses"] = [str(item).strip() for item in ranked if str(item).strip()]
    if not obj["ranked_diagnoses"]:
        raise ValueError("'ranked_diagnoses' contains no non-empty strings")
    return json.dumps(obj, ensure_ascii=False)


def atomic_save_excel(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.xlsx")
    df.to_excel(tmp_path, index=False)
    os.replace(tmp_path, output_path)


def diagnosis_extra_body(cfg: dict[str, Any]) -> dict[str, Any] | None:
    raw = cfg.get("extra_body")
    if not raw:
        return None
    # Diagnosis does not request logprobs; drop OpenRouter require_parameters filter if present.
    extra = {k: v for k, v in raw.items() if k != "provider"}
    return extra or None


def fetch_diagnosis(
    client: OpenAI,
    cfg: dict[str, Any],
    prompt: str,
    max_retries: int = 8,
    base_sleep: float = 2.0,
) -> str:
    temperature = cfg.get("diagnosis_temperature", 0.3)
    extra_body = diagnosis_extra_body(cfg)
    cleaned_prompt = clean_diagnosis_prompt(prompt)
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "model": cfg["model"],
                "temperature": temperature,
                "messages": [{"role": "user", "content": cleaned_prompt}],
            }
            if extra_body:
                kwargs["extra_body"] = extra_body

            resp = client.chat.completions.create(**kwargs)
            raw_text = resp.choices[0].message.content or ""
            return validate_diagnosis_json(raw_text)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(base_sleep * (1.8 ** (attempt - 1)), 30.0))

    raise RuntimeError(f"Failed after {max_retries} attempts: {last_err}")


def run_one_dataset(
    model_key: str,
    cfg: dict[str, Any],
    dataset_name: str,
    questions_path: Path,
    output_path: Path,
    max_workers: int,
    save_every: int = 20,
    prompt_col: str = "Question_Diagnosis",
    response_col: str = "Diagnosis_Response",
    limit: int | None = None,
) -> None:
    if output_path.exists():
        results = pd.read_excel(output_path)
        print(f"[{model_key} | {dataset_name}] Resuming from {output_path} ({len(results)} rows)")
    else:
        results = pd.read_excel(questions_path)
        print(f"[{model_key} | {dataset_name}] Starting from {questions_path} ({len(results)} rows)")

    if response_col not in results.columns:
        results[response_col] = pd.NA
    results[response_col] = results[response_col].astype("object")
    if "Diagnosis_Error" not in results.columns:
        results["Diagnosis_Error"] = pd.NA
    results["Diagnosis_Error"] = results["Diagnosis_Error"].astype("object")

    end_idx = min(limit, len(results)) if limit is not None else len(results)
    pending_indices = [
        idx
        for idx in range(end_idx)
        if not (pd.notna(results.at[idx, response_col]) and str(results.at[idx, response_col]).strip() != "")
    ]

    print(
        f"[{model_key} | {dataset_name}] model={cfg['model']} | temp={cfg.get('diagnosis_temperature', 0.3)} | "
        f"extra_body={diagnosis_extra_body(cfg)} | workers={max_workers} | pending={len(pending_indices)}/{len(results)}"
    )

    if not pending_indices:
        print(f"[{model_key} | {dataset_name}] Already complete.")
        return

    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=90.0)
    saved_since = 0
    error_count = 0

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(fetch_diagnosis, client, cfg, str(results.at[idx, prompt_col])): idx
                for idx in pending_indices
            }
            for future in tqdm(
                as_completed(future_to_idx),
                total=len(future_to_idx),
                desc=f"Diagnosis {cfg['slug']} [{dataset_name}]",
            ):
                idx = future_to_idx[future]
                try:
                    results.at[idx, response_col] = future.result()
                    results.at[idx, "Diagnosis_Error"] = pd.NA
                except Exception as exc:
                    error_count += 1
                    results.at[idx, "Diagnosis_Error"] = str(exc)

                saved_since += 1
                if saved_since >= save_every:
                    atomic_save_excel(results, output_path)
                    saved_since = 0
    except KeyboardInterrupt:
        print(f"\n[{model_key} | {dataset_name}] Interrupted. Saving checkpoint...")
        atomic_save_excel(results, output_path)
        raise

    atomic_save_excel(results, output_path)
    print(f"[{model_key} | {dataset_name}] Saved to {output_path} (errors={error_count})")


def cli_main(model_key: str) -> None:
    parser = argparse.ArgumentParser(description=f"Run downstream rare-disease diagnosis for {model_key}")
    parser.add_argument(
        "--dataset",
        choices=["all", *DEFAULT_DATASETS.keys()],
        default="all",
        help="Built-in dataset to run (ignored if --questions is provided)",
    )
    parser.add_argument("--questions", type=Path, default=None, help="Custom diagnosis questions Excel path")
    parser.add_argument("--output", type=Path, default=None, help="Custom output Excel path (when using --questions)")
    parser.add_argument("--workers", type=int, default=None, help="Override max_concurrency from LLM_config.json")
    parser.add_argument("--save-every", type=int, default=50, help="Checkpoint interval (rows)")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows (for smoke testing)")
    args = parser.parse_args()

    cfg = load_model_config(model_key)
    slug = cfg["slug"]
    workers = args.workers or int(cfg.get("max_concurrency", 4))
    model_results_dir = RESULTS_ROOT / slug

    if args.questions is not None:
        ds_name = args.questions.stem.replace("_questions", "")
        out_path = args.output or (model_results_dir / f"{ds_name}_diagnosis_results.xlsx")
        run_one_dataset(
            model_key=model_key,
            cfg=cfg,
            dataset_name=ds_name,
            questions_path=args.questions,
            output_path=out_path,
            max_workers=workers,
            save_every=args.save_every,
            limit=args.limit,
        )
        return

    targets = list(DEFAULT_DATASETS.items()) if args.dataset == "all" else [(args.dataset, DEFAULT_DATASETS[args.dataset])]
    for ds_name, q_path in targets:
        out_path = model_results_dir / f"{ds_name}_diagnosis_results.xlsx"
        run_one_dataset(
            model_key=model_key,
            cfg=cfg,
            dataset_name=ds_name,
            questions_path=q_path,
            output_path=out_path,
            max_workers=workers,
            save_every=args.save_every,
            limit=args.limit,
        )
