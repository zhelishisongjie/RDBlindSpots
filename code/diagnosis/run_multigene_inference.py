"""Concurrent, resumable JSONL runner for the 1,000-case real multi-gene diagnosis experiment.

Reuses the exact LLM_config.json model configuration, temperature=0.6, thinking-disabled extra_body,
and JSON validation from diagnosis_runner.py.

Usage:
  C:/Software/Anaconda/envs/ML/python.exe code/diagnosis/run_multigene_inference.py --model "DeepSeek-V4.1-Flash-1017" --workers 12
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

from openai import OpenAI

DIAGNOSIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIAGNOSIS_DIR))
from diagnosis_runner import (  # noqa: E402
    RESULTS_ROOT,
    diagnosis_extra_body,
    load_model_config,
    validate_diagnosis_json,
)

DEFAULT_QUESTIONS = DIAGNOSIS_DIR / "Questions" / "PhenopacketStore_multigene_1000_questions.jsonl"


def fetch_one(
    client: OpenAI,
    cfg: dict[str, Any],
    prompt: str,
    max_retries: int = 10,
    base_sleep: float = 2.0,
) -> str:
    temperature = cfg.get("diagnosis_temperature", 0.6)
    extra_body = diagnosis_extra_body(cfg)
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "model": cfg["model"],
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            raw_text = resp.choices[0].message.content or ""
            return validate_diagnosis_json(raw_text)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                sleep_s = min(base_sleep * (1.7 ** (attempt - 1)), 40.0)
                time.sleep(sleep_s)

    raise RuntimeError(f"Failed after {max_retries} attempts: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real multi-gene diagnosis inference for one LLM.")
    parser.add_argument("--model", required=True, help="Model key in LLM_config.json")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=200)
    args = parser.parse_args()

    cfg = load_model_config(args.model)
    slug = cfg["slug"]
    workers = args.workers or int(cfg.get("max_concurrency", 8))
    out_path = args.output or (RESULTS_ROOT / slug / "PhenopacketStore_multigene_1000_raw.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items: list[dict[str, Any]] = []
    with open(args.questions, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    if args.limit is not None:
        items = items[: args.limit]

    # Load already-completed OK item_ids
    done_ids: set[str] = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("status") == "ok" and rec.get("response_json"):
                        done_ids.add(rec["item_id"])
                except json.JSONDecodeError:
                    continue

    pending = [it for it in items if it["item_id"] not in done_ids]
    print(
        f"[{args.model}] model={cfg['model']} | temp={cfg.get('diagnosis_temperature', 0.6)} | "
        f"extra_body={diagnosis_extra_body(cfg)} | workers={workers} | "
        f"done={len(done_ids):,}/{len(items):,} | pending={len(pending):,}",
        flush=True,
    )
    if not pending:
        print(f"[{args.model}] Already 100% complete -> {out_path}", flush=True)
        return

    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=90.0)
    write_lock = threading.Lock()
    t0 = time.time()
    ok_cnt = 0
    err_cnt = 0

    def _work(it: dict[str, Any]) -> dict[str, Any]:
        try:
            resp_json = fetch_one(client, cfg, it["prompt"])
            return {
                "item_id": it["item_id"],
                "case_id": it["case_id"],
                "arm": it["arm"],
                "status": "ok",
                "response_json": resp_json,
                "error": None,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        except Exception as exc:
            return {
                "item_id": it["item_id"],
                "case_id": it["case_id"],
                "arm": it["arm"],
                "status": "error",
                "response_json": None,
                "error": str(exc),
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }

    with open(out_path, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_work, it) for it in pending]
            for idx_done, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                if rec["status"] == "ok":
                    ok_cnt += 1
                else:
                    err_cnt += 1
                with write_lock:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                if idx_done % args.log_every == 0 or idx_done == len(pending):
                    dt = time.time() - t0
                    rate = idx_done / dt if dt > 0 else 0.0
                    eta_min = (len(pending) - idx_done) / rate / 60.0 if rate > 0 else 0.0
                    print(
                        f"[{args.model}] {idx_done:,}/{len(pending):,} (ok={ok_cnt:,}, err={err_cnt:,}) | "
                        f"{rate:.2f} req/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

    print(
        f"[{args.model}] FINISHED: ok={ok_cnt:,}, err={err_cnt:,}, elapsed={(time.time()-t0)/60.0:.2f} min -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
