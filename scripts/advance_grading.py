#!/usr/bin/env python3
"""Run stages 11-12 (factual precision, then recall) in advance of a scheduled run.

Calls the pipeline's own ``task_run_precision`` and ``task_run_recall`` exactly
as the monthly flow does (``run_month=None``: every ungraded response from any
month, minus excluded_models), so the judge (llm_judge_config.yaml), Azure key
rotation, sharding, per-item retries, DB writes and result-file updates are
identical. Then prints per-model means for --report-month.

  python scripts/advance_grading.py --report-month 2026-11
  python scripts/advance_grading.py --only recall
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scicon-track"), str(ROOT / "scripts")]
os.environ.setdefault("PREFECT_HOME", f"/tmp/{os.environ.get('USER', 'user')}-prefect")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from config import path_cfg  # noqa: E402
from run_workflow import task_run_precision, task_run_recall  # noqa: E402


def _report(month: str) -> None:
    # One scan per table (no index on model_response_id, so avoid SQL joins).
    con = sqlite3.connect(f"file:{path_cfg.db_path}?mode=ro", uri=True, timeout=60)
    resp = dict(con.execute("select id, model from model_responses where run_month = ?", (month,)).fetchall())
    prec = dict(con.execute("select model_response_id, factual_precision from factual_precision_results").fetchall())
    rec = dict(con.execute("select model_response_id, factual_recall from factual_recall_results").fetchall())
    con.close()
    by_model: dict[str, list[int]] = {}
    for rid, model in resp.items():
        by_model.setdefault(model, []).append(rid)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return f"{sum(xs) / len(xs):7.3f}" if xs else "    n/a"

    print(f"\nrun_month={month}: per-model means (graded responses only)")
    print(f"{'model':<28} {'resp':>5} {'P n':>5} {'R n':>5} {'P':>7} {'R':>7}")
    for model in sorted(by_model):
        ids = by_model[model]
        ps = [prec[i] for i in ids if i in prec]
        rs = [rec[i] for i in ids if i in rec]
        print(f"{model:<28} {len(ids):>5} {len(ps):>5} {len(rs):>5} {mean(ps)} {mean(rs)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report-month", default=None, help="run_month to summarize at the end")
    ap.add_argument("--only", choices=["precision", "recall"], default=None)
    a = ap.parse_args()

    stages = [("precision", task_run_precision), ("recall", task_run_recall)]
    failed = False
    for name, task in stages:
        if a.only and name != a.only:
            continue
        print(f"[{time.strftime('%F %T')}] {name}: start", flush=True)
        try:
            task.fn(run_month=None)
            print(f"[{time.strftime('%F %T')}] {name}: complete", flush=True)
        except RuntimeError as exc:  # leftover after STAGE_ROUNDS
            failed = True
            print(f"[{time.strftime('%F %T')}] {name}: {exc}", flush=True)
    if a.report_month:
        _report(a.report_month)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
