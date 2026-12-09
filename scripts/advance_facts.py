#!/usr/bin/env python3
"""Run stage 10 (model-response atomic facts) in advance of a scheduled run.

Calls the pipeline's own ``task_generate_response_facts_by_model`` (same
AtomicFactGenerator, Azure key rotation, sharding, per-item retries, DB writes
and result-file updates), so the scheduled run later finds nothing pending.

Because query jobs (scripts/advance_queries.py) may still be adding responses,
this loops: process everything pending for --run-month, wait --interval
minutes, repeat. It exits once no advance_queries.py process is running and
nothing is pending (or after one pass with --once).

  python scripts/advance_facts.py --run-month 2026-11
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scicon-track"), str(ROOT / "scripts")]
os.environ.setdefault("PREFECT_HOME", f"/tmp/{os.environ.get('USER', 'user')}-prefect")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import sqlite3  # noqa: E402

from config import path_cfg  # noqa: E402
from run_workflow import _excluded_models, task_generate_response_facts_by_model  # noqa: E402


def _pending(run_month: str) -> Counter:
    """Pending counts via one indexed SQL count (no response text loaded), so this
    check holds the SQLite read lock only briefly while query jobs are writing."""
    excl = _excluded_models()
    sql = ("select m.model, count(*) from model_responses m where m.run_month = ? "
           "and not exists (select 1 from atomic_facts a where a.id = m.id and a.source = 'MODEL_RESPONSE') "
           + (f"and m.model not in ({','.join('?' * len(excl))}) " if excl else "") + "group by m.model")
    con = sqlite3.connect(f"file:{path_cfg.db_path}?mode=ro", uri=True, timeout=60)
    try:
        return Counter(dict(con.execute(sql, [run_month, *excl]).fetchall()))
    finally:
        con.close()


def _queries_running() -> bool:
    out = subprocess.run(["pgrep", "-f", "scripts/advance_queries.py"], capture_output=True)
    return out.returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-month", required=True)
    ap.add_argument("--interval", type=float, default=45, help="minutes between passes")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()

    pass_i = idle_passes = 0
    while True:
        pass_i += 1
        pend = _pending(a.run_month)
        print(f"[{time.strftime('%F %T')}] pass {pass_i}: pending {sum(pend.values())} "
              f"{dict(sorted(pend.items()))}", flush=True)
        if pend:
            try:
                task_generate_response_facts_by_model.fn(run_month=a.run_month)
            except RuntimeError as exc:  # leftover after STAGE_ROUNDS (or new rows mid-pass)
                print(f"[{time.strftime('%F %T')}] pass {pass_i}: {exc}", flush=True)
        if a.once:
            break
        if not _queries_running():
            idle_passes += 1
            if not _pending(a.run_month) or idle_passes >= 2:
                print(f"[{time.strftime('%F %T')}] done: query jobs finished "
                      f"({'nothing pending' if not _pending(a.run_month) else 'giving up on stragglers'})", flush=True)
                break
        time.sleep(a.interval * 60)

    left = _pending(a.run_month)
    print(f"FINAL pending: {sum(left.values())} {dict(sorted(left.items()))}", flush=True)


if __name__ == "__main__":
    main()
