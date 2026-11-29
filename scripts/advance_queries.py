#!/usr/bin/env python3
"""Run stage-9 queries in advance of a scheduled run, for exact DOI lists.

Uses the normal ``task_run_queries`` path (pipeline credentials, lanes,
per-item retries, DB writes and per-DOI result files), so the scheduled run
later skips every DOI/model pair answered here (evaluate-once policy). Query
only: atomic facts / precision / recall are left for the next query run.

Each ``--job`` is ``DOIS_FILE=provider:model[,provider:model...]``. Jobs run
concurrently when their providers fall in different lanes; a provider may
appear in only one job. Every model must be in default_models.

Example (advance work for the Dec 1, 2026 run, labeled run_month 2026-11):
  python scripts/advance_queries.py --run-month 2026-11 \\
    --job data_track/advance/core_half.json=openai:gpt-6.2-sol,gemini:gemini-4-neon,openrouter:qwen/qwen4-max,openrouter:moonshotai/kimi-k3.1-pro \\
    --job data_track/advance/rolling_2026-10.json=azure:DeepSeek-V4.1-Flash,azure:DeepSeek-V4-Flash-0731

A DOIS_FILE is a JSON list of DOIs, or an object with a "dois" list.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scicon-track"), str(ROOT / "scripts")]
os.environ.setdefault("PREFECT_HOME", f"/tmp/{os.environ.get('USER', 'user')}-prefect")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from config import query_cfg  # noqa: E402
from run_workflow import _pending_dois_for_model, task_run_queries  # noqa: E402

CONFIG_LABEL = "tools_filter"


def _load_dois(path: str) -> list[str]:
    data = json.loads(Path(path).read_text())
    dois = data["dois"] if isinstance(data, dict) else data
    if not dois or not all(isinstance(d, str) for d in dois):
        raise SystemExit(f"{path}: expected a non-empty list of DOI strings")
    return list(dict.fromkeys(dois))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-month", required=True, help="run_month label of the run being advanced (YYYY-MM)")
    ap.add_argument("--job", action="append", required=True, metavar="DOIS_FILE=provider:model,...")
    ap.add_argument("--dry-run", action="store_true", help="print pending counts and exit")
    a = ap.parse_args()

    configured = set(query_cfg.iter_models())
    jobs: list[tuple[list[str], list[tuple[str, str]]]] = []
    seen_providers: set[str] = set()
    for spec in a.job:
        path, _, models = spec.partition("=")
        pairs = [tuple(m.split(":", 1)) for m in models.split(",") if m]
        bad = [p for p in pairs if p not in configured]
        if bad:
            raise SystemExit(f"Not in default_models: {bad}")
        provs = {p for p, _ in pairs}
        if provs & seen_providers:
            raise SystemExit(f"Provider(s) {sorted(provs & seen_providers)} appear in more than one job")
        seen_providers |= provs
        jobs.append((_load_dois(path), pairs))

    # Restrict the configured roster to exactly the requested models.
    roster: dict[str, list[str]] = {}
    for _, pairs in jobs:
        for p, m in pairs:
            roster.setdefault(p, []).append(m)
    query_cfg.default_models = roster

    print("=" * 70)
    print(f"Advance stage-9 queries: run_month={a.run_month}")
    for dois, pairs in jobs:
        for p, m in pairs:
            pend = _pending_dois_for_model(provider=p, model=m, eval_dois=dois,
                                           run_month=a.run_month, config_label=CONFIG_LABEL)
            print(f"  {p}/{m}: {len(pend)}/{len(dois)} pending")
    print("=" * 70, flush=True)
    if a.dry_run:
        return

    async def run_all():
        await asyncio.gather(*(
            task_run_queries.fn(dois, run_month=a.run_month, providers=sorted({p for p, _ in pairs}))
            for dois, pairs in jobs
        ))
    asyncio.run(run_all())

    print("=" * 70)
    for dois, pairs in jobs:
        for p, m in pairs:
            left = _pending_dois_for_model(provider=p, model=m, eval_dois=dois,
                                           run_month=a.run_month, config_label=CONFIG_LABEL)
            print(f"DONE {p}/{m}: {len(dois) - len(left)}/{len(dois)} answered")
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
