#!/usr/bin/env python3
"""Check the Google-search tool (serper_google_webpage_search) end to end.

Calls the real MCP tool through an in-memory FastMCP client and the real
harness client code (ToolExecutor pagination + CochraneResultFilter), so the
output is exactly what an agent sees in a clean-room (tools_filter) run.

Live (needs Serper credits):
    python scripts/check_serper_search.py
    python scripts/check_serper_search.py --query "statins primary prevention" --num 7

Offline (no network; simulates Serper's Google "goto" links and /resolve):
    python scripts/check_serper_search.py --offline

Background: since 2026-10-30 Google may return links after the top 3 as
google.com/goto?url=... redirects; serper_apis.search_serper now sends such
responses to Serper's /resolve endpoint (https://serper.dev/google-links).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Fresh cache so every search here is a real API call, never a cached answer.
os.environ["MCP_CACHE_DIR"] = tempfile.mkdtemp(prefix="serper-check-cache-")

from fastmcp import Client  # noqa: E402

from sciconharness.mcp_client.filters.cochrane import CochraneResultFilter  # noqa: E402
from sciconharness.mcp_client.utils.tool_execution import ToolExecutor  # noqa: E402
from sciconharness.mcp_server import main as server  # noqa: E402
from sciconharness.mcp_server.apis import serper_apis  # noqa: E402

TOOL = "serper_google_webpage_search"


async def agent_search(args: dict, *, use_filter: bool = True) -> dict:
    """Run one tool call exactly as the harness does (filter on = clean room)."""
    async with Client(server.mcp) as session:
        executor = ToolExecutor(session, llm_provider=None, enable_filtering=use_filter)
        rf = CochraneResultFilter() if use_filter else None
        return await executor._execute_tool_with_filtering(TOOL, dict(args), rf)


def show(label: str, args: dict, result: dict) -> list[str]:
    organic = result.get("organic", [])
    goto = serper_apis.count_google_goto_links(result)
    print(f"\n=== {label}")
    print(f"tool args: {json.dumps(args)}")
    print(f"returned {len(organic)} organic result(s); unresolved goto links: {goto}")
    for o in organic:
        print(f"  {o.get('position', '?'):>2}. {o.get('title', '')[:60]:<60}  {o.get('link', '')}")
    return [o.get("link", "") for o in organic]


def check(cond: bool, msg: str) -> bool:
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    return cond


# ── live ─────────────────────────────────────────────────────────────────────

async def live(query: str, num: int) -> bool:
    ok = True
    for args in ({"query": query}, {"query": query, "num_results": num}):
        want = args.get("num_results", 10)
        links = show(f"LIVE clean-room search, requested {want}", args, await agent_search(args))
        ok &= check(len(links) <= want, f"at most {want} results (got {len(links)})")
        # Google's first page sometimes holds fewer than 10 regular results; the
        # harness (before and after the /resolve change) stops at a short page.
        page1 = serper_apis.search_serper(query=query, search_type="search", gl="us", hl="en", page=1)
        avail = len(page1.get("organic", []))
        ok &= check(len(links) == min(want, avail),
                    f"exactly min({want}, {avail} on Google's page 1) = {min(want, avail)} results")
        ok &= check(not any(serper_apis.is_google_goto_link(l) for l in links), "every link is a real URL")
        ok &= check(not any("cochrane" in l.lower() for l in links), "no Cochrane links (clean room)")
    return ok


# ── offline simulation ───────────────────────────────────────────────────────

def _real(page: int, i: int) -> str:
    return f"https://example.org/p{page}/result-{i}"


def _goto(page: int, i: int) -> str:
    return f"https://www.google.com/goto?url=CAES-p{page}-{i}"


class FakeSerper:
    """Pages of 10 results; links 4-10 come back as goto links (as Google now does).

    Overrides: ``real_link[(page, i)]`` sets the real URL behind a goto link;
    ``never_ready`` goto links that /resolve can't resolve; ``ready_on_call2``
    links only ready on the 2nd /resolve call (the 1st returns retryAfter).
    """

    def __init__(self, *, use_goto=True, never_ready=(), ready_on_call2=(), real_link=None, pages=3):
        self.use_goto, self.pages = use_goto, pages
        self.never_ready, self.ready_on_call2 = set(never_ready), set(ready_on_call2)
        self.real_link = dict(real_link or {})
        self.search_calls, self.resolve_calls = 0, 0

    def _real_url(self, page, i):
        return self.real_link.get((page, i), _real(page, i))

    def post(self, url, headers=None, data=None, json=None, timeout=None):  # noqa: A002
        if url.endswith("/search"):
            self.search_calls += 1
            body = __import__("json").loads(data)
            page = body.get("page", 1)
            organic = [] if page > self.pages else [
                {"title": f"Result {i} (page {page})",
                 "link": _goto(page, i) if (self.use_goto and i > 3) else self._real_url(page, i),
                 "snippet": "...", "position": i}
                for i in range(1, 11)
            ]
            return _Resp({"searchParameters": {"q": body["q"], "page": page}, "organic": organic})
        if url.endswith("/resolve"):
            self.resolve_calls += 1
            out = __import__("json").loads(__import__("json").dumps(json))
            waiting = False
            for o in out.get("organic", []):
                if not serper_apis.is_google_goto_link(o["link"]):
                    continue
                page, i = (int(x) for x in o["link"].split("CAES-p")[1].split("-"))
                if (page, i) in self.never_ready:
                    continue
                if (page, i) in self.ready_on_call2 and self.resolve_calls < 2:
                    waiting = True
                    continue
                o["link"] = self._real_url(page, i)
            if waiting:
                out["retryAfter"] = 1
            return _Resp(out)
        raise AssertionError(f"unexpected URL {url}")


class _Resp:
    status_code = 200

    def __init__(self, payload):
        self._p, self.text = payload, ""

    def json(self):
        return self._p


async def offline() -> bool:
    ok = True

    async def run(label, fake, args, use_filter=True):
        # Each scenario uses its own query string, so the (fresh) cache never
        # serves one scenario's pages to another.
        with mock.patch.object(serper_apis.requests, "post", fake.post):
            res = await agent_search(args, use_filter=use_filter)
        return show(label, args, res)

    # 1. Google returns real URLs for everything (Serper's state since Nov 7).
    f = FakeSerper(use_goto=False)
    links = await run("No goto links (current Google behavior), default num_results", f, {"query": "q1"})
    ok &= check(len(links) == 10, "default returns 10 results")
    ok &= check(f.resolve_calls == 0, "no /resolve call when links are already real (no added latency)")

    # 2. Links 4-10 are goto; 9-10 only ready after one retryAfter.
    f = FakeSerper(ready_on_call2={(1, 9), (1, 10)})
    links = await run("Links 4-10 are goto, two need a retryAfter round, default num_results", f, {"query": "q2"})
    ok &= check(len(links) == 10, "returns 10 results")
    ok &= check(links == [_real(1, i) for i in range(1, 11)], "all 10 resolved to real URLs, original order")
    ok &= check(f.resolve_calls == 2, f"/resolve called twice (honored retryAfter); got {f.resolve_calls}")

    # 3. Agent asks for 7.
    f = FakeSerper()
    links = await run("Links 4-10 are goto, agent requests num_results=7", f, {"query": "q3", "num_results": 7})
    ok &= check(links == [_real(1, i) for i in range(1, 8)], "exactly 7 real results (1-7)")

    # 4. A goto link hides a Cochrane review; one link never resolves.
    f = FakeSerper(real_link={(1, 5): "https://www.cochranelibrary.com/cdsr/doi/10.1002/14651858.CD000247.pub4/full"},
                   never_ready={(1, 8)})
    links = await run("Goto #5 hides a Cochrane link, #8 never resolves, requested 10", f, {"query": "q4"})
    ok &= check(not any("cochrane" in l for l in links), "Cochrane link caught by the URL filter once resolved")
    ok &= check(_real(1, 8) not in links and not any(serper_apis.is_google_goto_link(l) for l in links),
                "unresolvable link dropped (never shown as a goto URL)")
    ok &= check(len(links) == 10 and links[-2:] == [_real(2, 1), _real(2, 2)],
                "still 10 results: pagination topped up from page 2")

    # 5. Fewer results than requested: Google gives 10 per page, so (as before
    # this change) a request above 10 returns the first page's 10.
    f = FakeSerper(use_goto=False, pages=1)
    links = await run("Page holds 10, agent requests 15", f, {"query": "q5", "num_results": 15})
    ok &= check(len(links) == 10, "returns the 10 available (fewer than requested)")

    # 6. Unresolved results are not cached; resolved ones are.
    f = FakeSerper(never_ready={(1, 4)})
    with mock.patch.object(serper_apis.requests, "post", f.post):
        serper_apis.search_serper("cache-q", page=1, api_key="x")
        serper_apis.search_serper("cache-q", page=1, api_key="x")
    ok &= check(f.search_calls == 2, "partly-unresolved search not cached (retried next time)")
    f = FakeSerper()
    with mock.patch.object(serper_apis.requests, "post", f.post):
        serper_apis.search_serper("cache-q2", page=1, api_key="x")
        serper_apis.search_serper("cache-q2", page=1, api_key="x")
    ok &= check(f.search_calls == 1, "fully resolved search is cached")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="simulate Serper (no network, no credits)")
    ap.add_argument("--query", default="antibiotics for acute otitis media in children")
    ap.add_argument("--num", type=int, default=7, help="num_results for the second live search")
    a = ap.parse_args()
    ok = asyncio.run(offline() if a.offline else live(a.query, a.num))
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
