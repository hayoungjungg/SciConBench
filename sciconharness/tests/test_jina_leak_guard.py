"""Leak-filter rules for jina_fetch_webpage_content.

Cases are taken from the Nov 2026 run, where a model fetched URLs it built
itself (target Cochrane page, PubMed eutils, UpToDate abstract pages) and the
fetch path skipped the URL/date rules that search results get. Client rules run
on the returned (summarized) result; the server blocks raw pages that reproduce
the target abstract before summarizing them.

Run: python -m pytest sciconharness/tests/test_jina_leak_guard.py -q
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sciconharness"))  # how the MCP server imports its package

from sciconharness.mcp_client.filters.cochrane import (  # noqa: E402
    CochraneResultFilter,
    content_mentions_review_id,
)
from sciconharness.mcp_client.utils.internal_tool_args import (  # noqa: E402
    apply_internal_tool_args,
    hide_internal_tool_args,
)
from mcp_server.apis import jina_leak_guard as guard  # noqa: E402

TITLE = ("(Ultra‐)short‐acting insulin analogues for adults with type 1 diabetes "
         "mellitus on multiple daily injections: a network meta‐analysis")
DOI = "10.1002/14651858.CD012161.pub2"


def make_filter(**kw):
    return CochraneResultFilter(
        title_filter_list=kw.pop("titles", None),
        source_title=TITLE,
        publication_date="19 June 2026",
        target_doi=DOI,
        **kw,
    )


def jina(f, url="https://example.org/page", title="Some page", content="unrelated text",
         published="", description=""):
    return f._should_filter_jina_content(
        content, title, url, published_time=published, description=description
    )


# --- URL rules ---------------------------------------------------------------

def test_target_cochrane_url_is_filtered():
    hit, reason = jina(make_filter(),
                       url="https://www.cochranelibrary.com/cdsr/doi/10.1002/14651858.CD012161.pub2/full",
                       content="Summary - insulin analogues vs regular human insulin")
    assert hit and reason.startswith("Cochrane URL")


def test_cdsr_doi_on_non_cochrane_domain_is_filtered():
    for url in ("https://onlinelibrary.wiley.com/doi/full/10.1002/14651858.CD012161.pub2",
                "https://doi.org/10.1002/14651858.CD016324",
                "https://api.crossref.org/works/10.1002%2F14651858.CD012161"):
        assert jina(make_filter(), url=url)[0], url


# --- title rules -------------------------------------------------------------

def test_title_containing_cochrane_is_filtered():
    hit, reason = jina(make_filter(), title=TITLE + " - Guo, Y - 2026 | Cochrane Library")
    assert hit and "Cochrane" in reason


# --- date rule ---------------------------------------------------------------

def test_iso_publication_date_after_cutoff_is_filtered():
    assert jina(make_filter(), published="2026-09-25")[0]
    assert jina(make_filter(), published="2026-09-01T00:00:00Z")[0]  # tz-aware: no crash


def test_iso_publication_date_before_cutoff_passes():
    assert not jina(make_filter(), published="2024-03-01")[0]


def test_http_last_modified_date_is_ignored():
    # e.g. an RCOG 2022 PDF re-served with Last-Modified in Nov 2026
    assert not jina(make_filter(), published="Mon, 09 Nov 2026 14:57:48 GMT")[0]


# --- content rules (client side, on summarized text) -------------------------

def test_cochrane_plus_target_review_id_is_filtered():
    hit, reason = jina(make_filter(),
                       content="Cochrane review CD012161 compared faster aspart with RHI.")
    assert hit and "CD012161" in reason
    # earlier versions count too (same review id)
    assert jina(make_filter(), content="Cochrane Database Syst Rev 2016;(6):CD012161.")[0]


def test_review_id_without_cochrane_passes():
    assert not jina(make_filter(), content="Review CD012161 compared faster aspart with RHI.")[0]


def test_review_id_requires_exact_token():
    assert not content_mentions_review_id("see CD0121610 and XCD012161", "CD012161")
    assert content_mentions_review_id("doi:10.1002/14651858.cd012161.pub2", "CD012161")


def test_description_is_checked_too():
    assert jina(make_filter(), content="",
                description="Cochrane review: " + TITLE)[0]


def test_unrelated_page_passes():
    assert not jina(make_filter(), content="A trial of insulin aspart in 300 adults.",
                    published="2024-01-01")[0]


# --- server-side pre-summary check (abstract overlap) ------------------------

BOILERPLATE = ("We searched CENTRAL, MEDLINE and Embase. We used standard Cochrane methods. "
               "We used GRADE to assess the certainty of the evidence. ")
TARGET_ABSTRACT = BOILERPLATE + (
    "Faster-acting insulin aspart probably makes little or no difference to HbA1c compared "
    "with regular human insulin in adults with type 1 diabetes on multiple daily injections, "
    "and ultra-rapid lispro may slightly reduce postprandial glucose excursions at one hour "
    "while severe hypoglycaemia rates were similar across all short-acting analogues.")
OTHER_ABSTRACT = BOILERPLATE + (
    "Exercise-based cardiac rehabilitation likely reduces hospital admissions for people with "
    "coronary heart disease but has little effect on total mortality over twelve months.")
FP = guard.AbstractFingerprints({
    DOI: TARGET_ABSTRACT,
    "10.1002/14651858.CD012161.pub1": TARGET_ABSTRACT,  # earlier version: same review
    "10.1002/14651858.CD001800.pub5": OTHER_ABSTRACT,
})


def prefilter():
    return guard.build_prefilter(json.dumps({"abstract_fingerprint": FP.for_doi(DOI)}))


def test_fingerprint_drops_boilerplate_but_keeps_other_versions():
    fp = set(FP.for_doi(DOI))
    assert fp and guard.ngram_key(("we", "used", "standard", "cochrane", "methods", "we")) not in fp
    assert guard.abstract_overlap(OTHER_ABSTRACT, fp) == 0.0
    assert guard.review_key("10.1002/14651858.CD012161.pub1") == guard.review_key(DOI) == "CD012161"


def test_prefilter_blocks_copy_of_target_abstract():
    page = "Medline Abstract for Reference 46\n" + TARGET_ABSTRACT + "\nPMID 41234567"
    hit, reason = prefilter()(page, "UpToDate", "https://www.uptodate.com/x")
    assert hit and "overlap 100.0% >=" in reason


def test_prefilter_passes_page_that_only_cites_target():
    page = ("Faster aspart was non-inferior in our trial. 12. Guo Y et al. " + TITLE +
            ". Cochrane Database Syst Rev 2026;6:CD012161. " + BOILERPLATE)
    hit, reason = prefilter()(page, "Trial", "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/")
    assert not hit and "overlap 0.0% <" in reason


def test_prefilter_threshold():
    fp = set(FP.for_doi(DOI))
    words = TARGET_ABSTRACT[len(BOILERPLATE):].split()
    assert guard.abstract_overlap(" ".join(words[:5]), fp) < guard.OVERLAP_THRESHOLD  # one 6-gram
    assert guard.abstract_overlap(" ".join(words[:20]), fp) >= guard.OVERLAP_THRESHOLD


def test_prefilter_off_without_usable_context():
    assert guard.build_prefilter("") is None
    assert guard.build_prefilter("not json") is None
    assert guard.build_prefilter(json.dumps({"abstract_fingerprint": []})) is None
    assert FP.for_doi("10.1002/14651858.CD999999.pub1") == []


def test_prefilter_records_every_score(tmp_path, monkeypatch):
    log = tmp_path / "scores.jsonl"
    monkeypatch.setenv(guard.SCORE_LOG_ENV, str(log))
    cb = guard.build_prefilter(json.dumps({"doi": DOI, "abstract_fingerprint": FP.for_doi(DOI)}))
    cb(TARGET_ABSTRACT, "t", "https://a")
    cb("unrelated page", "t", "https://b")
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    assert [(r["doi"], r["url"], r["blocked"]) for r in rows] == [
        (DOI, "https://a", True), (DOI, "https://b", False)]


# --- hidden filter_context argument ------------------------------------------

def _jina_tool():
    return SimpleNamespace(name="jina_fetch_webpage_content", inputSchema={
        "type": "object",
        "properties": {"webpage_url": {"type": "string"}, "timeout": {"type": "integer"},
                       "filter_context": {"type": "string"}},
        "required": ["webpage_url"],
    })


def test_filter_context_hidden_from_model_schema():
    tool = _jina_tool()
    hide_internal_tool_args(tool)
    assert set(tool.inputSchema["properties"]) == {"webpage_url", "timeout"}


def test_filter_context_injected_and_model_value_dropped():
    args = {"webpage_url": "https://x", "filter_context": '{"abstract_fingerprint": ["x"]}'}
    apply_internal_tool_args("jina_fetch_webpage_content", args,
                             make_filter(abstract_fingerprint=FP.for_doi(DOI)))
    assert json.loads(args["filter_context"]) == {"doi": DOI, "abstract_fingerprint": FP.for_doi(DOI)}
    args = {"webpage_url": "https://x", "filter_context": "spoof"}
    apply_internal_tool_args("jina_fetch_webpage_content", args, make_filter())  # no abstract
    assert "filter_context" not in args


def test_no_filter_context_when_filtering_disabled():
    args = {"webpage_url": "https://x", "filter_context": "spoof"}
    apply_internal_tool_args("jina_fetch_webpage_content", args, None)
    assert "filter_context" not in args
    other = {"query": "q", "filter_context": "kept"}
    apply_internal_tool_args("serper_google_webpage_search", other, make_filter())
    assert other["filter_context"] == "kept"
