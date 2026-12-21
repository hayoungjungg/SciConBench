"""Pre-summarization leak check for jina_fetch_webpage_content.

A raw page is blocked when it reproduces the target review's abstract: the
share of the abstract's review-specific 6-word sequences found verbatim in the
page is at least OVERLAP_THRESHOLD.

"Review-specific" means sequences that appear in no other review abstract in
the benchmark. That drops Cochrane boilerplate ("we used standard Cochrane
methods"), so a page reproducing a *different* review does not trip the check.
Pages that merely cite the target review share almost none of its wording and
pass; copies of its abstract (PubMed/PEDro/UpToDate records, institutional
summaries, earlier versions) are blocked.

Threshold (3%) was chosen empirically, by re-fetching 331 raw pages from the
Nov 2026 run (a stratified sample of pages that passed the filter, plus every
page whose summary overlapped the target abstract) and labelling each one as a
leak or a genuine source. Genuine sources, including pages that cite the
review, scored <= 1.6%. Leaks scored 3.3-100%: copies of the abstract 43-100%,
pages quoting its results or reproducing an earlier version or the protocol
3.3-8%. At 3% every genuine source passed and all of those leaks were blocked,
with ~2x margin over the highest genuine source. Only a paraphrased news story
(2.9%) got through; the client date rule is the backstop for paraphrase.
Re-check against leak_guard_scores.jsonl after each run (see SCORE_LOG_ENV).

Keyword ("Cochrane" + review id / exact title), URL and date rules are not
applied here; the client filter applies them to the returned result.

Split between the two processes:
  * client: AbstractFingerprints builds the per-review fingerprint (hashed
    review-specific n-grams) from all abstracts; it is sent as the hidden
    ``filter_context`` tool argument (mcp_client/utils/internal_tool_args.py);
  * server: build_prefilter() turns that context into the callback that
    fetch_webpage_content_jina runs on the raw page before summarizing it.

Standard library only, so both sides can import it cheaply.
"""

import hashlib
import json
import logging
import os
import re
import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

NGRAM = 6
# If set (e.g. by scicon-track/run_workflow.py), every check appends one JSON
# line {ts, doi, url, chars, score, blocked} here, to re-validate the threshold.
SCORE_LOG_ENV = "LEAK_GUARD_SCORE_LOG"
OVERLAP_THRESHOLD = 0.03  # block when overlap >= 3%; empirical choice, see module docstring

FilterCallback = Callable[[str, str, str], Tuple[bool, Optional[str]]]

_WORD_RE = re.compile(r"[a-z0-9]+")


def word_ngrams(text: str, n: int = NGRAM) -> Set[Tuple[str, ...]]:
    """Lowercased word n-grams of text (punctuation ignored)."""
    words = _WORD_RE.findall((text or "").lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def ngram_key(gram: Tuple[str, ...]) -> str:
    """Short stable hash of an n-gram, keeping the tool argument compact."""
    return hashlib.blake2b(" ".join(gram).encode(), digest_size=6).hexdigest()


def review_key(doi: str) -> str:
    """Version-independent review key: "10.1002/14651858.CD012161.pub2" -> "CD012161"."""
    m = re.search(r"\b(CD\d{6})\b", doi or "", flags=re.IGNORECASE)
    return m.group(1).upper() if m else (doi or "").split(".pub")[0]


class AbstractFingerprints:
    """Review-specific n-gram fingerprints for every abstract in the benchmark."""

    def __init__(self, doi_to_abstract: Dict[str, str]):
        self._grams = {doi: word_ngrams(a) for doi, a in doi_to_abstract.items() if a}
        self._owners: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)
        for doi, grams in self._grams.items():
            for gram in grams:
                self._owners[gram].add(review_key(doi))

    def for_doi(self, doi: Optional[str]) -> List[str]:
        """Hashed n-grams of this review's abstract found in no other review's abstract."""
        own = {review_key(doi)} if doi else set()
        return sorted(
            ngram_key(g) for g in self._grams.get(doi, ()) if self._owners[g] == own
        )


def abstract_overlap(content: str, fingerprint: Set[str]) -> float:
    """Share of the fingerprint's n-grams that appear verbatim in content."""
    if not fingerprint:
        return 0.0
    page = {ngram_key(g) for g in word_ngrams(content)}
    return len(fingerprint & page) / len(fingerprint)


def _record_score(doi: Optional[str], url: str, chars: int, score: float, blocked: bool) -> None:
    path = os.environ.get(SCORE_LOG_ENV)
    if not path:
        return
    line = json.dumps({"ts": round(time.time()), "doi": doi, "url": url, "chars": chars,
                       "score": round(score, 4), "blocked": blocked})
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        logger.warning("Could not write leak-guard score log %s: %s", path, e)


def check_raw_content(
    content: str, fingerprint: Set[str], threshold: float = OVERLAP_THRESHOLD,
    doi: Optional[str] = None, url: str = "",
) -> Tuple[bool, str]:
    """Block when the page reproduces >= threshold of the target abstract.

    The reason is returned for passes too, so the server log records every score.
    """
    score = abstract_overlap(content, fingerprint)
    blocked = score >= threshold
    _record_score(doi, url, len(content or ""), score, blocked)
    return blocked, (
        f"Target-abstract overlap {score:.1%} {'>=' if blocked else '<'} {threshold:.0%} "
        f"(review-specific {NGRAM}-word sequences)"
    )


def build_prefilter(filter_context: Optional[str]) -> Optional[FilterCallback]:
    """Parse the hidden filter_context argument into a pre-summary callback.

    Returns None when no usable context was sent (filtering disabled, or no
    abstract for this review); the fetch then behaves as before.
    """
    if not filter_context:
        return None
    try:
        ctx = json.loads(filter_context)
    except (TypeError, ValueError):
        logger.warning("Ignoring malformed filter_context (%d chars)", len(filter_context))
        return None
    if not isinstance(ctx, dict):
        return None
    fingerprint = set(ctx.get("abstract_fingerprint") or ())
    if not fingerprint:
        return None
    doi = ctx.get("doi")

    def _callback(content: str, title: str, url: str) -> Tuple[bool, Optional[str]]:
        return check_raw_content(content, fingerprint, doi=doi, url=url)

    return _callback
