import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import dotenv
import requests
from typing_extensions import TypedDict

logger = logging.getLogger(__name__)

# Handle both module import and direct execution
try:
    from ..cache import cached
except (ImportError, ValueError):
    # When running directly, add mcp_backend directory to path and import directly
    current_dir = Path(__file__).resolve().parent
    mcp_backend_dir = current_dir.parent
    if str(mcp_backend_dir) not in sys.path:
        sys.path.insert(0, str(mcp_backend_dir))
    # Import directly from the mcp_backend directory
    import cache
    cached = cache.cached

# Try to load .env from multiple possible locations
# apis/ -> mcp_server/ -> sciconharness/ -> SciConBench/ (project root)
env_paths = [
    ".env",  # Current directory (works when CWD is project root)
    Path(__file__).resolve().parent.parent.parent.parent / ".env",  # SciConBench/.env
]
for env_path in env_paths:
    if Path(env_path).exists():
        dotenv.load_dotenv(env_path)
        break
else:
    dotenv.load_dotenv()

SERPER_API_KEY = os.getenv("SERPER_API_KEY")
TIMEOUT = int(os.getenv("API_TIMEOUT", 10))


class KnowledgeGraph(TypedDict, total=False):
    title: str
    type: str
    website: str
    imageUrl: str
    description: str
    descriptionSource: str
    descriptionLink: str
    attributes: Optional[Dict[str, str]]


class Sitelink(TypedDict):
    title: str
    link: str


class SearchResult(TypedDict):
    title: str
    link: str
    snippet: str
    position: int
    sitelinks: Optional[List[Sitelink]]
    attributes: Optional[Dict[str, str]]
    date: Optional[str]


class PeopleAlsoAsk(TypedDict):
    question: str
    snippet: str
    title: str
    link: str


class RelatedSearch(TypedDict):
    query: str


class SearchResponse(TypedDict, total=False):
    searchParameters: Dict[str, Union[str, int, bool]]
    knowledgeGraph: Optional[KnowledgeGraph]
    organic: List[SearchResult]
    peopleAlsoAsk: Optional[List[PeopleAlsoAsk]]
    relatedSearches: Optional[List[RelatedSearch]]


class ScholarResult(TypedDict):
    title: str
    link: str
    publicationInfo: str
    snippet: str
    year: Union[int, str]
    citedBy: int


class ScholarResponse(TypedDict):
    searchParameters: Dict[str, Union[str, int, bool]]
    organic: List[ScholarResult]


class WebpageContentResponse(TypedDict, total=False):
    url: str
    text: str
    markdown: str
    metadata: Dict[str, Union[str, int, bool]]
    credits: int


# ── Google "goto" links (/resolve) ────────────────────────────────────────────
# Since 2026-10-30 Google may return result links as google.com/goto?url=...
# redirects instead of real URLs (Serper resolves only the top 3). Serper's
# free /resolve endpoint takes the whole search response and returns it with
# real URLs; if some links aren't ready it includes ``retryAfter`` (seconds).
# See https://serper.dev/google-links. When every link is already real (the
# usual case), no /resolve call is made.
SERPER_RESOLVE_URL = "https://google.serper.dev/resolve"
RESOLVE_MAX_CALLS = int(os.getenv("SERPER_RESOLVE_MAX_CALLS", 4))
RESOLVE_MAX_WAIT_S = float(os.getenv("SERPER_RESOLVE_MAX_WAIT_S", 120))
RESOLVE_TIMEOUT_S = float(os.getenv("SERPER_RESOLVE_TIMEOUT_S", 90))
_GOOGLE_GOTO_RE = re.compile(r"^https?://(?:www\.)?google\.[a-z.]+/goto\?", re.I)


def is_google_goto_link(link: object) -> bool:
    """True if *link* is an unresolved Google redirect (google.com/goto?url=...)."""
    return isinstance(link, str) and bool(_GOOGLE_GOTO_RE.match(link))


def count_google_goto_links(obj: object) -> int:
    """Count unresolved Google goto links anywhere in a (nested) response."""
    if isinstance(obj, dict):
        return sum(count_google_goto_links(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_google_goto_links(v) for v in obj)
    return 1 if is_google_goto_link(obj) else 0


def _strip_google_goto_links(obj: object) -> object:
    """Drop list entries (results, sitelinks, PAA items) whose ``link`` is still a
    goto redirect, and any other string field holding one. Such links can't be
    checked by the clean-room URL filter or fetched, so they are not shown."""
    if isinstance(obj, dict):
        return {
            k: _strip_google_goto_links(v)
            for k, v in obj.items()
            if not is_google_goto_link(v)
        }
    if isinstance(obj, list):
        return [
            _strip_google_goto_links(v)
            for v in obj
            if not (isinstance(v, dict) and is_google_goto_link(v.get("link")))
            and not is_google_goto_link(v)
        ]
    return obj


def resolve_google_links(result: dict, api_key: str) -> dict:
    """Return *result* with Google goto links replaced by real URLs via /resolve.

    No-op (no HTTP call) when the response has no goto links. Honors
    ``retryAfter`` up to RESOLVE_MAX_CALLS calls / RESOLVE_MAX_WAIT_S seconds of
    waiting. Errors are logged and the best response so far is returned; the
    caller decides what to do with any links that are still unresolved.
    """
    pending = count_google_goto_links(result)
    if not pending:
        return result
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    waited = 0.0
    for call in range(1, RESOLVE_MAX_CALLS + 1):
        logger.info("Serper /resolve call %d: %d goto link(s) pending", call, pending)
        try:
            resp = requests.post(
                SERPER_RESOLVE_URL, headers=headers, json=result, timeout=RESOLVE_TIMEOUT_S
            )
            if resp.status_code != 200:
                logger.warning("Serper /resolve failed (%s): %s", resp.status_code, resp.text[:200])
                return result
            resolved = resp.json()
        except (requests.exceptions.RequestException, ValueError) as e:
            logger.warning("Serper /resolve error: %s", e)
            return result
        retry_after = resolved.pop("retryAfter", None)
        result = resolved
        pending = count_google_goto_links(result)
        if not pending:
            return result
        if not retry_after or call == RESOLVE_MAX_CALLS:
            break
        delay = float(retry_after)
        if waited + delay > RESOLVE_MAX_WAIT_S:
            break
        logger.info("Serper /resolve: %d link(s) not ready; retrying in %.0fs", pending, delay)
        time.sleep(delay)
        waited += delay
    logger.warning("Serper /resolve: %d goto link(s) still unresolved", pending)
    return result


class _UnresolvedGoogleLinks(Exception):
    """Raised inside the cached search so partly-unresolved results aren't cached."""

    def __init__(self, result: dict):
        super().__init__("unresolved Google goto links")
        self.result = result


def search_serper(
    query: str,
    gl: str = "us",
    hl: str = "en",
    search_type: str = "search",  # Can be "search", "places", "news", "images"
    page: Optional[int] = None,  # Page number (1-indexed).
    api_key: str = None,
) -> SearchResponse:
    """Serper web search with real result URLs (see ``_search_serper_resolved``).

    Fully resolved responses are cached. If some Google goto links still can't
    be resolved, those entries are dropped and the response is returned
    uncached, so a later identical search tries /resolve again.
    """
    try:
        return _search_serper_resolved(
            query=query, gl=gl, hl=hl, search_type=search_type, page=page, api_key=api_key
        )
    except _UnresolvedGoogleLinks as e:
        stripped = _strip_google_goto_links(e.result)
        # Lets the client's pagination tell "page shrank because links were
        # dropped" apart from "Google ran out of results" (tool_execution.py).
        stripped["unresolvedLinksDropped"] = (
            len(e.result.get("organic", [])) - len(stripped.get("organic", []))
        )
        logger.warning(
            "Serper search %r page %s: dropped unresolved goto links; %d organic result(s) kept",
            query[:50], page or 1, len(stripped.get("organic", [])),
        )
        return stripped


@cached()
def _search_serper_resolved(
    query: str,
    gl: str = "us",
    hl: str = "en",
    search_type: str = "search",  # Can be "search", "places", "news", "images"
    page: Optional[int] = None,  # Page number (1-indexed).
    api_key: str = None,
) -> SearchResponse:
    """
    Search using Serper.dev API for general web search.
    Fetches a single page of results. If page is None or 1, fetches page 1 (no page parameter).
    If page > 1, includes the page parameter in the request.
    Google goto redirect links are resolved to real URLs via /resolve.

    Args:
        query: Search query string
        gl: Country code to boosts search results whose country of origin matches the parameter value (default: us)
        hl: Host language of user interface (default: en)
        search_type: Type of search to perform (default: "search")
                    Options: "search", "places", "news", "images"
        page: Optional page number (1-indexed). If None or 1, fetches page 1 without page parameter.
        api_key: Serper API key (if not provided, will use SERPER_API_KEY env var)

    Returns:
        SearchResponse containing:
        - searchParameters: Dict with search metadata
        - knowledgeGraph: Optional knowledge graph information
        - organic: List of organic search results
        - peopleAlsoAsk: Optional list of related questions
        - relatedSearches: Optional list of related search queries
    """
    if not api_key:
        import os

        api_key = os.getenv("SERPER_API_KEY")
        if not api_key:
            raise ValueError(
                "SERPER_API_KEY environment variable is not set or api_key parameter not provided"
            )

    url = "https://google.serper.dev/search"
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}

    # Build payload: page 1 (or None) doesn't include page parameter, page > 1 does
    payload_dict = {"q": query, "gl": gl, "hl": hl, "type": search_type}
    if page is not None and page > 1:
        payload_dict["page"] = page
    
    payload = json.dumps(payload_dict)
    page_num = page if page is not None else 1
    logger.debug(f"Serper API request (page {page_num}): query='{query[:50]}...', gl={gl}, hl={hl}")

    try:
        response = requests.post(url, headers=headers, data=payload)
        if response.status_code != 200:
            raise Exception(
                f"API request failed with status {response.status_code}: {response.text}"
            )
        result = response.json()
    except requests.exceptions.RequestException as e:
        raise Exception(f"Error performing Serper search: {str(e)}")

    # /resolve wants the full, unmodified search response.
    result = resolve_google_links(result, api_key)

    organic = result.get("organic", [])
    logger.debug(f"Serper API returned {len(organic)} results for page {page_num}")

    trimmed = {
        "searchParameters": result.get("searchParameters", {}),
        "organic": organic,
        "knowledgeGraph": result.get("knowledgeGraph"),
        "peopleAlsoAsk": result.get("peopleAlsoAsk", []),
        "relatedSearches": result.get("relatedSearches", []),
    }
    if count_google_goto_links(trimmed):
        raise _UnresolvedGoogleLinks(trimmed)
    return trimmed


@cached()
def search_serper_scholar(
    query: str,
    num_results: int = 10,
    api_key: str = None,
) -> ScholarResponse:
    """
    Search academic papers using Serper.dev Scholar API.

    Args:
        query: Academic search query string
        num_results: Number of results to return (default: 10)
        api_key: Serper API key (if not provided, will use SERPER_API_KEY env var)

    Returns:
        ScholarResponse containing:
        - organic: List of academic paper results with:
            - title: Paper title
            - link: URL to the paper
            - publicationInfo: Author and publication details
            - snippet: Brief excerpt from the paper
            - year: Publication year
            - citedBy: Number of citations
    """
    if not api_key:
        import os

        api_key = os.getenv("SERPER_API_KEY")
        if not api_key:
            raise ValueError(
                "SERPER_API_KEY environment variable is not set or api_key parameter not provided"
            )

    url = "https://google.serper.dev/scholar"

    payload = json.dumps({"q": query, "n_results": num_results})

    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}

    try:
        response = requests.post(url, headers=headers, data=payload)

        if response.status_code != 200:
            raise Exception(
                f"API request failed with status {response.status_code}: {response.text}"
            )

        return response.json()

    except requests.exceptions.RequestException as e:
        raise Exception(f"Error performing Serper scholar search: {str(e)}")


@cached()
def fetch_webpage_content(
    url: str,
    include_markdown: bool = True,
    api_key: str = None,
) -> WebpageContentResponse:
    """
    Fetch the content of a webpage using Serper.dev API.

    Args:
        url: The URL of the webpage to fetch
        include_markdown: Whether to include markdown formatting in the response (default: True)
        api_key: Serper API key (if not provided, will use SERPER_API_KEY env var)

    Returns:
        WebpageContentResponse containing:
        - text: The webpage content as plain text
        - markdown: The webpage content formatted as markdown (if include_markdown=True)
        - metadata: Additional metadata about the webpage
    """
    if not api_key:
        import os

        api_key = os.getenv("SERPER_API_KEY")
        if not api_key:
            raise ValueError(
                "SERPER_API_KEY environment variable is not set or api_key parameter not provided"
            )

    scrape_url = "https://scrape.serper.dev"

    payload = json.dumps({"url": url, "includeMarkdown": include_markdown})

    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}

    try:
        response = requests.post(scrape_url, headers=headers, data=payload)

        if response.status_code != 200:
            raise Exception(
                f"API request failed with status {response.status_code}: {response.text}"
            )

        data = response.json()
        data["url"] = url
        return data

    except requests.exceptions.RequestException as e:
        raise Exception(f"Error fetching webpage content: {str(e)}")
    except json.JSONDecodeError as e:
        raise Exception(f"Error parsing API response: {str(e)}")


# Example usage:
if __name__ == "__main__":
    # Regular search example
    try:
        results = search_serper("who is the president of the united states", num_results=20)
        print("Regular Search Results:")
        print(f"Found {len(results.get('organic', []))} results")
        if "knowledgeGraph" in results:
            print(f"Knowledge Graph: {results['knowledgeGraph']['title']}")
        print()
    except Exception as e:
        print(f"Search error: {e}")

    # Scholar search example
    try:
        scholar_results = search_serper_scholar(
            "attention is all you need", num_results=20
        )
        print("Scholar Search Results:")
        print(f"Found {len(scholar_results.get('organic', []))} academic papers")
        for paper in scholar_results.get("organic", [])[:2]:
            print(
                f"- {paper['title']} ({paper['year']}) - Cited by: {paper['citedBy']}"
            )
        print()
    except Exception as e:
        print(f"Scholar search error: {e}")
