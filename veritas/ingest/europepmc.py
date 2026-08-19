"""Europe PMC client — the corpus source.

Europe PMC is used because it indexes genuinely contested nutrition literature
across the whole credibility spectrum in one API, with no key required: peer
reviewed trials and reviews, preprints (`SRC:PPR`), science journalism
(`PUB_TYPE:"news"`), and low-rigor commentary (editorials, letters, comments).
That variance is a requirement, not a nicety — Phase 2's credibility scoring has
nothing to learn from a corpus where every document is a Cochrane review.

Abstracts are stored **verbatim**. Europe PMC returns some abstracts with
embedded section labels and HTML entities; those are left exactly as received,
because character offsets index into this text.
"""

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from veritas.logging import get_logger

log = get_logger(__name__)

BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
USER_AGENT = "VERITAS-Phase1/0.1 (research prototype; contact: local)"


@dataclass(frozen=True)
class Record:
    """One Europe PMC result, normalized but not cleaned."""

    ext_id: str
    source: str
    title: str
    abstract: str
    journal: str | None
    year: int | None
    doi: str | None
    pub_types: tuple[str, ...]
    cited_by: int
    is_open_access: bool
    query_topic: str

    @property
    def uri(self) -> str:
        if self.doi:
            return f"https://doi.org/{self.doi}"
        return f"https://europepmc.org/article/{self.source}/{self.ext_id}"


def _get(url: str, *, retries: int = 3, backoff: float = 2.0) -> dict[str, Any]:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                payload: dict[str, Any] = json.loads(response.read().decode("utf-8"))
                return payload
        except Exception as exc:  # network flakiness is expected at this volume
            last = exc
            sleep_for = backoff * (attempt + 1)
            log.warning("europepmc request failed (attempt %d): %s", attempt + 1, exc)
            time.sleep(sleep_for)
    raise RuntimeError(f"europepmc request failed after {retries} attempts: {last}")


def search(query: str, *, page_size: int = 25, topic: str = "") -> list[Record]:
    """Run one Europe PMC query and return records that have a usable abstract."""
    params = urllib.parse.urlencode(
        {"query": query, "format": "json", "pageSize": str(page_size), "resultType": "core"}
    )
    payload = _get(f"{BASE_URL}?{params}")
    results = payload.get("resultList", {}).get("result", [])

    records: list[Record] = []
    for item in results:
        abstract = item.get("abstractText") or ""
        title = item.get("title") or ""
        # An abstract is the document. Without one there is nothing to extract
        # claims from, so a metadata-only hit is dropped rather than stored empty.
        if len(abstract) < 200 or not title:
            continue
        pub_types = item.get("pubTypeList", {}).get("pubType", [])
        if isinstance(pub_types, str):
            pub_types = [pub_types]
        year_raw = item.get("pubYear")
        records.append(
            Record(
                ext_id=str(item.get("id") or item.get("pmid") or ""),
                source=str(item.get("source") or "MED"),
                title=title,
                abstract=abstract,
                journal=item.get("journalTitle") or None,
                year=int(year_raw) if year_raw and str(year_raw).isdigit() else None,
                doi=item.get("doi") or None,
                pub_types=tuple(str(p) for p in pub_types),
                cited_by=int(item.get("citedByCount") or 0),
                is_open_access=(item.get("isOpenAccess") == "Y"),
                query_topic=topic,
            )
        )
    return records


__all__ = ["BASE_URL", "Record", "search"]
