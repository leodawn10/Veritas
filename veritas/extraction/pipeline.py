"""Run claim extraction over the corpus and persist grounded claims."""

import time
from dataclasses import dataclass, field

from veritas.config import Settings
from veritas.contracts import RawClaim
from veritas.extraction.base import ClaimExtractor, GroundingReport, ground_candidates
from veritas.logging import get_logger
from veritas.store import CorpusStore

log = get_logger(__name__)


@dataclass
class ExtractionReport:
    extractor: str
    documents: int
    claims: int
    grounding: dict[str, float | int]
    seconds_total: float
    seconds_per_document: float
    claims_per_document: float
    by_claim_type: dict[str, int] = field(default_factory=dict)
    by_polarity: dict[str, int] = field(default_factory=dict)
    documents_with_no_claims: int = 0
    qualifier_coverage: dict[str, float] = field(default_factory=dict)


def extract_corpus(
    store: CorpusStore,
    settings: Settings,
    extractor: ClaimExtractor,
    *,
    limit: int | None = None,
) -> tuple[list[RawClaim], ExtractionReport]:
    sources = {s.source_id: s for s in store.iter_sources()}
    documents = list(store.iter_documents())
    if limit is not None:
        documents = documents[:limit]

    all_claims: list[RawClaim] = []
    total = GroundingReport()
    empty_documents = 0
    started = time.perf_counter()

    for index, document in enumerate(documents, start=1):
        if index % 50 == 0:
            log.info("extracting %d/%d", index, len(documents))
        source = sources.get(document.source_id)
        title = source.title if source else ""
        candidates = extractor.extract(document, title)
        claims, report = ground_candidates(
            candidates,
            document,
            document.source_id,
            alignment_threshold=settings.span_alignment_threshold,
            min_confidence=settings.min_extraction_confidence,
        )
        total.merge(report)
        if not claims:
            empty_documents += 1
        all_claims.extend(claims)

    elapsed = time.perf_counter() - started

    by_type: dict[str, int] = {}
    by_polarity: dict[str, int] = {}
    qualifier_counts: dict[str, int] = {}
    for claim in all_claims:
        by_type[claim.claim_type] = by_type.get(claim.claim_type, 0) + 1
        by_polarity[claim.polarity] = by_polarity.get(claim.polarity, 0) + 1
        for key in claim.qualifiers:
            qualifier_counts[key] = qualifier_counts.get(key, 0) + 1

    n = len(all_claims) or 1
    return all_claims, ExtractionReport(
        extractor=extractor.name,
        documents=len(documents),
        claims=len(all_claims),
        grounding=total.summary(),
        seconds_total=round(elapsed, 2),
        seconds_per_document=round(elapsed / max(1, len(documents)), 4),
        claims_per_document=round(len(all_claims) / max(1, len(documents)), 2),
        by_claim_type=dict(sorted(by_type.items())),
        by_polarity=dict(sorted(by_polarity.items())),
        documents_with_no_claims=empty_documents,
        qualifier_coverage={
            k: round(v / n, 4) for k, v in sorted(qualifier_counts.items())
        },
    )


def build_extractor(settings: Settings, kind: str, **flags: bool) -> ClaimExtractor:
    """Construct an extractor by name. `llm` requires Anthropic credentials."""
    if kind == "rule":
        from veritas.extraction.rule_extractor import RuleClaimExtractor

        return RuleClaimExtractor(**flags)
    if kind == "llm":
        from veritas.extraction.llm_extractor import LlmClaimExtractor
        from veritas.llm.client import AnthropicLLMClient

        return LlmClaimExtractor(AnthropicLLMClient(settings), **flags)
    raise ValueError(f"unknown extractor {kind!r}; expected 'rule' or 'llm'")


__all__ = ["ExtractionReport", "build_extractor", "extract_corpus"]
