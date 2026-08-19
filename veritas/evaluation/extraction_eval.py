"""M6 extraction evaluation against the 40-document hand-annotated gold set.

Scoring is at sentence granularity: a gold sentence counts as *found* if some
predicted claim's evidence span overlaps it. This measures whether the extractor
located the assertions a document makes. It deliberately does not score atomic
decomposition — a sentence split into two claims and a sentence kept whole both
count as one hit — because sentence-level annotation cannot adjudicate that.
Atomicity is visible instead in `claims_per_gold_sentence`.

Also reported here: span fidelity (must be 100%), cost, latency, and the two
ablations the spec requires.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from veritas.config import Settings
from veritas.contracts import check_span_roundtrip
from veritas.evaluation.metrics import prf
from veritas.extraction.pipeline import build_extractor
from veritas.extraction.rule_extractor import _LEADING_REFERENCE, _sentence_spans
from veritas.logging import get_logger
from veritas.store import CorpusStore

log = get_logger(__name__)


@dataclass
class DocScore:
    doc_id: str
    true_positive: int
    false_positive: int
    false_negative: int
    predicted_claims: int


def _resolve(suffix: str, all_ids: list[str]) -> str:
    matches = [d for d in all_ids if d.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"doc key {suffix!r} resolved to {len(matches)} documents")
    return matches[0]


def load_extraction_gold(path: Path, store: CorpusStore) -> dict[str, set[int]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    all_ids = [d.doc_id for d in store.iter_documents()]
    return {
        _resolve(key, all_ids): set(indices)
        for key, indices in payload["documents"].items()
    }


def _overlapping_sentences(
    spans: list[tuple[int, int]], start: int, end: int
) -> set[int]:
    """Indices of gold sentences a predicted span touches."""
    return {
        i
        for i, (s_start, s_end) in enumerate(spans)
        if start < s_end and end > s_start
    }


def score_extractor(
    store: CorpusStore,
    settings: Settings,
    gold: dict[str, set[int]],
    extractor_kind: str,
    **flags: bool,
) -> dict[str, Any]:
    extractor = build_extractor(settings, extractor_kind, **flags)
    sources = {s.source_id: s for s in store.iter_sources()}

    scores: list[DocScore] = []
    span_violations: list[str] = []
    all_claims = []
    total_claims = 0

    import time

    from veritas.extraction.base import ground_candidates

    started = time.perf_counter()
    for doc_id, gold_indices in sorted(gold.items()):
        document = store.get_document(doc_id)
        sentences = _sentence_spans(document.text)
        title = sources[document.source_id].title if document.source_id in sources else ""

        candidates = extractor.extract(document, title)
        claims, _ = ground_candidates(
            candidates,
            document,
            document.source_id,
            alignment_threshold=settings.span_alignment_threshold,
            min_confidence=settings.min_extraction_confidence,
        )
        total_claims += len(claims)
        all_claims.extend(claims)

        predicted_indices: set[int] = set()
        for claim in claims:
            for span in claim.evidence:
                span_violations.extend(check_span_roundtrip(span, document.text))
                predicted_indices |= _overlapping_sentences(
                    sentences, span.start_char, span.end_char
                )

        tp = len(predicted_indices & gold_indices)
        fp = len(predicted_indices - gold_indices)
        fn = len(gold_indices - predicted_indices)
        scores.append(DocScore(doc_id, tp, fp, fn, len(claims)))

    elapsed = time.perf_counter() - started

    # Sentence-level P/R/F1 is blind to what decontextualization and qualifier
    # extraction actually change -- they rewrite claim text and populate the
    # qualifiers dict, they do not change which sentences get detected. Measuring
    # the ablations on P/R/F1 alone would report four identical rows and imply
    # the instructions do nothing. These two metrics are where they bite.
    unresolved = sum(
        1 for c in all_claims if _LEADING_REFERENCE.match(c.text) is not None
    )
    with_qualifiers = sum(1 for c in all_claims if c.qualifiers)

    tp = sum(s.true_positive for s in scores)
    fp = sum(s.false_positive for s in scores)
    fn = sum(s.false_negative for s in scores)
    precision, recall, f1 = prf(tp, fp, fn)
    gold_total = sum(len(v) for v in gold.values())

    return {
        "extractor": extractor.name,
        "documents": len(scores),
        "gold_claim_sentences": gold_total,
        "predicted_claims": total_claims,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "claims_per_gold_sentence": round(total_claims / gold_total, 3) if gold_total else 0.0,
        "unresolved_reference_rate": round(unresolved / max(1, total_claims), 4),
        "qualifier_coverage_rate": round(with_qualifiers / max(1, total_claims), 4),
        "span_fidelity_violations": len(span_violations),
        "span_fidelity_pct": 100.0 if not span_violations else round(
            100.0 * (1 - len(span_violations) / max(1, total_claims)), 4
        ),
        "seconds_total": round(elapsed, 3),
        "seconds_per_document": round(elapsed / max(1, len(scores)), 4),
    }


def run_extraction_eval(settings: Settings) -> dict[str, Any]:
    store = CorpusStore(settings.corpus_db)
    try:
        gold = load_extraction_gold(settings.gold_dir / "extraction_gold.json", store)

        # Ablations: the spec requires with/without decontextualization and
        # with/without qualifier extraction, so each instruction's contribution
        # is measured rather than assumed.
        configurations = [
            ("rule", {"decontextualize": True, "qualifiers": True}),
            ("rule", {"decontextualize": False, "qualifiers": True}),
            ("rule", {"decontextualize": True, "qualifiers": False}),
            ("rule", {"decontextualize": False, "qualifiers": False}),
        ]

        results = []
        for kind, flags in configurations:
            log.info("scoring extractor %s %s", kind, flags)
            results.append(score_extractor(store, settings, gold, kind, **flags))

        llm_note = (
            "LLM extractor not evaluated: no Anthropic credentials in this "
            "environment (ANTHROPIC_API_KEY unset). Run "
            "`veritas eval --suite extraction` with credentials to populate."
        )
        try:
            build_extractor(settings, "llm")
            import os

            if os.environ.get("ANTHROPIC_API_KEY"):
                for flags in (
                    {"decontextualize": True, "qualifiers": True},
                    {"decontextualize": False, "qualifiers": True},
                    {"decontextualize": True, "qualifiers": False},
                ):
                    results.append(
                        score_extractor(store, settings, gold, "llm", **flags)
                    )
                llm_note = "LLM extractor evaluated."
        except Exception as exc:
            llm_note = f"LLM extractor not evaluated: {exc}"

        # Corpus-wide span fidelity: every stored span, not a sample.
        violations = 0
        for doc_id, start, end, text in store.all_span_rows():
            if store.get_document_text(doc_id)[start:end] != text:
                violations += 1

        return {
            "config_hash": settings.config_hash,
            "gold_documents": len(gold),
            "llm_status": llm_note,
            "corpus_span_fidelity": {
                "spans_checked": store.counts()["evidence_spans"],
                "violations": violations,
                "exact_pct": 100.0 if violations == 0 else round(
                    100.0 * (1 - violations / max(1, store.counts()["evidence_spans"])), 4
                ),
            },
            "results": results,
        }
    finally:
        store.close()


__all__ = ["load_extraction_gold", "run_extraction_eval", "score_extractor"]
