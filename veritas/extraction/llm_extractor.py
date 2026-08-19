"""LLM-backed claim extraction through the single `LLMClient` seam."""

import json
from typing import Any

from veritas.contracts import Document
from veritas.extraction.base import CandidateClaim
from veritas.extraction.prompts import (
    CLAIM_SCHEMA,
    build_system_prompt,
    build_user_prompt,
)
from veritas.llm.client import LLMClient, LLMRefusal
from veritas.logging import get_logger

log = get_logger(__name__)

_VALID_TYPES = {
    "causal",
    "correlational",
    "quantitative",
    "definitional",
    "predictive",
    "normative",
}


class LlmClaimExtractor:
    """Extracts claims with an LLM. Every call is cached and cost-traced."""

    def __init__(
        self,
        client: LLMClient,
        *,
        decontextualize: bool = True,
        qualifiers: bool = True,
    ) -> None:
        self.client = client
        self.decontextualize = decontextualize
        self.qualifiers = qualifiers
        # The name records the ablation configuration, so a graph built with
        # decontextualization off is self-describing in build_metadata.
        suffix = "" if (decontextualize and qualifiers) else (
            f"-{'d' if decontextualize else 'nod'}{'q' if qualifiers else 'noq'}"
        )
        self.name = f"llm{suffix}"
        self._system = build_system_prompt(
            decontextualize=decontextualize, qualifiers=qualifiers
        )

    def extract(self, document: Document, title: str) -> list[CandidateClaim]:
        try:
            response = self.client.complete(
                build_user_prompt(title, document.text),
                system=self._system,
                stage="extract",
                json_schema=CLAIM_SCHEMA,
            )
        except LLMRefusal as exc:
            # A refusal must not look like "this document had no claims".
            log.warning("refusal on %s (%s); document skipped", document.doc_id, exc.category)
            return []

        try:
            payload = response.json()
        except json.JSONDecodeError:
            log.warning("unparseable JSON for %s; document skipped", document.doc_id)
            return []

        return self._parse(payload)

    @staticmethod
    def _parse(payload: Any) -> list[CandidateClaim]:
        if not isinstance(payload, dict):
            return []
        raw_claims = payload.get("claims")
        if not isinstance(raw_claims, list):
            return []

        candidates: list[CandidateClaim] = []
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            claim_type = item.get("claim_type")
            polarity = item.get("polarity")
            if claim_type not in _VALID_TYPES or polarity not in {"affirm", "negate"}:
                continue
            qualifiers = item.get("qualifiers")
            confidence = item.get("confidence", 0.8)
            candidates.append(
                CandidateClaim(
                    text=str(item.get("text", "")),
                    evidence_quote=str(item.get("evidence_quote", "")),
                    claim_type=claim_type,
                    polarity=polarity,
                    qualifiers=qualifiers if isinstance(qualifiers, dict) else {},
                    confidence=float(confidence) if isinstance(confidence, int | float) else 0.8,
                )
            )
        return candidates


__all__ = ["LlmClaimExtractor"]
