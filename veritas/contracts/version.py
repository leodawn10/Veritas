"""Contract version. Phase 2 asserts against this."""

CONTRACT_VERSION = "1.1.0"
"""Semantic version of the frozen Phase 1 -> Phase 2 contract.

Bump rules:
  MAJOR — a field is removed, renamed, or its type narrowed; an invariant is
          dropped. Phase 2 code will break.
  MINOR — an optional field or a new enum member is added. Phase 2 code that
          ignores unknown members keeps working.
  PATCH — documentation or validator-message changes only; wire format
          identical.

Changelog:
  1.1.0 — added `RetrievalService.get_raw_claim`. A ClaimNode carries
          `member_raw_claim_ids` but the EvidenceSpans live on the RawClaim, so
          without this Phase 2 had no contract-sanctioned path from a node to
          its evidence. Additive: no data-model change, no wire-format change.
  1.0.0 — initial frozen contract.
"""
