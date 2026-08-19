"""VERITAS — a contradiction-aware research agent.

Phase 1 (this codebase) builds the data and claim layer: ingestion with
byte-exact provenance, hybrid retrieval, atomic claim extraction with grounded
evidence spans, canonicalization into a claim graph of nodes.

Phase 2 consumes `veritas.contracts` and adds relation classification, source
credibility, answer synthesis, and verification. Its stubs live in
`veritas.phase2`.
"""

__version__ = "0.1.0"
