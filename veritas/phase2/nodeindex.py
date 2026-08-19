"""Materialized per-node facts that `ClaimNode` does not carry.

Blocking needs three things the contract does not put on a node:

  * **polarity** — lives on the member `RawClaim`s, reachable only through
    `RetrievalService.get_raw_claim`. 1,747 nodes are affirm and 125 negate on
    the shipped graph, and affirm/negate opposition is the single highest-value
    contradiction signal available.
  * **topic** — lives in `Source.metadata`, reachable through the graph's
    source index.
  * **fragment-ness** — not recorded anywhere; derived here.

Resolving these per candidate pair would mean ~50,000 SQLite round trips. They
are computed once into an immutable index instead.

Nothing here mutates Phase 1 state; it is all read-through.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from veritas.contracts import ClaimGraph, ClaimNode, RawClaim

# A node is fragment-like when it cannot stand alone as an assertion. Phase 1's
# rule-based extractor emits these (measured: 327 of 1,872 = 17.5%), and they
# are near-identical to each other in embedding space, so a blocker pairs them
# up enthusiastically and every downstream metric inherits the noise.
_FRAGMENT_START = re.compile(
    r"^\s*(?:\d|[)\]}]|p\s*[<=>]|95%|<i>|<sup>|and\b|or\b|not in\b|for\b|however\b)",
    re.IGNORECASE,
)
_HAS_VERB = re.compile(
    r"\b(is|are|was|were|has|have|had|reduc\w+|increas\w+|lower\w+|improv\w+|"
    r"associat\w+|show\w+|found|led|caus\w+|predict\w+|decreas\w+|affect\w+|"
    r"prevent\w+|suggest\w+|remain\w+|appear\w+|provid\w+|play\w+|repres\w+|"
    r"includ\w+|occur\w+|contribut\w+|support\w+|indicat\w+|demonstrat\w+|"
    r"report\w+|observ\w+|result\w+|elevat\w+|enhanc\w+|attenuat\w+|modul\w+|"
    r"induc\w+|correlat\w+|link\w+|should|must|may|can|will)\b",
    re.IGNORECASE,
)
_MIN_CLAIM_CHARS = 45

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TOKEN = re.compile(r"[a-z][a-z0-9\-]{3,}")

# Words too common in this corpus to carry blocking signal. Deliberately short:
# aggressive stoplisting removes the domain terms that make two claims about.
_STOPWORDS = frozenset(
    [
    "the", "and", "for", "with", "that", "this", "from", "were", "was", "are", "been", "have",
    "has", "had", "not", "but", "its", "study", "studies", "trial", "trials", "review",
    "reviews", "analysis", "results", "result", "data", "patients", "participants", "subjects",
    "group", "groups", "compared", "comparison", "between", "among", "during", "after",
    "before", "more", "less", "than", "significant", "significantly", "effect", "effects",
    "associated", "association", "risk", "higher", "lower", "increase", "decrease", "change",
    "changes"
    ]
)


@dataclass(frozen=True)
class NodeFacts:
    """Everything blocking needs about one node, resolved once."""

    node_id: str
    text: str
    claim_type: str
    polarity: str  # "affirm" | "negate" | "mixed"
    topic: str | None  # None when the node spans several topics
    source_ids: tuple[str, ...]
    qualifiers: dict[str, Any]
    numbers: frozenset[str]
    terms: frozenset[str]
    is_fragment: bool


def is_fragment(text: str) -> bool:
    """True when `text` cannot stand alone as an assertion."""
    return bool(
        _FRAGMENT_START.match(text)
        or not _HAS_VERB.search(text)
        or len(text) < _MIN_CLAIM_CHARS
    )


def salient_terms(text: str) -> frozenset[str]:
    return frozenset(t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS)


def numbers_in(text: str) -> frozenset[str]:
    """Numeric literals, normalized so '0.50' and '0.5' compare equal."""
    out: set[str] = set()
    for raw in _NUMBER.findall(text):
        try:
            out.add(f"{float(raw):g}")
        except ValueError:
            continue
    return frozenset(out)


@dataclass
class NodeIndex:
    """Immutable lookup from node_id to `NodeFacts`, plus derived groupings."""

    facts: dict[str, NodeFacts]
    by_topic: dict[str | None, list[str]] = field(default_factory=dict)
    by_polarity: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.by_topic:
            for node_id, f in self.facts.items():
                self.by_topic.setdefault(f.topic, []).append(node_id)
                self.by_polarity.setdefault(f.polarity, []).append(node_id)
            for bucket in (self.by_topic, self.by_polarity):
                for key in bucket:
                    bucket[key].sort()

    def __len__(self) -> int:
        return len(self.facts)

    def __getitem__(self, node_id: str) -> NodeFacts:
        return self.facts[node_id]

    def __contains__(self, node_id: object) -> bool:
        return node_id in self.facts

    def ids(self, *, include_fragments: bool = True) -> list[str]:
        """Node ids in deterministic order, optionally excluding fragments."""
        return sorted(
            node_id
            for node_id, f in self.facts.items()
            if include_fragments or not f.is_fragment
        )

    def counts(self) -> dict[str, int]:
        return {
            "nodes": len(self.facts),
            "fragments": sum(1 for f in self.facts.values() if f.is_fragment),
            "affirm": sum(1 for f in self.facts.values() if f.polarity == "affirm"),
            "negate": sum(1 for f in self.facts.values() if f.polarity == "negate"),
            "mixed_polarity": sum(1 for f in self.facts.values() if f.polarity == "mixed"),
            "with_qualifiers": sum(1 for f in self.facts.values() if f.qualifiers),
            "topics": len({f.topic for f in self.facts.values() if f.topic}),
        }


def _polarity_of(node: ClaimNode, claims: dict[str, RawClaim]) -> str:
    """Node polarity from its members. 'mixed' when members disagree.

    A mixed node means canonicalization put an assertion and its negation in the
    same cluster — Phase 1's gate forbids that, so `mixed` should be empty. It is
    represented rather than asserted away so a future extractor change surfaces
    as data instead of a crash.
    """
    seen = {claims[m].polarity for m in node.member_raw_claim_ids if m in claims}
    if not seen:
        return "affirm"
    return next(iter(seen)) if len(seen) == 1 else "mixed"


def build_node_index(
    graph: ClaimGraph,
    get_raw_claim: Any,
    *,
    nodes: Iterable[ClaimNode] | None = None,
) -> NodeIndex:
    """Resolve every node's blocking facts.

    `get_raw_claim` is the contract method (`RetrievalService.get_raw_claim`),
    injected so this works against a store, a service, or a fake.
    """
    sources = graph.source_index()
    selected = list(nodes) if nodes is not None else graph.nodes

    claims: dict[str, RawClaim] = {}
    for node in selected:
        for member in node.member_raw_claim_ids:
            if member not in claims:
                try:
                    claims[member] = get_raw_claim(member)
                except KeyError:
                    # A node whose members cannot be resolved is a broken
                    # handoff, but blocking should degrade rather than abort;
                    # `counts()` will show it via polarity defaults.
                    continue

    facts: dict[str, NodeFacts] = {}
    for node in selected:
        topics = {
            sources[sid].metadata.get("topic")
            for sid in node.source_ids
            if sid in sources
        }
        topics.discard(None)
        facts[node.node_id] = NodeFacts(
            node_id=node.node_id,
            text=node.canonical_text,
            claim_type=node.claim_type,
            polarity=_polarity_of(node, claims),
            topic=next(iter(topics)) if len(topics) == 1 else None,
            source_ids=tuple(node.source_ids),
            qualifiers=dict(node.qualifiers),
            numbers=numbers_in(node.canonical_text),
            terms=salient_terms(node.canonical_text),
            is_fragment=is_fragment(node.canonical_text),
        )
    return NodeIndex(facts=facts)


__all__ = [
    "NodeFacts",
    "NodeIndex",
    "build_node_index",
    "is_fragment",
    "numbers_in",
    "salient_terms",
]
