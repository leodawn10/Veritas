# VERITAS Phase 1 → Phase 2 Handoff

**Contract version `1.1.0`.** Config hash of the shipped artifacts: `5af931a259e49bf8`.

Run this first:

```bash
make verify-handoff
```

It runs 129 contract tests plus graph validation. If it passes, everything below
is something you can rely on.

---

## 1. What you are receiving

| Artifact | What it is |
|---|---|
| `artifacts/graph.v1.json` | The handoff graph. 1,872 nodes, 364 sources, **0 edges**. 1.2 MB. |
| `artifacts/corpus.sqlite` | 383 documents, 383 sources, 807 chunks, 1,972 raw claims, 1,972 evidence spans. |
| `artifacts/index.faiss` | Flat inner-product index over the 807 chunk embeddings (768-dim, `bge-base-en-v1.5`). |
| `artifacts/nodes.faiss` | Same, over the 1,872 claim-node canonical texts. Backs `neighbors_of_claim`. |
| `artifacts/bm25.pkl` | BM25 index over the same chunks. |
| `artifacts/fixtures/mini_graph.json` | **50-node subset, 84 KB.** Develop against this — no corpus, no index, no pipeline run needed. |
| `artifacts/eval_*.json` | Every measured number, with the config hash that produced it. |
| `data/gold/*.json` | The three hand-labeled gold sets. |

`edges` is `[]` by construction and asserted empty before the file is written.
Relation classification is yours.

---

## 2. The contract

`veritas/contracts/` is standalone: stdlib + pydantic only, zero imports from the
rest of the codebase. **Import from there and nowhere else in `veritas`.**

```python
from veritas.contracts import ClaimGraph, ClaimNode, ClaimEdge, RetrievalService, read_graph

graph = read_graph("artifacts/graph.v1.json")
node = graph.node_index()["node_..."]      # node_id -> ClaimNode
source = graph.source_index()["src_..."]   # source_id -> Source
```

### Types

`Source`, `Document`, `Chunk`, `EvidenceSpan`, `RawClaim`, `ClaimNode`, `ClaimEdge`,
`ClaimGraph` — exactly as specified. All are **frozen** (immutable) and
**`extra="forbid"`** (unknown fields raise at load time rather than silently
vanishing).

### The invariant everything rests on

```python
document.text[span.start_char : span.end_char] == span.text   # exactly
```

**Measured: 1,972 / 1,972 spans exact. 100%. Zero violations.** Also verified by
a property test over 1,000 random spans drawn from the real corpus, and by
`hypothesis` over generated text including CRLF, combining marks, and astral-plane
characters.

This is why you can quote evidence to a user honestly. Do not break it.

### Two normalizations applied at construction

These are part of the contract because `graph.json` must be byte-identical
across runs:

- every confidence float is rounded to 6 decimal places;
- every list of IDs (`member_raw_claim_ids`, `source_ids`) is deduplicated and sorted.

Verified: the same graph built in two processes under different `PYTHONHASHSEED`
values produces identical SHA-256.

### The service interface

```python
class RetrievalService(Protocol):
    def search(self, query, k=20, *, filters=None) -> list[Chunk]: ...
    def get_document(self, doc_id) -> Document: ...
    def get_span(self, doc_id, start, end) -> str: ...
    def get_raw_claim(self, raw_claim_id) -> RawClaim: ...      # added in 1.1.0
    def neighbors_of_claim(self, node_id, k=25) -> list[ClaimNode]: ...
```

Concrete implementation: `veritas.retrieval.service.HybridRetrievalService`.

**`get_raw_claim` was added in 1.1.0 and you need it.** A `ClaimNode` carries
`member_raw_claim_ids` as bare strings, but the `EvidenceSpan`s live on the
`RawClaim`. Without this method there is no contract-sanctioned path from a node
to its evidence, so `ClaimEdge.evidence` could not be populated. The node →
evidence walk is:

```python
node = graph.node_index()[node_id]
for raw_id in node.member_raw_claim_ids:
    claim = retrieval.get_raw_claim(raw_id)
    for span in claim.evidence:
        assert retrieval.get_span(span.doc_id, span.start_char, span.end_char) == span.text
```

**Use `neighbors_of_claim` for edge candidates.** 1,872 nodes is 1.75M unordered
pairs; blocking reduces that to ~25 per node.

---

## 3. Where the contradictions actually are

The clustering gate refused these merges on the shipped run — each is a pair of
claims kept apart *so you can find the disagreement between them*:

| Blocked by | Count |
|---|---|
| `claim_type_differs` | 2,132 |
| `polarity_differs` | 659 |
| `qualifier_conflict:effect_size` | 639 |
| `qualifier_conflict:population` | 97 |
| `qualifier_conflict:dose` | 100 |
| `qualifier_conflict:timeframe` | 11 |

`polarity_differs` is the highest-value pool for you: those are claim/negation
pairs that are near-identical as sentences. `qualifier_conflict:effect_size`
pairs are your `numeric_disagreement` candidates; `population` and `dose` are
your `scope_mismatch` candidates.

Node `qualifiers` carry `population`, `dose`, `timeframe`, `effect_size`,
`comparator`, `measurement` where the source stated them. 37.7% of claims carry
at least one. **Use them before calling anything a contradiction** — two claims
disagreeing about different populations is a scope mismatch, not a conflict.

---

## 4. Measured results

Every number below came from a run; none is estimated. Config hash
`5af931a259e49bf8` throughout.

### Retrieval — 60 hand-labeled queries

| Configuration | recall@10 | recall@50 | nDCG@10 | MRR |
|---|---|---|---|---|
| BM25 | 0.7851 | 0.9757 | 0.7601 | 0.9347 |
| Dense (bge-base) | 0.8626 | 0.9896 | 0.8243 | 0.9222 |
| **Hybrid RRF** | **0.8814** | **0.9896** | **0.8385** | **0.9639** |
| Hybrid RRF + cross-encoder rerank | 0.8172 | 0.9618 | 0.7677 | 0.9074 |

**Reranking measured worse and is off by default.** The reranker is not broken —
it scores relevant passages far above irrelevant ones on a direct probe. It
optimizes passage-level answerhood while the gold labels are document-level
topical relevance, so it demotes documents that are *about* a question without
answering it in the retrieved chunk. Re-enable with `VERITAS_USE_RERANKER=true`
if your labels are passage-level.

### Extraction — 40 hand-annotated documents

| Extractor | P | R | F1 | unresolved refs | qualifier coverage | s/doc |
|---|---|---|---|---|---|---|
| rule (both on) | 0.6146 | 0.6961 | 0.6528 | **0.0000** | **0.3770** | 0.001 |
| rule, no decontextualization | 0.6146 | 0.6961 | 0.6528 | 0.0794 | 0.3770 | 0.0008 |
| rule, no qualifiers | 0.6146 | 0.6961 | 0.6528 | 0.0000 | 0.0000 | 0.0005 |
| rule, neither | 0.6146 | 0.6961 | 0.6528 | 0.0794 | 0.0000 | 0.0005 |

P/R/F1 is identical across the ablations **by construction** — the scoring is
sentence-level detection, and neither instruction changes *which* sentences are
detected; they change the claim text and the qualifier dict. The last two
columns are where the ablations actually bite, so they are reported instead of
four identical rows implying the instructions do nothing.

- **Span fidelity: 100.0% (1,972 / 1,972, zero violations).**
- **Cost: $0.00.** The shipped artifacts were built with the rule extractor. No LLM calls were made.
- **Latency: ~0.001 s/document**, 0.27 s for the whole 383-document corpus.

### Clustering — 300 hand-labeled claim pairs

| Metric | Value |
|---|---|
| B-cubed precision | 0.1562 |
| B-cubed recall | 0.3333 |
| B-cubed F1 | 0.2128 |
| **Over-merge rate** | **0.0947** |

Over-merge rate is defined here as: *of pairs I labeled genuinely different, the
fraction the clusterer put in the same node.* Lower is better; it is reported
separately from B-cubed because a clusterer can post a decent F1 while
collapsing exactly the pairs that carry the disagreement.

Per stratum:

| Stratum | pairs | over-merge |
|---|---|---|
| very_high_sim (≥0.93) | 20 | 0.4444 |
| high_sim (0.85–0.93) | 70 | 0.2623 |
| mid_sim (0.70–0.85) | 40 | 0.0263 |
| qualifier_differs | 60 | 0.0339 |
| **polarity_differs** | 40 | **0.0000** |
| random_far | 70 | 0.0000 |

Threshold sweep (`equivalence_threshold`): 0.75 → over-merge 0.109; 0.85 (shipped)
→ 0.095; 0.90 → 0.060; 0.95 → 0.011 with B-cubed F1 collapsing to 0.

---

## 5. Known limitations — read this before trusting anything above

1. **The shipped graph was built by the rule-based extractor, not the LLM.** This
   environment had no Anthropic credentials (`ANTHROPIC_API_KEY` unset, no `ant`
   CLI). The LLM extractor (`veritas/extraction/llm_extractor.py`) is fully
   implemented, prompt-engineered, schema-constrained, disk-cached and cost-traced,
   and unit-tested against a fake SDK — but it has never made a live call. Run
   `veritas extract --extractor llm` with credentials to rebuild.

2. **Clustering quality is poor (B-cubed F1 0.21) and the cause is upstream.**
   The rule extractor emits sentence fragments — `"p <0.05), (SMD (Hedges's g)
   -0.26, 95% CI -0.51, 0.00."` — which are near-identical in embedding space but
   distinct as claims. Fixing extraction is the highest-leverage change available;
   do not tune the clustering thresholds first.

3. **Over-merge is still 0.44 on the highest-similarity band.** One cause was
   found and fixed (see §6); the remainder is the fragment problem above.

4. **Only 15 of 300 gold pairs are labeled "same"** (5%). B-cubed recall over 15
   positives is noisy. The low rate is a real property of this extractor's output,
   not a sampling artifact.

5. **Single annotator.** All three gold sets were labeled by one person (me). No
   inter-annotator agreement is available.

6. **Retrieval labels are within-topic.** A genuinely relevant document filed
   under a different topic is unlabeled and counted as a miss. This depresses
   absolute recall slightly but applies identically to all four configurations.

7. **No blog tier in the corpus.** Europe PMC gives peer-reviewed (171),
   commentary/editorial/letter (113), preprint (59), and news (40) — real
   credibility variance, but the low-rigor end stops at indexed commentary.
   Consumer health blogs are not reachable (the sites tested returned 403/404).

8. **Extraction P/R is measured at sentence granularity**, so it does not score
   atomic decomposition. A sentence correctly split into two claims and a
   sentence left whole both count as one hit.

9. **Documents are abstracts, not full texts.** Median ~1.4 kB. Full-text
   open-access retrieval would change chunking behavior substantially.

10. **`neighbors_of_claim` loads all nodes per call.** Fine at 1,872 nodes;
    cache it if you call it in a tight loop.

---

## 6. Two bugs the evaluation harness caught

Recorded because both were invisible to the tests and only the measurements
exposed them.

**Confidence interval masquerading as effect size.** The qualifier regex matched
the bare percentage in `95% CI`, so two claims reporting `SMD -0.26` and
`SMD -0.30` both recorded `effect_size="95%"`. Identical values meant no
conflict, and two numerically different claims merged — the exact failure this
system exists to prevent. Over-merge on high-similarity pairs was **0.778**
before the fix and **0.444** after. Regression test:
`tests/test_equivalence_adversarial.py::TestConfidenceIntervalIsNotAnEffectSize`.

**Rerank pool truncation.** `search_ids(k=200)` with reranking returned only 50
results, because the pool was hard-capped at `rerank_top_n`. This silently
penalized reranking at depth. Fixed to `max(rerank_top_n, k)`.

---

## 7. Reproducing

```bash
uv sync
make all              # ingest → index → extract → canonicalize → graph → fixture → eval
make verify-handoff
```

`make all` takes ~5 minutes end to end (dominated by embedding 807 chunks and
1,972 claims). Ingestion hits the live Europe PMC API, so a rebuild will not
return a byte-identical corpus — the literature moves. Everything downstream of
a fixed corpus **is** byte-identical: verified by rebuilding `graph.v1.json`
three times and comparing SHA-256
(`d5274d19875e5f8513c9bfe429247d82d6d39b9e68e1d207defb1158ebc45e80`), and
enforced by `tests/test_handoff.py::TestDeterminism`.

`build_metadata` deliberately carries **no wall-clock build time**. An earlier
`built_at: datetime.now()` silently broke the byte-identical guarantee; it is
replaced by `corpus_ingested_at`, which is deterministic for a fixed corpus and
answers the question the field was for — which snapshot of the literature this
graph came from.

### Platform note

`veritas/canonicalize/blocking.py` uses exact NumPy kNN rather than FAISS. On
macOS/ARM, faiss-cpu and PyTorch each link their own `libomp`, and FAISS's
OpenMP-parallel *batch* search segfaults once both are loaded. The documented
workaround (`KMP_DUPLICATE_LIB_OK=TRUE`) is described by the OpenMP runtime as
unsafe and able to "silently produce incorrect results", which is disqualifying
here. At this scale exact NumPy kNN is also faster. FAISS is still used for the
persisted indexes, where only single-query search and index writes happen.

---

## 8. Your stubs

`veritas/phase2/` — five typed signatures, all raising `NotImplementedError`:

| Function | Job |
|---|---|
| `relations.classify_pair(src, dst, retrieval) -> ClaimEdge` | supports / refutes / neutral, plus `contradiction_type` |
| `credibility.score_source(source) -> float` | credibility weight in [0,1] |
| `synthesis.synthesize_answer(question, graph, retrieval) -> Answer` | surface disagreement, don't average it |
| `verification.verify_answer(answer, retrieval) -> Answer` | re-check every cited span |
| `abstention.should_abstain(question, nodes) -> bool` | too thin or too conflicted to answer |

Nothing in Phase 1 imports from `veritas/phase2/`.

### Bumping the contract

`MAJOR` — a field removed/renamed/narrowed, or an invariant dropped.
`MINOR` — an optional field or enum member added.
`PATCH` — docs only, wire format identical.

`assert_valid_handoff()` checks `contract_version` against the running build, so
a mismatch fails loudly at load.
