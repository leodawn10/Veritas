# VERITAS

**A research agent that surfaces disagreement between sources instead of averaging it into false consensus.**

---

## The problem

Ask a typical RAG system *"is saturated fat bad for you?"* and you get a fluent, balanced-sounding paragraph.

The literature does not contain a balanced-sounding paragraph. It contains a live, unresolved fight: meta-analyses that find no association with cardiovascular mortality, cohort studies that find a clear one, and a decade of methodological argument about why they disagree. Retrieve the top-k chunks, hand them to a language model, and it will smooth all of that into one confident sentence that **no individual study supports**.

That failure is invisible. The answer looks better than an honest one. There is no error message.

VERITAS is built so it cannot do that. It extracts individual claims, tracks which ones actually conflict, and answers by showing the disagreement with evidence attached.

## How it works

```
ingest → chunk → retrieve → extract claims → canonicalize → claim graph
```

1. **Ingest** — 383 abstracts across 10 genuinely contested nutrition topics, pulled live from Europe PMC and stored **verbatim**, never cleaned.
2. **Retrieve** — BM25 and dense embeddings fused with reciprocal rank fusion.
3. **Extract** — atomic claims, each carrying an evidence span with exact character offsets back into the source document.
4. **Canonicalize** — cluster claims that say the same thing into a single node, and **refuse to merge** when their qualifiers disagree.
5. **Graph** — 1,872 claim nodes over 364 sources.

Step 4 is where the design lives. Most pipelines cluster aggressively, because tighter clusters look cleaner. This one treats a wrong merge as the worst possible outcome: two claims that disagree, collapsed into one node, are a contradiction that has been deleted rather than found.

## The invariant everything rests on

```python
document.text[span.start_char : span.end_char] == span.text   # exactly
```

**Measured: 1,972 / 1,972 evidence spans exact. 100%. Zero violations.**

Also asserted by a property test over 1,000 random spans from the real corpus, and by `hypothesis` over generated text containing CRLF line endings, combining marks, and astral-plane characters.

This is the foundation. If offsets drift by even one character, every quote the system shows a user is potentially fabricated. Documents are therefore stored exactly as retrieved and never lossy-cleaned.

## Results

Every number here came from a run, on config hash `5af931a259e49bf8`. Nothing is estimated, and anything not yet measured is labelled as such rather than given a plausible-looking figure.

### Retrieval — 60 hand-labeled queries

| Configuration | recall@10 | recall@50 | nDCG@10 | MRR |
|---|---|---|---|---|
| BM25 | 0.7851 | 0.9757 | 0.7601 | 0.9347 |
| Dense (`bge-base-en-v1.5`) | 0.8626 | 0.9896 | 0.8243 | 0.9222 |
| **Hybrid RRF** | **0.8814** | **0.9896** | **0.8385** | **0.9639** |
| Hybrid RRF + cross-encoder rerank | 0.8172 | 0.9618 | 0.7677 | 0.9074 |

### Clustering — 300 hand-labeled claim pairs

| Metric | Value |
|---|---|
| B-cubed F1 | 0.2128 |
| **Over-merge rate** | **0.0947** |

**Over-merge rate** — of pairs labeled genuinely different, the fraction the clusterer merged — is reported separately from B-cubed precision and recall, because a clusterer can post a respectable F1 while collapsing exactly the pairs that carry the disagreement. It is the metric this system is actually optimizing.

| Stratum | pairs | over-merge |
|---|---|---|
| very_high_sim (≥0.93) | 20 | 0.4444 |
| high_sim (0.85–0.93) | 70 | 0.2623 |
| mid_sim | 40 | 0.0263 |
| qualifier_differs | 60 | 0.0339 |
| **polarity_differs** | 40 | **0.0000** |
| random_far | 70 | 0.0000 |

**A claim and its own negation are never merged — 0.0000 across 40 adversarial pairs.** That is the single result the whole design exists to produce.

### What the qualifier gate refused to merge

| Blocked by | Count |
|---|---|
| `claim_type_differs` | 2,132 |
| `polarity_differs` | 659 |
| `qualifier_conflict:effect_size` | 639 |
| `qualifier_conflict:dose` | 100 |
| `qualifier_conflict:population` | 97 |
| `qualifier_conflict:timeframe` | 11 |

Each row is a disagreement that survived instead of being averaged away.

## Four decisions worth explaining

**Reranking measured worse, so it is off.** A cross-encoder reranker was built, measured, and disabled: recall@10 fell from 0.8814 to 0.8172. The reranker is not broken — on a direct probe it scores relevant passages far above irrelevant ones. It optimizes passage-level answerhood while these gold labels are document-level topical relevance, so it demotes documents that are *about* a question without answering it in the retrieved chunk. It ships disabled with the measurement and the diagnosis recorded, rather than removed or quietly left on.

**A bug the tests could not see.** The qualifier regex matched the bare percentage in `95% CI`, so two claims reporting `SMD -0.26` and `SMD -0.30` both recorded `effect_size="95%"`. Identical values meant no conflict, so two numerically different claims merged — precisely the failure this project exists to prevent. Over-merge on high-similarity pairs was **0.778 before the fix and 0.444 after**. Nothing in the test suite caught it; only the evaluation harness did.

**The independence module solves a problem this corpus doesn't have.** Correlated-source detection was built for *syndication* — five outlets reprinting one story — because that is the canonical example in the literature. On clinical literature the dominant correlation is **shared cohort**: multiple papers mining one trial. The two most similar titles in the corpus turned out to be two separate papers reporting post hoc analyses of the same trial. Different DOIs, different outcomes, one set of participants. Every signal the module implements says they are unrelated. It reports an over-count factor of 1.0, which looks like success and isn't. Catching this needs trial registration IDs, which Phase 1 does not extract. Reported as a weakness rather than a metric.

**An unsafe workaround was refused.** On macOS/ARM, `faiss-cpu` and PyTorch each link their own `libomp`, and FAISS's parallel batch search aborts once both are loaded. The documented escape hatch, `KMP_DUPLICATE_LIB_OK=TRUE`, is described by the OpenMP runtime itself as capable of *"silently producing incorrect results"* — disqualifying for a pipeline whose premise is verifiable output. Blocking uses exact NumPy kNN instead, which at this scale is also faster.

## Determinism

Same corpus in, byte-identical `graph.json` out. Verified two ways: three consecutive full rebuilds produce identical SHA-256, and canonical serialization is identical across processes run under different `PYTHONHASHSEED` values.

Enforced by content-derived IDs (no counters, no UUIDs), sorted-unique ID lists and 6-decimal-rounded confidences applied at model construction, `sort_keys=True` canonical JSON, seeded RNGs, and a disk-cached LLM layer keyed on `sha256(model + prompt + params)`.

An earlier `built_at: datetime.now()` in the build metadata silently broke this. It was replaced by `corpus_ingested_at`, which is deterministic for a fixed corpus and answers the question the field was actually for — which snapshot of the literature this graph came from.

## What is not finished

- **The shipped graph was built by the rule-based extractor, not the LLM.** The LLM extractor is implemented, schema-constrained, disk-cached, cost-traced and unit-tested against a fake SDK — but no credentials were available in this environment, so it has never made a live call.
- **Clustering quality is poor** (B-cubed F1 0.21) and the cause is upstream: the rule extractor emits sentence fragments that are near-identical in embedding space but distinct as claims. Fixing extraction is the highest-leverage change available; thresholds should not be tuned first.
- **The graph has no edges.** Relation classification is Phase 2, and `edges` is `[]` by construction, asserted empty before the file is written.
- **Single annotator.** All three gold sets were labeled by one person. No inter-annotator agreement is available.
- **Documents are abstracts, not full texts** — median ~1.4 kB.
- **Phase 2 synthesis and verification are unexecuted.** The code exists and is unit-tested against fakes; it has never run against a live model. Marked *unexecuted* rather than given a number, because an unexecuted pipeline reporting plausible figures is exactly the failure this project exists to avoid.

## Running it

```bash
uv sync
make all              # ingest → index → extract → canonicalize → graph → fixture → eval
make verify-handoff   # 129 contract tests + graph validation
```

No API key is required. Ingestion, retrieval, rule-based extraction, canonicalization, blocking, contradiction typology, credibility scoring and the graph viewer all run without credentials. Only LLM extraction, answer synthesis and the verifier need one.

**The claim-graph viewer:**

```bash
uv sync --extra api
make serve            # http://127.0.0.1:8000
```

Search claims, open one, see its qualifiers, its sources and its nearest neighbours. The relations panel reads *"no edges yet"* for every claim, which is correct — Phase 2 has not been run against this graph. `/ask` returns 503 without credentials rather than degrading into a plausible-sounding answer.

The viewer states in plain text that neighbour similarity is **not** agreement. Two claims can be near-identical in wording and directly contradict each other; only an edge asserts a relation. A ranked neighbour list shown without that caveat invites exactly the misreading this project exists to prevent.

## Layout

```
veritas/
├── contracts/        # the frozen handoff surface — Phase 2 imports only from here
├── config.py         # single typed Settings + config_hash
├── cli.py            # ingest | index | extract | canonicalize | build-graph | eval
├── store.py          # SQLite repository, returns contract models
├── llm/              # the one LLM seam: disk cache + JSONL cost trace + pricing
├── ingest/           # Europe PMC client, topic plan, loaders
├── chunking/         # structure-aware splitter, exact offsets by construction
├── retrieval/        # BM25 + dense + RRF + reranker
├── extraction/       # prompts, span alignment, LLM and rule extractors
├── canonicalize/     # blocking, equivalence gate, complete-linkage clustering
├── graph/            # graph builder + 50-node development fixture
├── evaluation/       # metrics + three eval suites
└── phase2/           # relations, credibility, synthesis, verification, abstention
```

`mypy --strict` is enforced on `veritas/contracts/` — it is the frozen interface Phase 2 builds against. Quality gates: `make check` runs ruff, mypy and the test suite.

Building against Phase 1? Read [HANDOFF.md](HANDOFF.md) first.

## License

Not yet chosen.
