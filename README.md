# VERITAS

A contradiction-aware research agent. Most research agents launder disagreement
between sources into fake consensus. VERITAS extracts atomic claims from a
corpus, canonicalizes equivalent claims across sources, and builds a claim graph
whose edges are supports/refutes relations — so questions can be answered by
**surfacing** disagreement with evidence rather than averaging it away.

**Phase 1 (complete)** is the data and claim layer. It ships a frozen artifact
(`artifacts/graph.v1.json`) with claim nodes populated and edges deliberately
empty, behind the frozen contract in [`veritas/contracts`](veritas/contracts/).

**Phase 2 (in progress)** consumes that contract without modifying Phase 1:
relation classification, contradiction typology, credibility, synthesis,
verification, abstention. See [Phase 2 status](#phase-2-status) — it states
plainly which milestones are measured and which are built but unexecuted.

Read [HANDOFF.md](HANDOFF.md) first if you are building against Phase 1.

Every Phase 1 number in this file was measured on config hash `5af931a259e49bf8`.
Nothing here is estimated, and anything not yet measured is labelled as such
rather than given a plausible-looking figure.

## Phase 1 status

| Milestone | Scope | State |
|---|---|---|
| M1 | Scaffold, Settings, CLI, LLM client w/ cache + cost trace, contracts | ✅ |
| M2 | Ingest & structure-aware chunking with exact offsets | ✅ |
| M3 | Hybrid retrieval + measured metrics table | ✅ |
| M4 | Claim extraction with span alignment | ✅ code complete; graph built with the rule extractor (no API credentials in this environment) |
| M5 | Canonicalization into ClaimNodes | ✅ |
| M6 | Evaluation harness + hand-labeled gold sets | ✅ |
| M7 | Handoff artifacts, `make verify-handoff`, HANDOFF.md | ✅ |

## Quickstart

```bash
uv sync
make all              # ingest → index → extract → canonicalize → graph → fixture → eval
make verify-handoff   # 129 contract tests + graph validation
```

## Corpus

**383 documents** across **10 live nutrition-science controversies** — saturated
fat and CVD, vitamin D supplementation, dietary sodium (the J-curve), red and
processed meat, low-carb vs low-fat, intermittent fasting, omega-3, non-nutritive
sweeteners, dietary cholesterol, coffee. Real disagreement, not a settled field.

Fetched live from Europe PMC, stored verbatim. Credibility variance is deliberate
— Phase 2's credibility scoring has nothing to learn from a corpus where every
document is a Cochrane review:

| Tier | Documents |
|---|---|
| peer_reviewed (RCTs, reviews, meta-analyses) | 171 |
| other (editorials, letters, comments) | 113 |
| preprint | 59 |
| news | 40 |

Balanced across topics (32–42 documents each). 807 chunks, 1,972 claims,
1,872 claim nodes.

## The invariant

```python
document.text[span.start_char : span.end_char] == span.text   # exactly
```

**Measured: 1,972 / 1,972 evidence spans exact. 100%. Zero violations.**

Also asserted by a property test over 1,000 random spans from the real corpus,
and by `hypothesis` over generated text with CRLF, combining marks, and
astral-plane characters. Phase 2 can only quote evidence honestly if offsets are
byte-exact, so documents are stored verbatim and never lossy-cleaned.

## Measured results

### Retrieval — 60 hand-labeled queries

| Configuration | recall@10 | recall@50 | nDCG@10 | MRR |
|---|---|---|---|---|
| BM25 | 0.7851 | 0.9757 | 0.7601 | 0.9347 |
| Dense (`bge-base-en-v1.5`) | 0.8626 | 0.9896 | 0.8243 | 0.9222 |
| **Hybrid RRF** | **0.8814** | **0.9896** | **0.8385** | **0.9639** |
| Hybrid RRF + cross-encoder rerank | 0.8172 | 0.9618 | 0.7677 | 0.9074 |

Hybrid fusion beats either retriever alone on every metric. **Cross-encoder
reranking measured worse, so it is off by default** — the reranker itself is
sound (it scores relevant passages far above irrelevant ones on a direct probe),
but it optimizes passage-level answerhood while these labels are document-level
topical relevance. Set `VERITAS_USE_RERANKER=true` to re-enable.

### Extraction — 40 hand-annotated documents

| Extractor | P | R | F1 | unresolved refs | qualifier coverage |
|---|---|---|---|---|---|
| rule (both instructions on) | 0.6146 | 0.6961 | 0.6528 | **0.0000** | **0.3770** |
| — without decontextualization | 0.6146 | 0.6961 | 0.6528 | 0.0794 | 0.3770 |
| — without qualifier extraction | 0.6146 | 0.6961 | 0.6528 | 0.0000 | 0.0000 |
| — without either | 0.6146 | 0.6961 | 0.6528 | 0.0794 | 0.0000 |

P/R/F1 is identical across ablations by construction: scoring is sentence-level
detection, and neither instruction changes *which* sentences are found — they
change the claim text and the qualifier dict. The last two columns are where
they actually bite.

- **Span fidelity: 100.0%** (1,972/1,972)
- **Cost: $0.00** — artifacts built with the rule extractor; no LLM calls made
- **Latency: ~0.001 s/document** (0.27 s for the full corpus)

### Clustering — 300 hand-labeled claim pairs

| Metric | Value |
|---|---|
| B-cubed precision | 0.1562 |
| B-cubed recall | 0.3333 |
| B-cubed F1 | 0.2128 |
| **Over-merge rate** | **0.0947** |

**Over-merge rate** = of pairs labeled genuinely different, the fraction the
clusterer merged. Reported separately from B-cubed because a clusterer can post
a respectable F1 while collapsing exactly the pairs that carry the disagreement.

| Stratum | pairs | over-merge |
|---|---|---|
| very_high_sim (≥0.93) | 20 | 0.4444 |
| high_sim (0.85–0.93) | 70 | 0.2623 |
| mid_sim | 40 | 0.0263 |
| qualifier_differs | 60 | 0.0339 |
| **polarity_differs** | 40 | **0.0000** |
| random_far | 70 | 0.0000 |

A claim and its own negation are never merged — 0.0000 across 40 adversarial pairs.

**Clustering quality is poor and the cause is upstream.** The rule extractor
emits sentence fragments that are near-identical in embedding space but distinct
as claims. Fixing extraction is the highest-leverage change; do not tune
thresholds first. See [HANDOFF.md §5](HANDOFF.md).

### What the qualifier gate refused to merge

| Blocked by | Count |
|---|---|
| `claim_type_differs` | 2,132 |
| `polarity_differs` | 659 |
| `qualifier_conflict:effect_size` | 639 |
| `qualifier_conflict:dose` | 100 |
| `qualifier_conflict:population` | 97 |
| `qualifier_conflict:timeframe` | 11 |

Each is a contradiction that survived instead of being averaged away.

## Layout

```
veritas/
├── contracts/        # THE FROZEN HANDOFF — Phase 2 imports only from here
│   ├── models.py         Source, Document, Chunk, EvidenceSpan, RawClaim,
│   │                     ClaimNode, ClaimEdge, ClaimGraph
│   ├── enums.py          closed vocabularies (Literal + runtime tuples)
│   ├── ids.py            deterministic content-derived IDs
│   ├── services.py       RetrievalService Protocol
│   ├── serialization.py  canonical byte-identical JSON
│   └── invariants.py     executable invariant checks
├── config.py         single typed Settings + config_hash
├── cli.py            ingest|index|extract|canonicalize|build-graph|eval|fixture|verify
├── store.py          SQLite repository, returns contract models
├── llm/              the one LLM seam: disk cache + JSONL cost trace + pricing
├── ingest/           Europe PMC client, topic plan, loaders
├── chunking/         structure-aware splitter (exact offsets by construction)
├── retrieval/        BM25 + dense + RRF + reranker, RetrievalService impl
├── extraction/       prompts, span alignment, LLM + rule extractors
├── canonicalize/     blocking, equivalence gate, complete-linkage clustering
├── graph/            graph builder + 50-node fixture
├── evaluation/       metrics + three eval suites
└── phase2/           typed stubs raising NotImplementedError
```

## Determinism

Same corpus → byte-identical `graph.json`. Verified two ways: three consecutive
full rebuilds produce identical SHA-256
(`d5274d19875e5f8513c9bfe429247d82d6d39b9e68e1d207defb1158ebc45e80`), and
canonical serialization is identical across processes run under different
`PYTHONHASHSEED` values. Enforced by: content-derived
IDs (no counters, no UUIDs), sorted-unique ID lists and 6dp-rounded confidences at
model construction, `sort_keys=True` canonical JSON, seeded RNGs, and a disk-cached
LLM layer keyed on `sha256(model + prompt + params)`.

Ingestion hits the live Europe PMC API, so re-ingesting will not reproduce the
same corpus — the literature moves. Everything downstream of a fixed corpus is
byte-identical.

## Quality gates

```bash
make check        # ruff + mypy (strict on contracts) + 132 tests
```

`mypy --strict` is enforced on `veritas/contracts/` only — it is the frozen
handoff surface.

## Phase 2 status

Phase 2 consumes the frozen contract and does not modify Phase 1. Every
milestone below is either **measured** (a number produced by a real run, with the
command that produces it) or **unexecuted** (code written and unit-tested against
fakes, but never run against a live model). The distinction is stated per
milestone rather than blurred, because an unexecuted pipeline that reports
plausible numbers is exactly the failure this project exists to avoid.

**No `ANTHROPIC_API_KEY` is available in the development environment.** That
blocks live execution of every LLM-dependent path: the LLM and hybrid relation
classifiers, LLM typology fallback, synthesis, verification, and the calibration
data that abstention needs. Those are marked unexecuted below. Nothing in this
README reports a number for them.

| Milestone | State | Headline numbers |
|---|---|---|
| M1 blocking | measured (reduction) / in flight (recall) | 84.6× candidate reduction |
| M2 relations (a) NLI | built, runs locally | — |
| M2 relations (b) LLM, (c) hybrid | **unexecuted** — needs API key | — |
| M3 typology | measured (rules) | 9.12% downgrade rate, 56.3% undetermined |
| M4 credibility | measured | 364 sources scored, mean 0.545 |
| M4 independence | measured, **weak** | over-count factor 1.0 — see caveat |
| M5 synthesis | **unexecuted**; fidelity checker measured | — |
| M6 verifier | **unexecuted** — needs API key | — |
| M7 abstention | built; calibration verified on synthetic data | — |
| M8 hand-labelling | not started | — |
| M9 API + viewer | not started | — |

### M1 — edge candidate blocking

Exhaustive pairwise classification over 1,545 eligible nodes would be 1,192,740
pairs. A four-lane union blocker (kNN, polarity opposition, qualifier conflict,
numeric/lexical overlap) proposes 14,093.

```bash
uv run veritas2 candidates
```

| Metric | Value |
|---|---|
| All pairs (after fragment quarantine) | 1,192,740 |
| Candidates proposed | 14,093 |
| **Reduction factor** | **84.6×** |
| Eligible nodes | 1,545 (327 fragments quarantined) |

Per-lane contribution, showing that three of the four lanes are nearly redundant
with the kNN backbone:

| Lane | Pairs proposed | Unique contribution |
|---|---|---|
| kNN | 13,415 | 12,132 |
| polarity | 1,596 | 452 |
| lexical | 227 | 198 |
| qualifier | 162 | 28 |

Blocking **recall** — the fraction of truly non-neutral pairs the blocker
retains, measured against exhaustive NLI classification of a 200-node subgraph —
is still running and is not reported here. It will not be reported until it is
measured.

### M3 — contradiction typology

```bash
uv run veritas2 typology-eval
```

Typed over all 14,093 candidate pairs using structured signals only (no LLM):

| Type | Count | Share |
|---|---|---|
| undetermined | 7,936 | 56.3% |
| direct_negation | 1,844 | 13.1% |
| **scope_mismatch** (downgrade) | **1,285** | **9.1%** |
| methodological | 1,206 | 8.6% |
| temporal_drift | 944 | 6.7% |
| numeric_disagreement | 878 | 6.2% |

**Downgrade rate: 9.12%.** `scope_mismatch` is checked *first*, before polarity
and before magnitude, because it is the only rule that suppresses a finding: two
claims about different populations are compatible, and reporting them as a
conflict manufactures disagreement rather than surfacing it. Checked later, every
scope mismatch with opposing polarity would be recorded as a real contradiction.

Two caveats, both material:

- This is over *candidate* pairs, not confirmed contradictions. The graph has no
  edges until M2 runs, so the denominator is "pairs the blocker proposed", not
  "pairs that actually conflict". The rate will be restated once edges exist.
- 56.3% are undetermined — the rules are silent and would escalate to the LLM
  fallback, which is unexecuted. The rules type well under half the pairs.

### M4 — source credibility

```bash
uv run veritas2 credibility
```

Every score decomposes into five named features with stated weights
(`source_type` 0.45, `citations` 0.20, `recency` 0.15, `venue` 0.10,
`corroboration` 0.10). No opaque LLM score: the output shows each feature's
contribution, so a ranking you disagree with can be traced to the feature that
caused it.

| Source type | Count | Mean score |
|---|---|---|
| peer_reviewed | 169 | 0.638 |
| preprint | 59 | 0.509 |
| other | 96 | 0.447 |
| news | 40 | 0.445 |

Mean across all 364 sources: 0.545.

**Independence — a weak result, reported as weak.** The correlated-source
handling reports an over-count factor of 1.0: zero correlation clusters found.
That number is true but nearly meaningless as validation, because two of the
three signals cannot fire on this corpus at all — Phase 1 leaves
`Source.publisher` unset on all 364 records, and nothing records "this article is
about that paper", so `same_publisher` and `shared_doi` are structurally dead.
The third signal ran correctly and found nothing: all 362 DOIs are distinct and
the highest title Jaccard in the corpus is 0.632.

The interesting part is what that 0.632 pair turned out to be — see below.

### The most interesting failure mode

The two most similar titles in the corpus are two separate papers both reporting
**post hoc analyses of the same trial** (MAVIDOS): different DOIs, different
outcomes, different author orderings, one cohort of participants.

They are not independent evidence. If both contribute claims that agree, a
belief aggregator counting sources will read one trial as two confirmations. My
independence module counts them twice, and every signal it implements says they
are unrelated — different DOIs, no shared publisher (none recorded), title
Jaccard 0.632 against a 0.85 threshold.

Lowering the threshold does not fix this. Those titles are only similar because
both describe vitamin D and bone outcomes; plenty of genuinely independent
studies in this corpus would score similarly, so a threshold low enough to catch
this pair would merge unrelated trials and destroy real corroboration — the
failure mode that is worse, since it silently deletes evidence rather than
double-counting it.

The real lesson is that I modelled the wrong correlation structure. I built for
**syndication** — five outlets reprinting one story — because that is the
canonical example in the literature. On a corpus of clinical literature the
dominant correlation is **shared cohort**: multiple publications mining one
trial, one registry, one longitudinal study. Detecting it needs trial
registration IDs or cohort identifiers, which Phase 1 does not extract. So the
module solves a real problem that this corpus does not have, while missing the
one it does — and it took looking at the actual data to notice, because the
summary statistic (over-count factor 1.0) looked like success.

### Running Phase 2

Every command below runs without an API key.

```bash
uv run veritas2 config          # resolved settings + config hash
uv run veritas2 candidates      # M1 blocking + reduction factor
uv run veritas2 blocking-eval   # M1 recall vs exhaustive NLI oracle (slow)
uv run veritas2 typology-eval   # M3 downgrade rate
uv run veritas2 credibility     # M4 scores + independence report
```

`make phase2` runs the three fast ones together.

### M9 — claim-graph viewer

```bash
uv sync --extra api
make serve      # http://127.0.0.1:8000
```

A single-page viewer over the graph: search claims, open one, see its
qualifiers, its sources, and its nearest neighbours by embedding distance. The
browsing endpoints (`/claims`, `/sources`, `/topics`, `/health`) are read-only
and need no model.

The relations panel currently reads "no edges yet" for every claim, which is
correct — M2 has not been run against this graph. `/ask` returns 503 without
credentials rather than degrading to a plausible-sounding answer.

One deliberate note in the UI: neighbour lists show embedding similarity, and
the viewer says in plain text that similarity is not agreement. Two claims can
be near-identical in wording and directly contradict each other; only an edge
asserts a relation. A viewer that shows a ranked neighbour list without saying
so invites exactly the misreading this project exists to prevent.

`blocking-eval` runs ~80,000 NLI forward passes and needs roughly 1 GB resident.
On a memory-pressured machine it will land in uninterruptible page-wait and make
no progress at all — the default batch size is 32 for that reason, not for
throughput (batch 128 is faster in isolation and unusable under pressure).

## License

Not yet chosen.
