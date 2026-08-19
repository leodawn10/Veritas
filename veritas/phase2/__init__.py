"""Phase 2: relations, credibility, synthesis, verification, abstention.

Consumes Phase 1 through the frozen contract in `veritas.contracts` and never
mutates Phase 1 state. Nothing in Phase 1 imports from this package.

  candidates     M1  edge-candidate blocking (four-lane union)
  nodeindex          side-index of facts `ClaimNode` does not carry
  relations, nli M2  relation classification (NLI, LLM, hybrid)
  typology       M3  contradiction typology, incl. the scope_mismatch downgrade
  credibility    M4  transparent feature-based source scoring
  independence   M4  correlation clusters, so correlated sources count once
  synthesis      M5  answers that report disagreement, plus a numeric-fidelity check
  verification   M6  independent verifier (never the generator)
  abstention     M7  calibrated abstention
"""

from veritas.phase2.candidates import CandidateGenerator, CandidatePair
from veritas.phase2.config import Phase2Settings, load_phase2_settings
from veritas.phase2.credibility import (
    aggregate_belief,
    credibility_for_graph,
    explain_source,
    score_source,
)
from veritas.phase2.independence import independence_map
from veritas.phase2.nodeindex import NodeIndex, build_node_index
from veritas.phase2.relations import (
    HybridRelationClassifier,
    LlmRelationClassifier,
    NliClassifier,
    RelationPrediction,
    classify_pair,
)
from veritas.phase2.synthesis import (
    ContradictionBrief,
    Position,
    Synthesizer,
    build_briefs,
    check_numeric_fidelity,
)
from veritas.phase2.typology import ContradictionTyper, classify_contradiction

__all__ = [
    "CandidateGenerator",
    "CandidatePair",
    "ContradictionBrief",
    "ContradictionTyper",
    "HybridRelationClassifier",
    "LlmRelationClassifier",
    "NliClassifier",
    "NodeIndex",
    "Phase2Settings",
    "Position",
    "RelationPrediction",
    "Synthesizer",
    "aggregate_belief",
    "build_briefs",
    "build_node_index",
    "check_numeric_fidelity",
    "classify_contradiction",
    "classify_pair",
    "credibility_for_graph",
    "explain_source",
    "independence_map",
    "load_phase2_settings",
    "score_source",
]
