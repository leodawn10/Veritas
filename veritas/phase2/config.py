"""Phase 2 settings.

Deliberately a *separate* settings object from `veritas.config.Settings` rather
than fields added to it. Phase 1's Settings is frozen and `extra="forbid"`, and
its `config_hash` is stamped into artifacts that are already shipped — adding
Phase 2 knobs to it would change that hash and invalidate every Phase 1 metric
recorded against it. Phase 2 gets its own prefix (`VERITAS_P2_`) and its own
hash.
"""

import hashlib
import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from veritas.config import REPO_ROOT

_PATH_FIELDS = frozenset({"artifacts_dir", "gold_dir", "cache_dir"})


class Phase2Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VERITAS_P2_",
        env_file=".env",
        extra="forbid",
        frozen=True,
    )

    # --- paths -------------------------------------------------------------
    artifacts_dir: Path = REPO_ROOT / "artifacts" / "phase2"
    gold_dir: Path = REPO_ROOT / "data" / "gold" / "phase2"
    cache_dir: Path = REPO_ROOT / ".cache" / "phase2"

    seed: int = 20260810

    # --- blocking ----------------------------------------------------------
    knn_k: int = Field(default=25, description="Embedding neighbours per node (lane A)")
    knn_min_similarity: float = Field(default=0.70, ge=0.0, le=1.0)
    polarity_lane_k: int = Field(
        default=25,
        description=(
            "Neighbours pulled per negate-polarity node (lane B). Only 125 of "
            "1,872 nodes are negate, but claim/negation pairs are the highest-"
            "value contradiction candidates, so they get a guaranteed lane "
            "rather than relying on kNN to happen to retain them."
        ),
    )
    qualifier_lane_min_shared_terms: int = Field(
        default=3,
        ge=1,
        description=(
            "Salient terms two nodes must share before a qualifier conflict "
            "counts as a contradiction candidate (lane C). At 1 the lane emits "
            "16,699 pairs -- more than the kNN backbone -- because unrelated "
            "claims that both mention 'cholesterol' look like scope mismatches."
        ),
    )
    qualifier_lane_min_jaccard: float = Field(default=0.10, ge=0.0, le=1.0)
    lexical_lane_min_shared_numbers: int = Field(default=1, ge=1)
    lexical_lane_min_similarity: float = Field(default=0.45, ge=0.0, le=1.0)
    lexical_lane_max_per_node: int = Field(default=10, ge=1)

    exclude_fragments: bool = Field(
        default=True,
        description=(
            "Quarantine fragment-like nodes (17.5% of the graph on the shipped "
            "artifacts). Phase 1's rule extractor emitted sentence fragments "
            "like 'p = 0.026) and LDL-cholesterol (-0.4 mmol/L' which are "
            "near-identical in embedding space and generate nonsense edges. "
            "Reported as an ablation both ways rather than silently dropped."
        ),
    )
    hard_topic_filter: bool = Field(
        default=False,
        description=(
            "Restrict candidates to same-topic pairs. OFF by default: measured, "
            "it takes candidates from 18,229 to 9,929 (96x -> 176x reduction) "
            "but costs 46% of candidates, and cross-topic contradictions are "
            "real in this corpus (a marine omega-3 fracture trial is filed "
            "under vitamin_d because it came from the VITAL query). Bad trade "
            "at a recall-critical stage. Kept as an ablation row."
        ),
    )

    # --- NLI ---------------------------------------------------------------
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    nli_batch_size: int = Field(
        default=32,
        description=(
            "Measured in isolation: 123 pairs/s at batch 32, 177 at batch 128. "
            "128 is faster only when the machine has headroom. Benchmarked while "
            "the host sat at 13% free memory with swap nearly full, batch 128 "
            "put the process into uninterruptible page-wait and it made no "
            "progress at all. Throughput measured on an idle machine is not "
            "throughput; 32 is the size that actually finishes."
        ),
    )
    nli_max_length: int = Field(
        default=256,
        description=(
            "Token cap per pair. Claims are single sentences, so 256 truncates "
            "essentially nothing while bounding peak activation memory — which "
            "is what decides whether the exhaustive run completes or thrashes."
        ),
    )
    nli_neutral_band: tuple[float, float] = Field(
        default=(0.35, 0.65),
        description="Confidence band escalated to the LLM in the hybrid (tuned on dev in M2)",
    )

    def result_affecting_fields(self) -> dict[str, object]:
        dumped = self.model_dump(mode="json")
        return {k: v for k, v in sorted(dumped.items()) if k not in _PATH_FIELDS}

    @property
    def config_hash(self) -> str:
        payload = json.dumps(self.result_affecting_fields(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class UnknownPhase2SettingError(ValueError):
    """A `VERITAS_P2_` variable does not name a real setting."""


def load_phase2_settings() -> Phase2Settings:
    """Construct settings, rejecting misspelled overrides.

    Same reasoning as Phase 1: pydantic-settings silently ignores unrecognized
    prefixed variables, and a silently-ignored override makes a run
    unreproducible while the config hash still claims otherwise.
    """
    import os

    prefix = Phase2Settings.model_config["env_prefix"]
    known = {f"{prefix}{name}".upper() for name in Phase2Settings.model_fields}
    unknown = sorted(
        k for k in os.environ if k.upper().startswith(prefix) and k.upper() not in known
    )
    if unknown:
        raise UnknownPhase2SettingError(
            f"unknown {prefix}* environment variable(s): {', '.join(unknown)}"
        )
    return Phase2Settings()


__all__ = ["Phase2Settings", "UnknownPhase2SettingError", "load_phase2_settings"]
