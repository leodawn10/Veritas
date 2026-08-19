"""Single typed settings object for the whole pipeline.

Everything that can change a result lives here, and `config_hash` is committed
alongside every metric so a number in the README can always be traced back to
the configuration that produced it.

Override any field with a `VERITAS_`-prefixed environment variable, or a `.env`
file in the repo root: `VERITAS_LLM_MODEL=claude-sonnet-5`.
"""

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent

# Fields that name a location rather than affect a result. Excluded from
# config_hash so moving the artifacts directory does not invalidate a metric.
_PATH_FIELDS = frozenset(
    {
        "data_dir",
        "artifacts_dir",
        "cache_dir",
        "corpus_db",
        "faiss_index",
        "graph_path",
        "trace_path",
        "gold_dir",
    }
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VERITAS_",
        env_file=".env",
        extra="forbid",
        frozen=True,
    )

    # --- paths -------------------------------------------------------------
    data_dir: Path = REPO_ROOT / "data"
    artifacts_dir: Path = REPO_ROOT / "artifacts"
    cache_dir: Path = REPO_ROOT / ".cache" / "llm"
    corpus_db: Path = REPO_ROOT / "artifacts" / "corpus.sqlite"
    faiss_index: Path = REPO_ROOT / "artifacts" / "index.faiss"
    graph_path: Path = REPO_ROOT / "artifacts" / "graph.v1.json"
    trace_path: Path = REPO_ROOT / "artifacts" / "llm_trace.jsonl"
    gold_dir: Path = REPO_ROOT / "data" / "gold"

    # --- determinism -------------------------------------------------------
    seed: int = 20260810

    # --- models ------------------------------------------------------------
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    llm_model: str = "claude-opus-5"
    llm_max_tokens: int = 8000
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_fallback_enabled: bool = Field(
        default=True,
        description=(
            "Opt into server-side refusal fallback. Claude Opus 5 safety "
            "classifiers can decline a request; without this a decline just stops."
        ),
    )

    # --- chunking ----------------------------------------------------------
    chunk_target_chars: int = 1200
    chunk_overlap_chars: int = 150
    chunk_min_chars: int = 200

    # --- retrieval ---------------------------------------------------------
    bm25_candidates: int = 100
    dense_candidates: int = 100
    rrf_k: int = 60
    rerank_top_n: int = 50
    use_reranker: bool = Field(
        default=False,
        description=(
            "Cross-encoder reranking is OFF by default because it measured worse "
            "than plain RRF fusion on this corpus: recall@10 0.8172 vs 0.8814, "
            "nDCG@10 0.7677 vs 0.8385 (config 757af2f1be849715, 60 gold queries). "
            "The reranker itself is correct -- it scores relevant passages far "
            "above irrelevant ones -- but it optimizes passage-level answerhood "
            "while the gold labels are document-level topical relevance, so it "
            "demotes documents that are about the question without directly "
            "answering it in the retrieved chunk. Set true to re-enable."
        ),
    )

    # --- extraction --------------------------------------------------------
    span_alignment_threshold: float = Field(
        default=0.92,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum fuzzy-match score for aligning a model-quoted evidence "
            "string back into the document. Claims below this are rejected; the "
            "rejection rate is a reported metric, not a swept-under-the-rug detail."
        ),
    )
    min_extraction_confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    # --- canonicalization --------------------------------------------------
    blocking_k: int = Field(
        default=25, description="Candidate neighbours considered per claim before pairwise judging"
    )
    blocking_min_similarity: float = Field(default=0.75, ge=0.0, le=1.0)
    equivalence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    def result_affecting_fields(self) -> dict[str, object]:
        """Everything that can change an output, with locations excluded."""
        dumped = self.model_dump(mode="json")
        return {k: v for k, v in sorted(dumped.items()) if k not in _PATH_FIELDS}

    @property
    def config_hash(self) -> str:
        """Short digest of the result-affecting configuration.

        Recorded in `ClaimGraph.build_metadata` and in every eval report.
        """
        payload = json.dumps(self.result_affecting_fields(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class UnknownSettingError(ValueError):
    """A `VERITAS_`-prefixed environment variable does not name a real setting."""


def check_env_for_typos(environ: Mapping[str, str] | None = None) -> None:
    """Raise if any `VERITAS_*` variable does not map to a `Settings` field.

    pydantic-settings ignores unrecognized prefixed variables. That silence is
    dangerous here: `VERITAS_LLM_MODLE=claude-sonnet-5` would leave the run on
    the default model while the operator believed otherwise, and the config hash
    would agree with them.
    """
    env = os.environ if environ is None else environ
    prefix = Settings.model_config["env_prefix"]
    known = {f"{prefix}{name}".upper() for name in Settings.model_fields}
    unknown = sorted(
        key for key in env if key.upper().startswith(prefix) and key.upper() not in known
    )
    if unknown:
        raise UnknownSettingError(
            f"unknown {prefix}* environment variable(s): {', '.join(unknown)}. "
            f"Valid settings: {', '.join(sorted(Settings.model_fields))}"
        )


def load_settings() -> Settings:
    """Construct settings from environment and `.env`, rejecting misspelled overrides."""
    check_env_for_typos()
    return Settings()


__all__ = [
    "REPO_ROOT",
    "Settings",
    "UnknownSettingError",
    "check_env_for_typos",
    "load_settings",
]
