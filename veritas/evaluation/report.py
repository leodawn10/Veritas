"""Top-level evaluation entry point."""

from typing import Any

from veritas.config import Settings

SUITES = ("retrieval", "extraction", "clustering")


def run_eval(settings: Settings, *, suite: str = "all") -> dict[str, Any]:
    if suite not in (*SUITES, "all"):
        raise ValueError(f"unknown suite {suite!r}; expected one of {(*SUITES, 'all')}")

    report: dict[str, Any] = {"config_hash": settings.config_hash}

    if suite in ("retrieval", "all"):
        from veritas.evaluation.retrieval_eval import run_retrieval_eval

        report["retrieval"] = run_retrieval_eval(settings)

    if suite in ("extraction", "all"):
        from veritas.evaluation.extraction_eval import run_extraction_eval

        report["extraction"] = run_extraction_eval(settings)

    if suite in ("clustering", "all"):
        from veritas.evaluation.clustering_eval import run_clustering_eval

        report["clustering"] = run_clustering_eval(settings)

    return report


__all__ = ["SUITES", "run_eval"]
