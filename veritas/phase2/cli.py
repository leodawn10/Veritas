"""`veritas2` — the Phase 2 command line.

A separate entry point from Phase 1's `veritas`, so consuming the frozen
contract never means editing Phase 1's CLI.

    veritas2 config       resolved Phase 2 settings + config hash
    veritas2 candidates   generate edge candidates and report the reduction
    veritas2 blocking-eval  measure blocking recall against exhaustive oracle
"""

import json

import typer

from veritas.logging import configure_logging
from veritas.phase2.config import Phase2Settings, load_phase2_settings
from veritas.seeds import set_all_seeds

app = typer.Typer(
    name="veritas2",
    help="VERITAS Phase 2 — relations, credibility, synthesis, verification.",
    no_args_is_help=True,
    add_completion=False,
)


def _bootstrap(verbose: bool) -> Phase2Settings:
    configure_logging(verbose)
    p2 = load_phase2_settings()
    set_all_seeds(p2.seed)
    return p2


@app.command()
def config(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Print resolved Phase 2 settings and the config hash."""
    p2 = _bootstrap(verbose)
    typer.echo(
        json.dumps(
            {"config_hash": p2.config_hash, **p2.model_dump(mode="json")},
            indent=2,
            sort_keys=True,
            default=str,
        )
    )


@app.command()
def candidates(
    fixture: bool = typer.Option(False, help="Use the 50-node fixture instead of the full graph"),
    include_fragments: bool = typer.Option(
        False, help="Include fragment-like nodes (default: quarantined)"
    ),
    hard_topic_filter: bool = typer.Option(False, help="Restrict to same-topic pairs"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Generate edge candidates and report the reduction factor."""
    p2 = _bootstrap(verbose)
    p2 = p2.model_copy(
        update={
            "exclude_fragments": not include_fragments,
            "hard_topic_filter": hard_topic_filter,
        }
    )
    from veritas.phase2.candidates import CandidateGenerator
    from veritas.phase2.runtime import Phase2Runtime

    with Phase2Runtime.load(fixture=fixture, p2=p2) as rt:
        generator = CandidateGenerator(rt.node_index, p2, neighbors_of=rt.neighbors_of)
        generator.set_similarity(rt.similarity)
        pairs, report = generator.generate()

        p2.artifacts_dir.mkdir(parents=True, exist_ok=True)
        out = p2.artifacts_dir / ("candidates_fixture.json" if fixture else "candidates.json")
        out.write_text(
            json.dumps(
                {
                    "config_hash": p2.config_hash,
                    "report": report.as_dict(),
                    "node_index": rt.node_index.counts(),
                    "pairs": [
                        {
                            "src": p.src,
                            "dst": p.dst,
                            "lanes": sorted(p.lanes),
                            "similarity": round(p.similarity, 6),
                        }
                        for p in pairs
                    ],
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    typer.echo(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    typer.secho(f"\nwrote {out}", fg=typer.colors.GREEN)


@app.command(name="blocking-eval")
def blocking_eval(
    subgraph_size: int = typer.Option(200, help="Nodes in the exhaustive subgraph"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Measure blocking recall against exhaustive NLI classification."""
    p2 = _bootstrap(verbose)
    from veritas.phase2.evaluation.blocking_eval import run_blocking_eval

    report = run_blocking_eval(p2, subgraph_size=subgraph_size)
    p2.artifacts_dir.mkdir(parents=True, exist_ok=True)
    out = p2.artifacts_dir / "blocking_eval.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    typer.echo(json.dumps(report, indent=2, sort_keys=True, default=str))
    typer.secho(f"\nwrote {out}", fg=typer.colors.GREEN)


@app.command(name="oracle-sample")
def oracle_sample(
    n: int = typer.Option(100, help="Pairs to emit for hand review"),
    subgraph_size: int = typer.Option(200),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Emit a stratified sample of NLI oracle predictions for hand labelling.

    M1's blocking recall is measured against the NLI model, not ground truth.
    This produces the sample that measures the oracle's own error rate, so the
    recall figure can be reported with a known confidence rather than an
    assumption that the oracle is correct.
    """
    p2 = _bootstrap(verbose)
    from veritas.phase2.evaluation.blocking_eval import (
        sample_oracle_for_review,
        select_subgraphs,
    )
    from veritas.phase2.nli import NliRelationClassifier
    from veritas.phase2.runtime import Phase2Runtime

    with Phase2Runtime.load(p2=p2) as rt:
        classifier = NliRelationClassifier(p2)
        specs = select_subgraphs(rt.node_index, rt, subgraph_size, p2.seed)
        dense = next(s for s in specs if s.name == "topically_dense")
        rows = sample_oracle_for_review(rt, classifier, dense.node_ids, n=n, seed=p2.seed)

    p2.gold_dir.mkdir(parents=True, exist_ok=True)
    out = p2.gold_dir / "oracle_review.json"
    out.write_text(
        json.dumps(
            {
                "_about": {
                    "purpose": (
                        "Hand-labelled sample measuring the NLI oracle's error "
                        "rate, so M1's blocking recall can be reported as "
                        "recall-against-a-known-quality-oracle."
                    ),
                    "instructions": "Set human_relation to supports | refutes | neutral.",
                    "pairs": len(rows),
                },
                "pairs": rows,
            },
            indent=1,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    typer.secho(f"wrote {out} ({len(rows)} pairs awaiting human_relation)", fg=typer.colors.GREEN)


@app.command()
def credibility(
    top: int = typer.Option(15, help="Sources to show at each end of the ranking"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Score every source and show the feature breakdown behind each number.

    Runs entirely on the frozen graph — no model, no API key. The point of the
    output is that every score can be argued with: each row shows which feature
    contributed what.
    """
    p2 = _bootstrap(verbose)
    from veritas.phase2.credibility import credibility_for_graph
    from veritas.phase2.independence import independence_report
    from veritas.phase2.runtime import Phase2Runtime

    with Phase2Runtime.load(p2=p2) as rt:
        scored = credibility_for_graph(rt.graph)
        independence = independence_report(rt.graph)

    ranked = sorted(scored.values(), key=lambda f: -f.score)
    report = {
        "sources": len(ranked),
        "mean_score": round(sum(f.score for f in ranked) / max(1, len(ranked)), 6),
        "by_source_type": {
            source_type: round(
                sum(f.score for f in ranked if f.source_type == source_type)
                / max(1, sum(1 for f in ranked if f.source_type == source_type)),
                4,
            )
            for source_type in sorted({f.source_type for f in ranked})
        },
        "independence": independence,
        "highest": [f.as_dict() for f in ranked[:top]],
        "lowest": [f.as_dict() for f in ranked[-top:]],
    }

    p2.artifacts_dir.mkdir(parents=True, exist_ok=True)
    out = p2.artifacts_dir / "credibility.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    typer.echo(json.dumps(report, indent=2, sort_keys=True, default=str))
    typer.secho(f"\nwrote {out}", fg=typer.colors.GREEN)


@app.command(name="typology-eval")
def typology_eval(
    limit: int = typer.Option(0, help="Cap pairs typed (0 = all candidates)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Measure the M3 downgrade rate over candidate pairs.

    Typing runs on structured signals only, so this needs no LLM. Pairs the rules
    cannot type are reported as `undetermined` rather than guessed at.
    """
    p2 = _bootstrap(verbose)
    from veritas.phase2.candidates import CandidateGenerator
    from veritas.phase2.runtime import Phase2Runtime
    from veritas.phase2.typology import classify_contradiction, downgrade_summary

    with Phase2Runtime.load(p2=p2) as rt:
        index = rt.node_index
        generator = CandidateGenerator(index, p2, neighbors_of=rt.neighbors_of)
        generator.set_similarity(rt.similarity)
        pairs, _ = generator.generate()
        if limit:
            pairs = pairs[:limit]
        sources = {s.source_id: s for s in rt.graph.sources}
        results = [
            classify_contradiction(index[p.src], index[p.dst], sources)
            for p in pairs
        ]

    summary = downgrade_summary(results)
    summary["_about"] = (
        "Typed over blocking candidates, not over confirmed contradictions: the "
        "graph has no edges yet, so this measures what the rules CAN type, and "
        "the downgrade rate is over candidate pairs rather than over true "
        "conflicts. It will be restated once M2 has labelled the edges."
    )
    p2.artifacts_dir.mkdir(parents=True, exist_ok=True)
    out = p2.artifacts_dir / "typology_eval.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    typer.echo(json.dumps(summary, indent=2, sort_keys=True, default=str))
    typer.secho(f"\nwrote {out}", fg=typer.colors.GREEN)


if __name__ == "__main__":  # pragma: no cover
    app()
