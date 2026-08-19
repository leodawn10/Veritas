"""`veritas` command line.

    veritas ingest       load the corpus into SQLite with byte-exact provenance
    veritas index        chunk, embed, and build the FAISS + BM25 indexes
    veritas extract      LLM claim extraction with span alignment
    veritas canonicalize cluster raw claims into ClaimNodes
    veritas build-graph  emit artifacts/graph.v1.json (nodes populated, edges [])
    veritas eval         run the evaluation harness against the gold sets
    veritas verify       run the handoff contract tests
    veritas config       print resolved settings and the config hash

M2 onward fill in the pipeline stages; M1 ships the scaffold, contracts, and the
LLM client.
"""

import json

import typer

from veritas.config import Settings, load_settings
from veritas.logging import configure_logging, get_logger
from veritas.seeds import set_all_seeds

app = typer.Typer(
    name="veritas",
    help="VERITAS Phase 1 — contradiction-aware research agent, data and claim layer.",
    no_args_is_help=True,
    add_completion=False,
)

log = get_logger(__name__)

def _bootstrap(verbose: bool) -> Settings:
    configure_logging(verbose)
    settings = load_settings()
    set_all_seeds(settings.seed)
    return settings


@app.command()
def config(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Print resolved settings and the config hash."""
    settings = _bootstrap(verbose)
    payload = {
        "config_hash": settings.config_hash,
        **settings.model_dump(mode="json"),
    }
    typer.echo(json.dumps(payload, indent=2, sort_keys=True))


@app.command()
def ingest(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Fetch the contested-domain corpus from Europe PMC into SQLite, verbatim."""
    settings = _bootstrap(verbose)
    from veritas.ingest.pipeline import build_corpus
    from veritas.store import CorpusStore

    with CorpusStore(settings.corpus_db) as store:
        report = build_corpus(store)
    typer.echo(json.dumps(report.__dict__, indent=2, sort_keys=True))


@app.command()
def index(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Chunk documents, embed them, and build the FAISS and BM25 indexes."""
    settings = _bootstrap(verbose)
    from dataclasses import asdict

    from veritas.retrieval.build import build_indexes
    from veritas.store import CorpusStore

    with CorpusStore(settings.corpus_db) as store:
        report = build_indexes(store, settings)
    typer.echo(json.dumps(asdict(report), indent=2, sort_keys=True))


@app.command()
def extract(
    extractor: str = typer.Option(
        "rule", help="rule | llm  (llm needs ANTHROPIC_API_KEY)"
    ),
    limit: int = typer.Option(0, help="Only process the first N documents (0 = all)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Extract atomic claims with evidence spans grounded to exact offsets."""
    settings = _bootstrap(verbose)
    from dataclasses import asdict

    from veritas.extraction.pipeline import build_extractor, extract_corpus
    from veritas.store import CorpusStore

    with CorpusStore(settings.corpus_db) as store:
        engine = build_extractor(settings, extractor)
        claims, report = extract_corpus(
            store, settings, engine, limit=limit or None
        )
        store.add_raw_claims(claims)
    typer.echo(json.dumps(asdict(report), indent=2, sort_keys=True))


@app.command()
def canonicalize(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Cluster raw claims into ClaimNodes across sources."""
    settings = _bootstrap(verbose)
    from veritas.canonicalize.pipeline import canonicalize_corpus
    from veritas.store import CorpusStore

    with CorpusStore(settings.corpus_db) as store:
        report = canonicalize_corpus(store, settings)
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@app.command(name="build-graph")
def build_graph(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Emit the handoff graph: nodes populated, edges empty."""
    settings = _bootstrap(verbose)
    from veritas.graph.build import write_claim_graph
    from veritas.store import CorpusStore

    with CorpusStore(settings.corpus_db) as store:
        report = write_claim_graph(store, settings)
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@app.command(name="eval")
def evaluate(
    suite: str = typer.Option("all", help="all | retrieval | extraction | clustering"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the evaluation harness against the hand-labeled gold sets."""
    settings = _bootstrap(verbose)
    from veritas.evaluation.report import run_eval

    report = run_eval(settings, suite=suite)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    out = settings.artifacts_dir / f"eval_{suite}.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    typer.echo(json.dumps(report, indent=2, sort_keys=True))
    typer.secho(f"\nwrote {out}", fg=typer.colors.GREEN)


@app.command()
def fixture(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Write the 50-node Phase 2 development fixture."""
    settings = _bootstrap(verbose)
    from veritas.graph.fixture import write_mini_graph
    from veritas.store import CorpusStore

    with CorpusStore(settings.corpus_db) as store:
        report = write_mini_graph(store, settings)
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@app.command()
def verify(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Validate the handoff artifacts against every contract invariant."""
    settings = _bootstrap(verbose)
    from veritas.contracts import assert_valid_handoff, read_graph

    if not settings.graph_path.exists():
        typer.secho(f"no graph at {settings.graph_path}", fg=typer.colors.RED)
        raise typer.Exit(1)

    graph = read_graph(settings.graph_path)
    assert_valid_handoff(graph)
    typer.secho(
        f"OK — contract {graph.contract_version}, {len(graph.nodes)} nodes, "
        f"{len(graph.sources)} sources, {len(graph.edges)} edges",
        fg=typer.colors.GREEN,
    )


if __name__ == "__main__":  # pragma: no cover
    app()
