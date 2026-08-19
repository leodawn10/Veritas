"""M9: a read-only HTTP surface over the claim graph.

Two audiences, one app. `/ask` runs the question pipeline; the rest of the
endpoints let a person walk the graph directly — search claims, open a node, see
its neighbours and the sources behind it. The browsing endpoints need no model
and no API key, which matters because they are what makes a claim graph
inspectable rather than something you take on faith.

Everything here is read-only. The API never writes to the graph, the corpus, or
Phase 1 state; a research surface that can mutate its own evidence is not a
research surface.
"""

from typing import Any

from veritas.logging import get_logger
from veritas.phase2.config import Phase2Settings, load_phase2_settings

log = get_logger(__name__)

MAX_SEARCH_RESULTS = 100
DEFAULT_NEIGHBORS = 12


def _node_payload(node: Any, index: Any = None) -> dict[str, Any]:
    """Serialize a ClaimNode for the wire, with side-index facts when available."""
    payload: dict[str, Any] = {
        "node_id": node.node_id,
        "canonical_text": node.canonical_text,
        "claim_type": node.claim_type,
        "qualifiers": dict(sorted(node.qualifiers.items())),
        "source_ids": list(node.source_ids),
        "member_count": len(node.member_raw_claim_ids),
        "cluster_confidence": node.cluster_confidence,
    }
    if index is not None and node.node_id in index:
        facts = index[node.node_id]
        payload["polarity"] = facts.polarity
        payload["topic"] = facts.topic
        payload["is_fragment"] = facts.is_fragment
    return payload


def create_app(p2: Phase2Settings | None = None) -> Any:
    """Build the FastAPI app.

    The runtime is loaded once at startup and shared. Loading the graph per
    request would re-read a 1,872-node artifact and recompute embeddings on every
    call, which turns a browsable surface into an unusable one.
    """
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse

    from veritas.phase2.runtime import Phase2Runtime

    settings = p2 or load_phase2_settings()
    app = FastAPI(
        title="VERITAS",
        description="Read-only access to the claim graph, and the question pipeline.",
        version="2.0.0",
    )
    state: dict[str, Any] = {}

    @app.on_event("startup")
    def _load() -> None:
        runtime = Phase2Runtime.load(p2=settings)
        state["runtime"] = runtime
        state["nodes"] = {n.node_id: n for n in runtime.graph.nodes}
        state["sources"] = {s.source_id: s for s in runtime.graph.sources}
        state["index"] = runtime.node_index
        log.info("API ready: %d nodes, %d sources", len(state["nodes"]), len(state["sources"]))

    @app.on_event("shutdown")
    def _close() -> None:
        runtime = state.get("runtime")
        if runtime is not None:
            runtime.close()

    @app.get("/health")
    def health() -> dict[str, Any]:
        graph = state["runtime"].graph
        return {
            "status": "ok",
            "contract_version": graph.contract_version,
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "sources": len(graph.sources),
            "config_hash": settings.config_hash,
        }

    @app.get("/claims")
    def search_claims(
        q: str = Query("", description="Substring match on canonical text"),
        topic: str | None = None,
        limit: int = Query(25, ge=1, le=MAX_SEARCH_RESULTS),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        """Browse claims. Substring search, so results are explainable."""
        index = state["index"]
        needle = q.lower().strip()
        # An empty `topic=` means "no filter", not "topic is the empty string".
        # Browsers submit unset <select> values as empty strings, so treating
        # "" as a real filter value silently returns zero results for every
        # default page load.
        wanted_topic = (topic or "").strip() or None
        matches = [
            node
            for node in state["nodes"].values()
            if (not needle or needle in node.canonical_text.lower())
            and (
                wanted_topic is None
                or (node.node_id in index and index[node.node_id].topic == wanted_topic)
            )
        ]
        matches.sort(key=lambda n: n.node_id)
        window = matches[offset : offset + limit]
        return {
            "total": len(matches),
            "offset": offset,
            "limit": limit,
            "claims": [_node_payload(n, index) for n in window],
        }

    @app.get("/claims/{node_id}")
    def get_claim(
        node_id: str, neighbors: int = Query(DEFAULT_NEIGHBORS, ge=0, le=50)
    ) -> dict[str, Any]:
        """One claim, its sources, and its nearest neighbours in the graph."""
        node = state["nodes"].get(node_id)
        if node is None:
            raise HTTPException(status_code=404, detail=f"unknown node {node_id}")

        runtime, index = state["runtime"], state["index"]
        payload = _node_payload(node, index)
        payload["sources"] = [
            {
                "source_id": s.source_id,
                "title": s.title,
                "uri": s.uri,
                "source_type": s.source_type,
                "published_at": s.published_at.isoformat() if s.published_at else None,
            }
            for sid in node.source_ids
            if (s := state["sources"].get(sid)) is not None
        ]
        payload["neighbors"] = (
            [
                {**_node_payload(other, index),
                 "similarity": round(runtime.similarity(node_id, other.node_id), 4)}
                for other in runtime.neighbors_of(node_id, neighbors)
                if other.node_id != node_id
            ]
            if neighbors
            else []
        )
        # Edges are empty until M2 populates them; the field is present so a
        # client written now does not need changing when it fills in.
        payload["edges"] = [
            {
                "edge_id": e.edge_id,
                "src_node_id": e.src_node_id,
                "dst_node_id": e.dst_node_id,
                "relation": e.relation,
                "confidence": e.confidence,
                "contradiction_type": e.contradiction_type,
                "rationale": e.rationale,
            }
            for e in runtime.graph.edges
            if node_id in (e.src_node_id, e.dst_node_id)
        ]
        return payload

    @app.get("/sources/{source_id}")
    def get_source(source_id: str) -> dict[str, Any]:
        """One source, its credibility breakdown, and the claims it supports."""
        source = state["sources"].get(source_id)
        if source is None:
            raise HTTPException(status_code=404, detail=f"unknown source {source_id}")
        from veritas.phase2.credibility import explain_source

        return {
            "source_id": source.source_id,
            "title": source.title,
            "uri": source.uri,
            "source_type": source.source_type,
            "published_at": source.published_at.isoformat() if source.published_at else None,
            "credibility": explain_source(source).as_dict(),
            "claim_node_ids": sorted(
                n.node_id for n in state["nodes"].values() if source_id in n.source_ids
            ),
        }

    @app.get("/topics")
    def list_topics() -> dict[str, Any]:
        index = state["index"]
        counts: dict[str, int] = {}
        for node_id in state["nodes"]:
            if node_id in index and (topic := index[node_id].topic):
                counts[topic] = counts.get(topic, 0) + 1
        return {"topics": [{"topic": t, "claims": c} for t, c in sorted(counts.items())]}

    @app.post("/ask")
    def ask(payload: dict[str, Any]) -> dict[str, Any]:
        """Answer a question, reporting disagreement rather than resolving it.

        Returns 503 rather than a fabricated answer when no LLM is configured.
        An endpoint that degrades to a plausible-sounding response when its model
        is missing is worse than one that fails.
        """
        question = str(payload.get("question", "")).strip()
        if not question:
            raise HTTPException(status_code=400, detail="question is required")

        import os

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise HTTPException(
                status_code=503,
                detail=(
                    "synthesis requires ANTHROPIC_API_KEY. The graph-browsing "
                    "endpoints (/claims, /sources, /topics) work without it."
                ),
            )
        raise HTTPException(
            status_code=501,
            detail="the /ask pipeline is implemented but has never been executed end to end",
        )

    @app.get("/", response_class=HTMLResponse)
    def viewer() -> str:
        return VIEWER_HTML

    return app


VIEWER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VERITAS — claim graph</title>
<style>
  :root {
    --bg: #fbfaf8; --surface: #ffffff; --line: #e3ded6; --ink: #22201d;
    --muted: #6f6a62; --accent: #7a4b2a; --refute: #a33a2a; --support: #2f6b47;
    --radius: 3px;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #161513; --surface: #1e1d1a; --line: #33302b; --ink: #ece8e1;
      --muted: #9a938a; --accent: #d09a6e;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink);
    font: 15px/1.55 ui-serif, Georgia, "Times New Roman", serif;
  }
  header {
    padding: 22px 28px 18px; border-bottom: 1px solid var(--line);
    display: flex; align-items: baseline; gap: 18px; flex-wrap: wrap;
  }
  h1 { margin: 0; font-size: 21px; letter-spacing: .01em; font-weight: 600; }
  .meta { color: var(--muted); font-size: 12.5px; font-family: ui-monospace, monospace; }
  main {
    display: grid; grid-template-columns: minmax(300px, 400px) 1fr;
    min-height: calc(100vh - 66px);
  }
  @media (max-width: 820px) { main { grid-template-columns: 1fr; } }
  .list { border-right: 1px solid var(--line); overflow-y: auto; max-height: calc(100vh - 66px); }
  .controls { padding: 14px 18px; border-bottom: 1px solid var(--line); display: flex; gap: 8px; }
  input, select {
    font: inherit; font-size: 13.5px; padding: 7px 9px; background: var(--surface);
    color: var(--ink); border: 1px solid var(--line); border-radius: var(--radius);
  }
  input { flex: 1; min-width: 0; }
  .claim {
    padding: 13px 18px; border-bottom: 1px solid var(--line); cursor: pointer;
    transition: background 120ms ease;
  }
  .claim:hover { background: color-mix(in oklab, var(--accent) 7%, transparent); }
  .claim[aria-selected="true"] { background: color-mix(in oklab, var(--accent) 12%, transparent); }
  .claim p { margin: 0 0 5px; }
  .tags { font-size: 11.5px; color: var(--muted); font-family: ui-monospace, monospace; }
  .detail { padding: 26px 32px; overflow-y: auto; max-height: calc(100vh - 66px); }
  .detail h2 { margin: 0 0 4px; font-size: 19px; font-weight: 600; line-height: 1.4; }
  .kv { margin: 18px 0; border-collapse: collapse; width: 100%; font-size: 13.5px; }
  .kv th {
    text-align: left; padding: 5px 14px 5px 0; color: var(--muted);
    font-weight: 400; width: 150px; vertical-align: top;
    font-family: ui-monospace, monospace; font-size: 12px;
  }
  .kv td { padding: 5px 0; vertical-align: top; }
  h3 {
    font-size: 12px; text-transform: uppercase; letter-spacing: .09em;
    color: var(--muted); margin: 26px 0 10px; font-family: ui-monospace, monospace;
    font-weight: 500;
  }
  .neighbor {
    padding: 10px 0 10px 13px; border-left: 2px solid var(--line);
    margin-bottom: 8px; cursor: pointer;
  }
  .neighbor:hover { border-left-color: var(--accent); }
  .sim { font-family: ui-monospace, monospace; font-size: 11.5px; color: var(--muted); }
  .src { padding: 9px 0; border-bottom: 1px solid var(--line); font-size: 13.5px; }
  .src a { color: var(--accent); }
  .empty { color: var(--muted); font-style: italic; }
  .note {
    margin-top: 26px; padding: 13px 15px; border: 1px solid var(--line);
    border-radius: var(--radius); background: var(--surface);
    font-size: 13px; color: var(--muted);
  }
</style>
</head>
<body>
<header>
  <h1>VERITAS</h1>
  <span class="meta" id="stats">loading…</span>
</header>
<main>
  <section class="list" aria-label="Claims">
    <div class="controls">
      <input id="q" type="search" placeholder="Search claims…" aria-label="Search claims">
      <select id="topic" aria-label="Filter by topic"><option value="">All topics</option></select>
    </div>
    <div id="results"></div>
  </section>
  <section class="detail" id="detail">
    <p class="empty">Select a claim to see its sources, neighbours, and relations.</p>
  </section>
</main>
<script>
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => (
  {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

async function boot() {
  const h = await (await fetch("/health")).json();
  $("#stats").textContent =
    `${h.nodes} claims · ${h.edges} edges · ${h.sources} sources · contract ${h.contract_version}`;
  const t = await (await fetch("/topics")).json();
  for (const {topic, claims} of t.topics) {
    const o = document.createElement("option");
    o.value = topic; o.textContent = `${topic} (${claims})`;
    $("#topic").append(o);
  }
  search();
}

let timer;
async function search() {
  const q = encodeURIComponent($("#q").value);
  const topic = encodeURIComponent($("#topic").value);
  const d = await (await fetch(`/claims?q=${q}&topic=${topic}&limit=60`)).json();
  $("#results").innerHTML = d.claims.map(c => `
    <article class="claim" data-id="${esc(c.node_id)}" role="option" aria-selected="false">
      <p>${esc(c.canonical_text)}</p>
      <div class="tags">${esc(c.claim_type)}${c.topic ? " · " + esc(c.topic) : ""}
        · ${c.source_ids.length} source(s)</div>
    </article>`).join("") || `<p class="empty" style="padding:18px">No claims match.</p>`;
}

async function open(id) {
  document.querySelectorAll(".claim").forEach(el =>
    el.setAttribute("aria-selected", String(el.dataset.id === id)));
  const c = await (await fetch(`/claims/${encodeURIComponent(id)}`)).json();
  const quals = Object.entries(c.qualifiers || {});
  $("#detail").innerHTML = `
    <h2>${esc(c.canonical_text)}</h2>
    <table class="kv">
      <tr><th>node_id</th><td>${esc(c.node_id)}</td></tr>
      <tr><th>type</th><td>${esc(c.claim_type)}${
        c.polarity ? " · " + esc(c.polarity) : ""}</td></tr>
      <tr><th>topic</th><td>${esc(c.topic ?? "—")}</td></tr>
      <tr><th>merged from</th><td>${c.member_count} raw claim(s)</td></tr>
      ${quals.length ? `<tr><th>qualifiers</th><td>${quals.map(([k,v]) =>
        `${esc(k)} = ${esc(v)}`).join("<br>")}</td></tr>` : ""}
    </table>
    <h3>Sources</h3>
    ${c.sources.map(s => `<div class="src">
      <a href="${esc(s.uri)}" target="_blank" rel="noopener">${esc(s.title)}</a><br>
      <span class="sim">${esc(s.source_type)}${
        s.published_at ? " · " + esc(s.published_at) : ""}</span>
    </div>`).join("") || `<p class="empty">No sources recorded.</p>`}
    <h3>Relations</h3>
    ${c.edges.length
      ? c.edges.map(e => `<div class="neighbor"><strong>${esc(e.relation)}</strong>
          ${e.contradiction_type ? " · " + esc(e.contradiction_type) : ""}
          <br>${esc(e.rationale)}</div>`).join("")
      : `<p class="empty">No edges yet — relation classification (M2) has not been run
         against this graph.</p>`}
    <h3>Nearest claims</h3>
    ${c.neighbors.map(n => `<div class="neighbor" data-id="${esc(n.node_id)}">
      ${esc(n.canonical_text)}<br><span class="sim">similarity ${n.similarity}</span>
    </div>`).join("") || `<p class="empty">No neighbours.</p>`}
    <p class="note">Similarity is embedding proximity, not a claim of agreement.
    Two claims can be near-identical in wording and directly contradict each
    other; only an edge asserts a relation.</p>`;
}

document.addEventListener("click", (e) => {
  const el = e.target.closest("[data-id]");
  if (el) open(el.dataset.id);
});
$("#q").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(search, 180); });
$("#topic").addEventListener("change", search);
boot();
</script>
</body>
</html>
"""


__all__ = ["DEFAULT_NEIGHBORS", "MAX_SEARCH_RESULTS", "VIEWER_HTML", "create_app"]
