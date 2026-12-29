# SkillRouter

SkillRouter is a local routing engine for assembling an agent's skill context. It ranks skill metadata against a task, checks environment capabilities and dependencies, then selects a bundle that fits a token budget. The router returns skill IDs in dependency-first order for the calling agent to load.

![Rendered route output showing two database migration skills using 2,050 of 2,500 tokens](docs/migration-route.svg)

## Quick start

Use Python 3.10 or later. The CLI, benchmark and local web simulator run on the standard library.

```powershell
python -m skillrouter route "Plan a PostgreSQL backfill and review SQL indexes" --budget 2500 --capability postgres --capability git --selector greedy
python -m skillrouter benchmark
python -m skillrouter serve
```

Open [the local simulator](http://127.0.0.1:8765). Switch between database migration, code review and literature research, then change the budget or selector to inspect how the bundle changes. The default scenario selects `database-migration` and `sql-performance` at a combined cost of 2,050 tokens.

## Architecture

```mermaid
flowchart LR
    Q["Task query"] --> R["Rank skill metadata"]
    C["Catalog descriptions and tags"] --> R
    R --> F["Adjust utility with feedback"]
    H["Prior success and failure counts"] --> F
    F --> E["Filter by capabilities and dependency closure"]
    C2["Catalog costs and dependencies"] --> E
    A["Available capabilities"] --> E
    E --> S["Select a feasible bundle"]
    B["Token budget"] --> S
    S --> O["Ordered skill IDs, cost and decision trace"]
```

The catalog supplies estimated context costs. The selector charges each dependency once, even when several selected skills share it. A skill is eligible only when the environment satisfies the capabilities of its entire dependency closure and that closure fits the budget. Invalid dependency references and cycles are rejected when loading the catalog.

| Ranker | Signal |
| --- | --- |
| `keyword` | Fraction of query terms matched in the metadata |
| `bm25` | Length-normalized lexical score with inverse document frequency |
| `hybrid` | Weighted lexical scores, with a cosine similarity term when an embedding model is supplied |
| `learned` | Nonnegative keyword and BM25 weights fitted on labeled query pairs |
| `embedding` | Cosine similarity over local Ollama embeddings |
| `llm` | Local Ollama chat model scores the first 12 BM25 candidates |

Optional success and failure counts adjust relevance with a smoothed reliability multiplier. Scores are routing utility values. The greedy selector accepts each feasible candidate in rank order. Branch and bound maximizes the sum of selected skill utilities and prefers lower token cost on ties. Its proof is confined to the eligible shortlist, which defaults to 24 roots. At the search node limit it returns the best feasible bundle found and marks the proof as incomplete.

## Bring your own catalog

Start from the [sample catalog](skillrouter/data/catalog.json). Each row supplies an `id`, `description` and positive integer `tokens` estimate. Optional arrays `tags`, `requires` and `depends_on` provide retrieval terms, environment capabilities and prerequisite skill IDs. Set the cost using the tokenizer and serialization format of the agent that will consume the bundle. Keep skill bodies wherever the calling agent already stores them.

```powershell
python -m skillrouter --catalog .\local\catalog.json --feedback .\local\feedback.json route "review a Python pull request" --budget 2000 --capability git --json
```

The optional [feedback file](skillrouter/data/feedback.json) maps skill IDs to nonnegative `success` and `failure` counts. The route JSON includes the selected IDs, estimated token cost, ranking, and reasons for excluding skills. The `local/` directory is ignored by Git for private catalogs and feedback.

## Compare routing methods

The benchmark uses eight synthetic evaluation queries and a separate training file for the learned ranker. It reports nDCG@5 by default, selected-bundle recall, mean budget utilization, latency and the number of searches proven optimal within their shortlists. Bundle recall counts labeled skills present after selection, so retrieval quality and the selection objective can yield different outcomes. Use `--json` to capture results for comparison.

```powershell
python -m skillrouter benchmark --method bm25 --method learned --json
python -m skillrouter benchmark --method hybrid --cases .\local\evaluation.json --json
```

For a custom catalog, supply a matching labeled evaluation set and a separate matching `--training` file when evaluating `learned`. The bundled benchmark is a smoke test for the workflow. For model comparisons, keep the catalog, queries, budgets and capabilities fixed across runs.

If your local Ollama server has suitable models installed, substitute their names in these examples. You can run either command repeatedly with different local models and compare the JSON output.

```powershell
python -m skillrouter benchmark --method embedding --method hybrid --model nomic-embed-text --json
python -m skillrouter benchmark --method llm --model qwen2.5:3b --json
```

Both adapters connect to loopback only. The embedding adapter caches catalog vectors in memory for the current run. The chat adapter receives the task and shortlisted descriptions and returns bounded relevance scores. SkillRouter plans context and leaves execution to the calling agent.

## Verify

```powershell
python -m unittest discover -s tests -v
```
