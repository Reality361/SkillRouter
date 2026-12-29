"""Command-line entry points."""

import argparse
import json
from pathlib import Path
import sys

from .catalog import Catalog, read_json
from .evaluation import cases_from, evaluate, train
from .models import Ollama
from .ranking import METHODS
from .router import Router

DATA = Path(__file__).with_name("data")


def main():
    parser = argparse.ArgumentParser(prog="skillrouter", description="Plan skill context locally.")
    parser.add_argument("--catalog", type=Path, default=DATA / "catalog.json")
    parser.add_argument("--feedback", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    route = commands.add_parser("route", help="Plan a skill bundle")
    route.add_argument("query")
    route.add_argument("--budget", type=int, required=True)
    route.add_argument("--capability", action="append", default=[])
    route.add_argument("--method", choices=METHODS, default="bm25")
    route.add_argument("--selector", choices=("greedy", "optimal"), default="optimal")
    route.add_argument("--candidate-limit", type=int, default=24)
    route.add_argument("--node-limit", type=int, default=50_000)
    route.add_argument("--json", action="store_true")
    bench = commands.add_parser("benchmark", help="Compare routes on labeled tasks")
    bench.add_argument("--cases", type=Path, default=DATA / "evaluation.json")
    bench.add_argument("--method", choices=METHODS, action="append")
    bench.add_argument("--selector", choices=("greedy", "optimal"), action="append")
    bench.add_argument("--k", type=int, default=5)
    bench.add_argument("--json", action="store_true")
    for command in (route, bench):
        command.add_argument("--training", type=Path, default=DATA / "training.json")
        command.add_argument("--model", help="Name of an installed Ollama embedding or chat model")
        command.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    serve = commands.add_parser("serve", help="Open the local routing simulator")
    serve.add_argument("--port", type=int, default=8765)

    args = parser.parse_args()
    try:
        catalog = Catalog.from_file(args.catalog)
        router = Router(catalog, read_json(args.feedback) if args.feedback else None)
        if args.command == "serve":
            from .server import serve as serve_demo
            serve_demo(router, args.port)
            return 0

        methods = [args.method] if args.command == "route" else (
            args.method or ["keyword", "bm25", "hybrid", "learned"]
        )
        model = Ollama(args.model, args.ollama_url) if args.model else None
        weights = train(router.ranker, cases_from(args.training, catalog)) if "learned" in methods else None
        if args.command == "route":
            result = router.route(args.query, args.budget, capabilities=args.capability,
                                  method=args.method, strategy=args.selector, model=model,
                                  weights=weights, candidate_limit=args.candidate_limit,
                                  node_limit=args.node_limit)
            if not args.json:
                selected = ", ".join(result["selected"]) or "(none)"
                print(f"{selected}\n{result['used_tokens']:,} / {args.budget:,} tokens")
                print(f"Utility {result['utility']:.4f} | "
                      f"shortlist {result['candidate_count']}/{result['eligible_count']} | "
                      f"optimal within shortlist: {result['optimal_within_shortlist']}")
                return 0
        else:
            if "learned" in methods and args.training.resolve() == args.cases.resolve():
                raise ValueError("use a separate held-out evaluation file")
            result = evaluate(router, cases_from(args.cases, catalog), methods,
                              args.selector or ["greedy", "optimal"], model=model,
                              weights=weights, k=args.k)
            if not args.json:
                print(f"{'Ranker':<11} {'Selector':<9} {'nDCG@'+str(args.k):>8} "
                      f"{'Recall':>8} {'Budget':>8} {'Mean ms':>9} {'Optimal':>8}")
                for row in result:
                    print(f"{row['method']:<11} {row['strategy']:<9} {row[f'ndcg@{args.k}']:>8.3f} "
                          f"{row['bundle_recall']:>8.3f} {row['budget_used']:>8.3f} "
                          f"{row['mean_ms']:>9.3f} {row['proven_optimal']:>3}/{row['cases']:<4}")
                return 0
        print(json.dumps(result, ensure_ascii=True, indent=2))
    except (OSError, ValueError) as error:
        print(f"skillrouter: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
