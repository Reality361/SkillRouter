"""Fit a two-feature pairwise ranker and measure route quality."""

import math
from time import perf_counter

from .catalog import read_json


def cases_from(path, catalog):
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("evaluation requires a nonempty array of cases")
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("query"), str)
                or not row["query"].strip() or not isinstance(row.get("relevant"), list)
                or not row["relevant"] or any(not isinstance(key, str) or key not in catalog.skills
                                              for key in row["relevant"])
                or type(row.get("budget")) is not int or row["budget"] < 0
                or not isinstance(row.get("capabilities", []), list)
                or any(not isinstance(item, str) for item in row.get("capabilities", []))):
            raise ValueError("invalid evaluation case")
    return rows


def train(ranker, cases):
    pairs = []
    for row in cases:
        keyword, bm25 = ranker.lexical(row["query"])
        relevant = set(row["relevant"])
        negatives = sorted(set(keyword) - relevant, key=lambda key: (-bm25[key], key))[:8]
        pairs.extend((keyword[pos] - keyword[neg], bm25[pos] - bm25[neg])
                     for pos in sorted(relevant) for neg in negatives)
    if not pairs:
        raise ValueError("training requires at least one relevant/irrelevant pair")
    weights = [.5, .5]
    for _ in range(150):
        gradient = [0.0, 0.0]
        for pair in pairs:
            margin = sum(w * x for w, x in zip(weights, pair))
            factor = 1 / (1 + math.exp(margin))
            for index, delta in enumerate(pair):
                gradient[index] += delta * factor
        for index in range(2):
            weights[index] = max(0, weights[index] + .8 * (
                gradient[index] / len(pairs) - .10 * weights[index]
            ))
    total = sum(weights)
    return [weight / total for weight in weights] if total else [.5, .5]


def evaluate(router, cases, methods, strategies, *, model=None, weights=None, k=5):
    if k < 1:
        raise ValueError("k must be >= 1")
    results = []
    for method in methods:
        for strategy in strategies:
            ndcg, recall, utilization, elapsed, optimal = [], [], [], [], []
            for row in cases:
                start = perf_counter()
                route = router.route(row["query"], row["budget"], method=method,
                                     strategy=strategy, capabilities=row.get("capabilities", []),
                                     weights=weights, model=model)
                elapsed.append((perf_counter() - start) * 1000)
                relevant = set(row["relevant"])
                ranks = [entry for entry in route["ranking"] if not entry["missing"] and entry["score"] > 0][:k]
                dcg = sum(1 / math.log2(index + 2) for index, entry in enumerate(ranks)
                          if entry["id"] in relevant)
                ideal = sum(1 / math.log2(index + 2) for index in range(min(k, len(relevant))))
                ndcg.append(dcg / ideal)
                recall.append(len(relevant.intersection(route["selected"])) / len(relevant))
                utilization.append(route["used_tokens"] / max(1, row["budget"]))
                optimal.append(route["optimal_within_shortlist"])
            results.append({
                "method": method, "strategy": strategy, "cases": len(cases),
                f"ndcg@{k}": round(sum(ndcg) / len(cases), 4),
                "bundle_recall": round(sum(recall) / len(cases), 4),
                "budget_used": round(sum(utilization) / len(cases), 4),
                "mean_ms": round(sum(elapsed) / len(cases), 3),
                "proven_optimal": sum(optimal)
            })
    return results
