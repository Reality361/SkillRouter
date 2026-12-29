"""Filter by capabilities, apply feedback, and plan a token-budgeted bundle."""

from .ranking import METHODS, Ranker
from .selection import select


def feedback_map(data, catalog):
    if not isinstance(data, dict):
        raise ValueError("feedback must be an object keyed by skill id")
    result = {}
    for key, counts in data.items():
        if key not in catalog.skills or not isinstance(counts, dict):
            raise ValueError(f"invalid feedback entry: {key}")
        success, failure = counts.get("success", 0), counts.get("failure", 0)
        if any(type(count) is not int or count < 0 for count in (success, failure)):
            raise ValueError(f"feedback counts must be nonnegative integers: {key}")
        result[key] = (success, failure)
    return result


class Router:
    def __init__(self, catalog, feedback=None):
        self.catalog = catalog
        self.ranker = Ranker(catalog)
        self.feedback = feedback_map({} if feedback is None else feedback, catalog)

    def route(self, query, budget, *, capabilities=(), method="bm25", strategy="optimal",
              candidate_limit=24, node_limit=50_000, model=None, weights=None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonempty")
        for name, value, minimum in (
            ("budget", budget, 0), ("candidate_limit", candidate_limit, 1),
            ("node_limit", node_limit, 1)
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if method not in METHODS or strategy not in ("optimal", "greedy"):
            raise ValueError("invalid ranker or selector")

        catalog = self.catalog
        capabilities = set(capabilities)
        relevance = self.ranker.scores(query, method, model=model, weights=weights)
        missing = {
            key: sorted(set().union(*(catalog.skills[dep].requires for dep in closure))
                        - capabilities)
            for key, closure in catalog.closures.items()
        }
        values = {}
        for key, score in relevance.items():
            success, failure = self.feedback.get(key, (0, 0))
            # Beta(2,2) prior. Multiply relevance by a bounded reliability factor.
            multiplier = .75 + .5 * ((success + 2) / (success + failure + 4))
            values[key] = round(max(0, score) * multiplier * 10_000)

        ranked = sorted(values, key=lambda key: (-values[key], key))
        eligible = [key for key in ranked if not missing[key] and values[key] > 0
                    and catalog.cost(catalog.closures[key]) <= budget]
        candidates = eligible[:candidate_limit]
        bundle = select(catalog, candidates, values, budget, strategy, node_limit)
        statuses = {}
        for key in ranked:
            if key in bundle.ids:
                statuses[key] = "selected"
            elif missing[key]:
                statuses[key] = "missing capability"
            elif not values[key]:
                statuses[key] = "no relevance"
            elif catalog.cost(catalog.closures[key]) > budget:
                statuses[key] = "bundle exceeds budget"
            elif key not in candidates:
                statuses[key] = "outside shortlist"
            else:
                statuses[key] = "not in chosen bundle"

        return {
            "method": method, "strategy": strategy, "budget": budget,
            "used_tokens": catalog.cost(bundle.ids), "utility": bundle.utility / 10_000,
            "selected": catalog.load_order(bundle.ids),
            "candidate_count": len(candidates), "eligible_count": len(eligible),
            "catalog_size": len(ranked), "visited_nodes": bundle.visited,
            "optimal_within_shortlist": bundle.optimal,
            "ranking": [
                {"id": key, "tokens": catalog.skills[key].tokens,
                 "bundle_tokens": catalog.cost(catalog.closures[key]),
                 "score": values[key] / 10_000, "status": statuses[key],
                 "depends_on": list(catalog.skills[key].depends_on), "missing": missing[key]}
                for key in ranked
            ],
        }
