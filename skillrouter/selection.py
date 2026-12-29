"""Select positive-utility skills with shared prerequisite costs."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Bundle:
    ids: frozenset[str]
    utility: int
    optimal: bool
    visited: int


def select(catalog, candidates, values, budget, strategy, node_limit):
    """Use integer utility, so upper bounds and tie decisions are reproducible."""
    def utility(ids):
        return sum(values.get(key, 0) for key in ids)

    chosen = frozenset()
    for key in candidates:
        merged = chosen | catalog.closures[key]
        if catalog.cost(merged) <= budget:
            chosen = merged
    best = Bundle(chosen, utility(chosen), False, 0)
    if strategy == "greedy":
        return best

    # A skill that appears as someone else's prerequisite can still enter the bundle
    # even if its own root decision was skipped. Keep those utility terms in the bound.
    suffix = [frozenset()] * (len(candidates) + 1)
    for index in range(len(candidates) - 1, -1, -1):
        suffix[index] = suffix[index + 1] | catalog.closures[candidates[index]]
    density = sorted(suffix[0], key=lambda key: (
        -Fraction(values.get(key, 0), catalog.skills[key].tokens), key
    ))
    visited = 0
    stack = [(0, frozenset(), 0, 0)]
    while stack and visited < node_limit:
        index, ids, cost, score = stack.pop()
        visited += 1
        if score > best.utility or (score == best.utility and cost < catalog.cost(best.ids)):
            best = Bundle(ids, score, False, 0)
        if index == len(candidates):
            continue
        remaining = budget - cost
        bound = Fraction(score)
        for key in density:
            if key not in suffix[index] or key in ids:
                continue
            tokens = catalog.skills[key].tokens
            bound += Fraction(values.get(key, 0) * min(tokens, remaining), tokens)
            remaining -= min(tokens, remaining)
            if remaining == 0:
                break
        if bound < best.utility or (bound == best.utility and cost >= catalog.cost(best.ids)):
            continue
        added = catalog.closures[candidates[index]] - ids
        if not added:
            stack.append((index + 1, ids, cost, score))
            continue
        stack.append((index + 1, ids, cost, score))
        combined_cost = cost + catalog.cost(added)
        if combined_cost <= budget:
            stack.append((index + 1, ids | added, combined_cost, score + utility(added)))
    return Bundle(best.ids, best.utility, not stack, visited)
