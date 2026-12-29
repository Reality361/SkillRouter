"""Lexical ranking and optional local model scores."""

from collections import Counter
import math
import re

METHODS = ("keyword", "bm25", "hybrid", "learned", "embedding", "llm")
WORDS = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]", re.IGNORECASE)


STOP_WORDS = frozenset(('a', 'an', 'and', 'at', 'for', 'from', 'in', 'of', 'on', 'or', 'the', 'to', 'with'))


def terms(text):
    return [term for term in WORDS.findall(text.casefold()) if term not in STOP_WORDS]


def normalize(scores):
    peak = max(scores.values(), default=0)
    return {key: value / peak if peak > 0 else 0.0 for key, value in scores.items()}


class Ranker:
    def __init__(self, catalog):
        self.catalog = catalog
        self.documents = {
            skill.id: Counter(terms(" ".join((skill.id, skill.description, *skill.tags))))
            for skill in catalog.skills.values()
        }
        self.lengths = {key: sum(counts.values()) for key, counts in self.documents.items()}
        count = len(self.documents)
        self.average_length = sum(self.lengths.values()) / max(1, count) or 1
        df = Counter(term for counts in self.documents.values() for term in counts)
        self.idf = {term: math.log1p((count - freq + .5) / (freq + .5))
                    for term, freq in df.items()}

    def lexical(self, query):
        keywords = set(terms(query))
        keyword, bm25 = {}, {}
        for key, counts in self.documents.items():
            matches = keywords.intersection(counts)
            keyword[key] = len(matches) / max(1, len(keywords))
            length_factor = 1.2 * (.25 + .75 * self.lengths[key] / self.average_length)
            bm25[key] = sum(
                self.idf[term] * counts[term] * 2.2 / (counts[term] + length_factor)
                for term in sorted(matches)
            )
        return keyword, normalize(bm25)

    def scores(self, query, method, *, model=None, weights=None):
        keyword, bm25 = self.lexical(query)
        if method == "keyword":
            return keyword
        if method == "bm25":
            return bm25
        if method in ("embedding", "llm", "hybrid") and model is not None:
            if method == "llm":
                return model.rerank(query, self.catalog, bm25)
            semantic = model.similarities(query, self.catalog)
            if method == "embedding":
                return semantic
            return {key: .50 * bm25[key] + .15 * keyword[key] + .35 * semantic[key]
                    for key in bm25}
        if method == "hybrid":
            return {key: .75 * bm25[key] + .25 * keyword[key] for key in bm25}
        if method == "learned" and weights is not None:
            return {key: sum(weight * feature for weight, feature in zip(
                weights, (keyword[key], bm25[key])
            )) for key in bm25}
        raise ValueError(f"{method} needs {'trained weights' if method == 'learned' else 'a local model'}")
