import itertools
import random
import unittest

from skillrouter.catalog import Catalog, Skill
from skillrouter.router import Router
from skillrouter.selection import select


class RouterTests(unittest.TestCase):
    def test_dependency_validation(self):
        with self.assertRaisesRegex(ValueError, "unknown dependency"):
            Catalog([Skill("a", "alpha", 1, depends_on=("b",))])
        with self.assertRaisesRegex(ValueError, "cycle"):
            Catalog([Skill("a", "alpha", 1, depends_on=("b",)),
                     Skill("b", "beta", 1, depends_on=("a",))])

    def test_shared_dependency_and_capability(self):
        router = Router(Catalog([
            Skill("base", "reference", 2, requires=("python",)),
            Skill("a", "task", 2, depends_on=("base",)),
            Skill("b", "task", 2, depends_on=("base",)),
        ]))
        blocked = router.route("task", 6)
        self.assertEqual(blocked["selected"], [])
        self.assertEqual(blocked["ranking"][0]["missing"], ["python"])
        route = router.route("task", 6, capabilities=("python",))
        self.assertEqual(route["selected"], ["base", "a", "b"])
        self.assertEqual(route["used_tokens"], 6)
        self.assertEqual(router.route("task", 0, capabilities=("python",))["selected"], [])
        self.assertEqual(router.route("unmatched", 6, capabilities=("python",))["selected"], [])

    def test_feedback_breaks_equal_relevance(self):
        catalog = Catalog([Skill("a", "task", 5), Skill("b", "task", 5)])
        router = Router(catalog, {"a": {"failure": 9}, "b": {"success": 9}})
        self.assertEqual(router.route("task", 5, method="keyword")["selected"], ["b"])

    def test_search_can_improve_greedy_and_limit_preserves_feasibility(self):
        catalog = Catalog([Skill("a", "task", 6), Skill("b", "task", 5), Skill("c", "task", 5)])
        values = {"a": 9, "b": 8, "c": 7}
        args = catalog, list(values), values, 10
        self.assertEqual(select(*args, "greedy", 100).ids, {"a"})
        bounded = select(*args, "optimal", 1)
        self.assertFalse(bounded.optimal)
        self.assertLessEqual(catalog.cost(bounded.ids), 10)
        complete = select(*args, "optimal", 100)
        self.assertTrue(complete.optimal)
        self.assertEqual(complete.ids, {"b", "c"})

    def test_search_matches_brute_force_with_shared_dependencies(self):
        randomizer = random.Random(84)
        keys = tuple("abcdefg")
        for trial in range(80):
            with self.subTest(trial=trial):
                catalog = Catalog([
                    Skill(key, "task", randomizer.randint(1, 8),
                          depends_on=tuple(dep for dep in keys[:index] if randomizer.random() < .25))
                    for index, key in enumerate(keys)
                ])
                values = {key: randomizer.randint(0, 8) for key in keys}
                budget = randomizer.randrange(24)
                roots = [key for key in keys if values[key]]
                expected = (0, 0)
                for size in range(len(roots) + 1):
                    for subset in itertools.combinations(roots, size):
                        ids = frozenset().union(*(catalog.closures[key] for key in subset))
                        cost = catalog.cost(ids)
                        if cost <= budget:
                            expected = max(expected, (sum(values[key] for key in ids), -cost))
                result = select(catalog, roots, values, budget, "optimal", 10_000)
                self.assertTrue(result.optimal)
                self.assertEqual((result.utility, -catalog.cost(result.ids)), expected)
