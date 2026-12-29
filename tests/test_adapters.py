from pathlib import Path
import unittest
from unittest.mock import patch

from skillrouter.catalog import Catalog, Skill
from skillrouter.evaluation import cases_from, evaluate, train
from skillrouter.models import Ollama
from skillrouter.router import Router

DATA = Path(__file__).resolve().parents[1] / "skillrouter" / "data"


class ModelAndBenchmarkTests(unittest.TestCase):
    def test_embedding_and_hybrid_use_local_model_scores(self):
        router = Router(Catalog([Skill("a", "task", 5), Skill("b", "other", 5)]))
        model = Ollama("local-test")
        with patch.object(model, "post", side_effect=[
            {"embeddings": [[0, 1], [1, 0]]},
            {"embeddings": [[1, 0]]},
            {"embeddings": [[1, 0]]},
        ]) as request:
            embedded = router.route("task", 5, method="embedding", model=model)
            mixed = router.route("task", 5, method="hybrid", model=model)
        self.assertEqual(embedded["selected"], ["b"])
        self.assertEqual(mixed["selected"], ["a"])
        self.assertEqual(request.call_count, 3)
        self.assertEqual(request.call_args.args[0], "/api/embed")

    def test_chat_output_is_validated(self):
        catalog = Catalog([Skill("a", "task", 5)])
        model = Ollama("local-test")
        with patch.object(model, "post", return_value={"message": {"content": '{"a": 0.8}'}}):
            self.assertEqual(Router(catalog).route("task", 5, method="llm", model=model)
                             ["selected"], ["a"])
        with patch.object(model, "post", return_value={"message": {"content": '{"other": 1}'}}):
            with self.assertRaisesRegex(ValueError, "invalid reranking"):
                model.rerank("task", catalog, {"a": 1})
        with self.assertRaisesRegex(ValueError, "loopback"):
            Ollama("local-test", "http://example.com:11434")

    def test_default_train_and_eval_have_disjoint_queries(self):
        catalog = Catalog.from_file(DATA / "catalog.json")
        router = Router(catalog)
        training = cases_from(DATA / "training.json", catalog)
        held_out = cases_from(DATA / "evaluation.json", catalog)
        self.assertFalse({row["query"] for row in training} & {row["query"] for row in held_out})
        weights = train(router.ranker, training)
        results = evaluate(router, held_out, ["bm25", "learned"], ["greedy", "optimal"],
                           weights=weights)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(0 <= row["bundle_recall"] <= 1 for row in results))
