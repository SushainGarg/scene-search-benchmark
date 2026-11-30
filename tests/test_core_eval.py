import numpy as np
import pandas as pd
import pytest
from factor_pipeline.core import Qrels, Query, Run, dataset_from_config
from factor_pipeline.core.evaluation import ClassificationEvaluator, RetrievalEvaluator
from factor_pipeline.core.retrieval import DenseRetriever, build_index
from factor_pipeline.metrics.retrieval import NDCGAtK, PrecisionAtK, RecallAtK, ReciprocalRank


class TestRetrievalEvaluator:

    def test_matches_reference_metrics(self):
        rel = {"a": 1, "c": 1, "e": 1, "f": 1, "g": 1}
        hits = [("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)]
        result = RetrievalEvaluator(k=4).evaluate([Query("q", "text", "x", {"filter": {"weather": ["Cloudy"]}})], Run({"q": hits}), Qrels({"q": rel}), 10)[0]
        matches = [True, False, True, False]
        for k in range(1, 5):
            data = {"true_count": sum(matches[:k]), "total_relevant": 5, "k": k}
            assert result.precision_at_k[k] == pytest.approx(PrecisionAtK().compute(data)["precision"])
            assert result.recall_at_k[k] == pytest.approx(RecallAtK().compute(data)["recall"])
            assert result.ndcg_at_k[k] == pytest.approx(NDCGAtK().compute({"matches": matches[:k], "total_relevant": 5})["ndcg"])
        assert result.reciprocal_rank == pytest.approx(ReciprocalRank().compute({"matches": matches})["mrr"])
        assert result.average_precision == pytest.approx((1 + 2 / 3) / min(5, 4))
        assert result.total_relevant == 5 and result.base_rate == 0.5
        assert result.query_fields == ["weather"] and result.retrieved_ids[2] == ["a", "b"]

    def test_query_without_relevant_items_scores_zero(self):
        result = RetrievalEvaluator(k=2).evaluate([Query("q", "text", "x")], Run({"q": [("a", 0.9)]}), Qrels({"q": {}}), 10)[0]
        assert result.precision_at_k[2] == 0.0 and result.total_relevant == 0

    def test_queries_without_qrels_are_skipped(self):
        assert RetrievalEvaluator(k=2).evaluate([Query("q", "text", "x")], Run({"q": [("a", 0.9)]}), Qrels(), 10) == []


class TestClassificationEvaluator:

    def test_accuracy_and_support(self):
        classification, bias = ClassificationEvaluator().evaluate(
            {"weather": [("f0", "Cloudy"), ("f1", "Cloudy"), ("f2", "Cloudy"), ("fx", "Clear")]},
            {"weather": {"f0": "Cloudy", "f1": "Clear", "f2": "Cloudy"}},
        )
        assert classification["weather"].accuracy == pytest.approx(2 / 3)
        assert classification["weather"].support == 3
        assert bias["weather"].category == "weather"


class _Ctx:

    def __init__(self, dataset, index):
        self.dataset = dataset
        self._index = index

    def index(self, view):
        return self._index

    def encoder(self, modality):
        raise AssertionError("item queries must not need an encoder")


class TestDenseRetriever:

    def test_item_queries_reuse_stored_vectors_and_exclude_self(self):
        metadata = pd.DataFrame({"file_id": ["f0", "f1", "f2", "f3"], "camera_file": ["f0.jpg", "f1.jpg", "f2.jpg", "f3.jpg"]})
        dataset = dataset_from_config({"id_col": "file_id", "views": {"camera_frame": {"modality": "camera", "uri_col": "camera_file"}}}, metadata)
        vectors = np.array([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        index = build_index(vectors, ["f0", "f1", "f2", "f3"], ["f0.jpg", "f1.jpg", "f2.jpg", "f3.jpg"], {"metric": "cosine", "index_type": "flat", "top_k": 3, "sample_size": 4})
        run, knn = DenseRetriever(index, "camera_frame", _Ctx(dataset, index)).retrieve([Query("f0", "camera_frame", "f0")], k=2)
        assert run["f0"][0][0] == "f1"
        assert len(run["f0"]) == 2 and all(item != "f0" for item, _ in run["f0"])
        assert len(knn) == 1
