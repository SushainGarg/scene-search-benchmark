import pandas as pd
import pytest
from factor_pipeline.core import Corpus, Item, Qrels, QuerySet, Run, SensorRef, View, build_corpus, build_qrels, build_queries, dataset_from_config
from factor_pipeline.core.types import DatasetGraph

CFG = {
    "id_col": "file_id",
    "views": {
        "camera_frame": {"modality": "camera", "uri_col": "camera_file"},
        "lidar_sweep": {"modality": "lidar", "uri_col": "lidar_file"},
        "can_window": {"modality": "can", "uri_col": "can_file"},
        "sequence": {"modality": "camera", "granularity": "scene", "id_col": "sequence_id"},
        "text": {"modality": "text", "granularity": "text", "generated": True},
    },
    "relations": [
        {"src": "camera_frame", "dst": "lidar_sweep", "kind": "aligned"},
        {"src": "camera_frame", "dst": "can_window", "kind": "aligned"},
        {"src": "camera_frame", "dst": "sequence", "kind": "parent", "key": "sequence_id"},
    ],
}


@pytest.fixture
def metadata():
    return pd.DataFrame({
        "file_id": ["f0", "f1", "f2", "f3"],
        "camera_file": ["f0.jpg", "f1.jpg", "f2.jpg", "f3.jpg"],
        "lidar_file": ["f0.bin", "f1.bin", "f2.bin", "f3.bin"],
        "can_file": ["drive.parquet"] * 4,
        "sequence_id": ["s0", "s0", "s1", "s1"],
        "weather": ["Cloudy", "Clear", "Cloudy", "Rainy"],
        "num_cars": [0, 3, 1, 5],
    })


@pytest.fixture
def dataset(metadata):
    return dataset_from_config(CFG, metadata)


class TestDataset:

    def test_views_become_corpora(self, dataset):
        assert set(dataset.corpora) == {"camera_frame", "lidar_sweep", "can_window", "sequence"}
        assert len(dataset.corpora["camera_frame"]) == 4
        assert dataset.corpora["sequence"].ids == ["s0", "s1"]

    def test_sources_per_modality(self, dataset):
        camera = dataset.corpora["camera_frame"].get("f0").sources["camera"]
        lidar = dataset.corpora["lidar_sweep"].get("f0").sources["lidar"]
        assert (camera.uri, camera.fmt) == ("f0.jpg", "jpg")
        assert (lidar.modality, lidar.fmt) == ("lidar", "bin")

    def test_aligned_edges_both_directions(self, dataset):
        assert dataset.graph.neighbours("f1", "camera_frame", "lidar_sweep") == {"f1"}
        assert dataset.graph.neighbours("f1", "lidar_sweep", "camera_frame") == {"f1"}
        assert dataset.graph.neighbours("f1", "camera_frame", "can_window") == {"f1"}

    def test_parent_edges_and_parent_id(self, dataset):
        assert dataset.graph.neighbours("f0", "camera_frame", "sequence", "parent") == {"s0"}
        assert dataset.graph.neighbours("s1", "sequence", "camera_frame", "parent") == {"f2", "f3"}
        assert dataset.corpora["camera_frame"].get("f2").parent_id == "s1"

    def test_unknown_edge_is_empty(self, dataset):
        assert dataset.graph.neighbours("f0", "camera_frame", "text") == set()


class TestCorpusFilter:

    def test_list_filter(self, dataset):
        assert dataset.corpora["camera_frame"].filter({"weather": ["Cloudy"]}) == ["f0", "f2"]

    def test_range_filter(self, dataset):
        assert dataset.corpora["camera_frame"].filter({"num_cars": {"min": 1, "max": 3}}) == ["f1", "f2"]

    def test_missing_column(self, dataset):
        assert dataset.corpora["camera_frame"].filter({"not_a_column": ["x"]}) == []


class TestQueryBuilders:

    def test_metadata_fields(self, dataset):
        qs = build_queries({"view": "text", "from": "metadata_fields", "fields": ["weather", "not_a_column"]}, dataset)
        assert [q.query_id for q in qs] == ["weather=Clear", "weather=Cloudy", "weather=Rainy"]
        assert qs[1].content == "Cloudy weather"
        assert qs[1].meta["filter"] == {"weather": ["Cloudy"]}

    def test_unique_classes(self, dataset):
        qs = build_queries({"view": "text", "from": "unique", "fields": ["weather"]}, dataset)
        assert [q.meta["label"] for q in qs] == ["Clear", "Cloudy", "Rainy"]
        assert all(q.meta["field"] == "weather" for q in qs)

    def test_explicit_classes(self, dataset):
        qs = build_queries({"view": "text", "from": "explicit", "field": "weather", "labels": ["Sunny"]}, dataset)
        assert len(qs) == 1 and qs[0].meta["label"] == "Sunny"

    def test_csv(self, dataset, tmp_path):
        path = tmp_path / "q.csv"
        pd.DataFrame({
            "query_id": [1, 2],
            "category": ["weather", "hazard"],
            "query": ["cloudy road", "deer on road"],
            "meta": ['{"weather": ["Cloudy"]}', None],
        }).to_csv(path, index=False)
        qs = build_queries({"view": "text", "from": "csv", "path": str(path)}, dataset)
        assert [q.query_id for q in qs] == ["1", "2"]
        assert qs[0].meta["filter"] == {"weather": ["Cloudy"]}
        assert "filter" not in qs[1].meta

    def test_sample_is_seeded(self, dataset):
        spec = {"view": "camera_frame", "from": "sample", "n": 2, "seed": 3}
        first, second = build_queries(spec, dataset), build_queries(spec, dataset)
        assert [q.content for q in first] == [q.content for q in second]
        assert len(first) == 2 and all(q.content in dataset.corpora["camera_frame"] for q in first)

    def test_unknown_source(self, dataset):
        with pytest.raises(ValueError):
            build_queries({"view": "text", "from": "nope"}, dataset)


class TestQrels:

    def test_filter_rule(self, dataset):
        qs = build_queries({"view": "text", "from": "metadata_fields", "fields": ["weather"]}, dataset)
        qrels = build_qrels({"rule": "filter"}, qs, dataset, dataset.corpora["camera_frame"])
        assert qrels["weather=Cloudy"] == {"f0": 1, "f2": 1}
        assert qrels.total_relevant("weather=Cloudy") == 2
        assert qrels.base_rate("weather=Cloudy", 4) == 0.5

    def test_aligned_rule_cross_modal(self, dataset):
        qs = build_queries({"view": "camera_frame", "from": "all"}, dataset)
        qrels = build_qrels({"rule": "aligned"}, qs, dataset, dataset.corpora["lidar_sweep"])
        assert qrels["f1"] == {"f1": 1}

    def test_attribute_match_generated_source(self, dataset):
        source = build_corpus({"view": "text", "from": "unique", "fields": ["weather"]}, dataset)
        qs = build_queries({"view": "camera_frame", "from": "all"}, dataset)
        qrels = build_qrels({"rule": "attribute_match", "field": "weather"}, qs, dataset, source)
        assert qrels["f0"] == {"weather=Cloudy": 1}
        assert qrels["f3"] == {"weather=Rainy": 1}

    def test_attribute_match_same_view_excludes_self(self, dataset):
        qs = build_queries({"view": "camera_frame", "from": "all"}, dataset)
        qrels = build_qrels({"rule": "attribute_match", "field": "weather"}, qs, dataset, dataset.corpora["camera_frame"])
        assert qrels["f0"] == {"f2": 1}
        assert qrels["f1"] == {}

    def test_lift_frames_to_sequences(self, dataset):
        lifted = Qrels({"q": {"f0": 1, "f2": 2}}).lift(dataset.graph, "camera_frame", "sequence")
        assert lifted == {"q": {"s0": 1, "s1": 2}}


class TestRoundTrips:

    def test_multimodal_corpus_jsonl(self, tmp_path):
        items = [
            Item("w0", "window", 12.0, 22.0, sources={"can": SensorRef("can", "drive.parquet", "vehicle_bus", "parquet", 12.0, 22.0)}, meta={"speed": 13.4}),
            Item("c0", "clip", 0.0, 10.0, parent_id="s0", sources={"camera": SensorRef("camera", "drive.mp4", "CAM_FRONT", "mp4")}),
        ]
        Corpus(View("mixed", "can"), items).to_jsonl(tmp_path / "corpus.jsonl")
        loaded = Corpus.from_jsonl(View("mixed", "can"), tmp_path / "corpus.jsonl")
        assert list(loaded) == items

    def test_graph_jsonl(self, dataset, tmp_path):
        dataset.graph.to_jsonl(tmp_path / "graph.jsonl")
        loaded = DatasetGraph.from_jsonl(dataset.views, tmp_path / "graph.jsonl")
        assert loaded.neighbours("s0", "sequence", "camera_frame", "parent") == {"f0", "f1"}

    def test_queries_jsonl(self, dataset, tmp_path):
        qs = build_queries({"view": "text", "from": "metadata_fields", "fields": ["weather"]}, dataset)
        qs.to_jsonl(tmp_path / "q.jsonl")
        assert QuerySet.from_jsonl(tmp_path / "q.jsonl") == qs

    def test_qrels_tsv_and_run_trec(self, tmp_path):
        Qrels({"q1": {"a": 1, "b": 2}}).to_tsv(tmp_path / "qrels.tsv")
        assert Qrels.from_tsv(tmp_path / "qrels.tsv") == {"q1": {"a": 1, "b": 2}}
        Run({"q1": [("a", 0.9), ("b", 0.5)]}).to_trec(tmp_path / "run.trec", "m")
        assert Run.from_trec(tmp_path / "run.trec") == {"q1": [("a", 0.9), ("b", 0.5)]}


class TestDataRecordCompat:

    def test_datarecord_is_item(self):
        from factor_pipeline.ingestion.models import DataRecord
        record = DataRecord(id="x", location="s3://bucket/a/x.jpg")
        assert isinstance(record, Item)
        assert (record.id, record.location) == ("x", "s3://bucket/a/x.jpg")
        assert record.sources["camera"].fmt == "jpg"
