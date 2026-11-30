"""
Tests for similarity backends and search functionality.
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch


class TestSimilarityBackendBase:
    """Test SimilarityBackend abstract base class."""
    
    def test_backend_is_abstract(self):
        """SimilarityBackend cannot be instantiated directly."""
        from factor_pipeline.similarity.backends.base import SimilarityBackend
        
        with pytest.raises(TypeError):
            SimilarityBackend()


class TestFaissBackend:
    """Test FaissBackend implementation."""
    
    @pytest.fixture
    def faiss_backend(self):
        """Create FaissBackend with default config."""
        from factor_pipeline.similarity.backends.faiss import FaissBackend
        
        return FaissBackend(
            embedding_dim=768,
            metric="cosine",
            index_type="flat",
            top_k=10,
            sample_size=1000
        )
    
    @pytest.fixture
    def embedding_batch(self):
        """Create sample embedding batch."""
        from factor_pipeline.similarity.models import EmbeddingBatch
        
        n_samples = 50
        return EmbeddingBatch(
            vectors=np.random.randn(n_samples, 768).astype(np.float32),
            dataset_ids=[f"id_{i}" for i in range(n_samples)],
            locations=[f"/path/to/img_{i}.jpg" for i in range(n_samples)]
        )
    
    def test_init_sets_parameters(self):
        """__init__ correctly sets all parameters."""
        from factor_pipeline.similarity.backends.faiss import FaissBackend
        
        backend = FaissBackend(
            embedding_dim=512,
            metric="l2",
            index_type="ivf",
            top_k=5,
            n_clusters=32,
            nprobe=4
        )
        
        assert backend.emb_dim == 512
        assert backend.index_type == "ivf"
        assert backend.k == 5
        assert backend.n_clusters == 32
        assert backend.nprobe == 4
    
    def test_normalise_returns_normalized_vectors(self, faiss_backend):
        """_normalise returns L2-normalized vectors."""
        vectors = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
        
        normalized = faiss_backend._normalise(vectors)
        
        norms = np.linalg.norm(normalized, axis=1)
        np.testing.assert_array_almost_equal(norms, [1.0, 1.0])
    
    def test_normalise_returns_contiguous_array(self, faiss_backend):
        """_normalise returns contiguous float32 array."""
        vectors = np.array([[1.0, 2.0]], dtype=np.float64)
        
        normalized = faiss_backend._normalise(vectors)
        
        assert normalized.dtype == np.float32
        assert normalized.flags['C_CONTIGUOUS']
    
    def test_fit_single_batch(self, faiss_backend, embedding_batch):
        """fit() with single EmbeddingBatch builds index."""
        faiss_backend.fit(embedding_batch)
        
        assert faiss_backend.index is not None
        assert faiss_backend.n_samples == len(embedding_batch.vectors)
    
    def test_fit_populates_buffers(self, faiss_backend, embedding_batch):
        """fit() populates dataset_id and path buffers."""
        faiss_backend.fit(embedding_batch)
        
        assert len(faiss_backend.dataset_id_buffer) == len(embedding_batch.dataset_ids)
        assert len(faiss_backend.path_buffer) == len(embedding_batch.locations)
    
    def test_fit_multiple_batches(self, faiss_backend):
        """fit() with iterator accumulates samples."""
        from factor_pipeline.similarity.models import EmbeddingBatch
        
        batches = [
            EmbeddingBatch(
                vectors=np.random.randn(20, 768).astype(np.float32),
                dataset_ids=[f"batch{i}_id_{j}" for j in range(20)],
                locations=[f"/path/batch{i}/img_{j}.jpg" for j in range(20)]
            )
            for i in range(3)
        ]
        
        faiss_backend.fit(iter(batches))
        
        assert faiss_backend.n_samples == 60
    
    def test_neighborhood_returns_knn_results(self, faiss_backend, embedding_batch):
        """neighborhood() returns KNN for sample buffer."""
        faiss_backend.fit(embedding_batch)
        
        result = faiss_backend.neighborhood()
        
        assert result["type"] == "knn"
        assert "distances" in result
        assert "indexes" in result
        assert "images" in result
    
    def test_search_returns_query_results(self, faiss_backend, embedding_batch):
        """search() returns QuerySearchResult for each query."""
        from factor_pipeline.similarity.models import QuerySearchResult
        
        faiss_backend.fit(embedding_batch)
        
        queries = ["query 1", "query 2"]
        query_embeddings = np.random.randn(2, 768).astype(np.float32)
        
        results = faiss_backend.search(queries, query_embeddings, k=5)
        
        assert len(results) == 2
        assert all(isinstance(r, QuerySearchResult) for r in results)
    
    def test_search_result_contains_paths(self, faiss_backend, embedding_batch):
        """search() results include paths from buffer."""
        faiss_backend.fit(embedding_batch)
        
        queries = ["test query"]
        query_embeddings = np.random.randn(1, 768).astype(np.float32)
        
        results = faiss_backend.search(queries, query_embeddings, k=3)
        
        assert len(results[0].paths) == 3
        assert all(p.startswith("/path/") for p in results[0].paths)
    
    def test_search_result_contains_dataset_ids(self, faiss_backend, embedding_batch):
        """search() results include dataset_ids from buffer."""
        faiss_backend.fit(embedding_batch)
        
        queries = ["test query"]
        query_embeddings = np.random.randn(1, 768).astype(np.float32)
        
        results = faiss_backend.search(queries, query_embeddings, k=3)
        
        assert len(results[0].dataset_ids) == 3
        assert all(id_.startswith("id_") for id_ in results[0].dataset_ids)
    
    def test_search_with_torch_tensor(self, faiss_backend, embedding_batch):
        """search() handles PyTorch tensors."""
        faiss_backend.fit(embedding_batch)
        
        # Mock a PyTorch tensor
        mock_tensor = MagicMock()
        mock_tensor.cpu.return_value.numpy.return_value = np.random.randn(1, 768).astype(np.float32)
        
        results = faiss_backend.search(["query"], mock_tensor, k=3)
        
        mock_tensor.cpu.assert_called_once()
        assert len(results) == 1
    
    def test_clone_creates_new_instance(self, faiss_backend):
        """clone() creates new instance with same parameters."""
        clone = faiss_backend.clone()
        
        assert clone is not faiss_backend
        assert clone.emb_dim == faiss_backend.emb_dim
        assert clone.params == faiss_backend.params
        assert clone.index is None  # Clone starts fresh
    
    def test_ivf_index_creation(self):
        """IVF index type creates trainable index."""
        from factor_pipeline.similarity.backends.faiss import FaissBackend
        from factor_pipeline.similarity.models import EmbeddingBatch
        
        backend = FaissBackend(
            embedding_dim=768,
            index_type="ivf",
            n_clusters=10,
            nprobe=2
        )
        
        # IVF needs enough samples to train
        batch = EmbeddingBatch(
            vectors=np.random.randn(100, 768).astype(np.float32),
            dataset_ids=[f"id_{i}" for i in range(100)],
            locations=[f"/path/{i}.jpg" for i in range(100)]
        )
        
        backend.fit(batch)
        
        assert backend.index is not None
    
    def test_sample_buffer_respects_max_size(self):
        """Sample buffer stops growing at max_samples."""
        from factor_pipeline.similarity.backends.faiss import FaissBackend
        from factor_pipeline.similarity.models import EmbeddingBatch
        
        backend = FaissBackend(
            embedding_dim=768,
            sample_size=50  # Small buffer
        )
        
        # Add more samples than buffer size
        batch = EmbeddingBatch(
            vectors=np.random.randn(100, 768).astype(np.float32),
            dataset_ids=[f"id_{i}" for i in range(100)],
            locations=[f"/path/{i}.jpg" for i in range(100)]
        )
        
        backend.fit(batch)
        
        assert len(backend.sample_buffer) == 50


class TestQuerySearchResult:
    """Test QuerySearchResult dataclass."""
    
    def test_query_search_result_creation(self):
        """QuerySearchResult stores all fields."""
        from factor_pipeline.similarity.models import QuerySearchResult
        
        result = QuerySearchResult(
            query_idx=0,
            query_data="test query",
            distances=np.array([0.1, 0.2, 0.3]),
            indexes=np.array([5, 10, 15]),
            query_embeddings=np.zeros(768),
            paths=["/a.jpg", "/b.jpg", "/c.jpg"],
            dataset_ids=["id_5", "id_10", "id_15"]
        )
        
        assert result.query_idx == 0
        assert result.query_data == "test query"
        assert len(result.distances) == 3
        assert len(result.paths) == 3


class TestEmbeddingBatch:
    """Test EmbeddingBatch dataclass."""
    
    def test_embedding_batch_creation(self):
        """EmbeddingBatch stores vectors and metadata."""
        from factor_pipeline.similarity.models import EmbeddingBatch
        
        batch = EmbeddingBatch(
            vectors=np.random.randn(10, 768).astype(np.float32),
            dataset_ids=[f"id_{i}" for i in range(10)],
            locations=[f"/path/{i}.jpg" for i in range(10)]
        )
        
        assert batch.vectors.shape == (10, 768)
        assert len(batch.dataset_ids) == 10
        assert len(batch.locations) == 10
    
    def test_embedding_batch_optional_fields(self):
        """EmbeddingBatch works with None metadata."""
        from factor_pipeline.similarity.models import EmbeddingBatch
        
        batch = EmbeddingBatch(
            vectors=np.random.randn(5, 768).astype(np.float32),
            dataset_ids=None,
            locations=None
        )
        
        assert batch.dataset_ids is None
        assert batch.locations is None
