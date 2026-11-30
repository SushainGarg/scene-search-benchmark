"""
Tests for storage backends (Qdrant, base VectorStore).
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch, call
import uuid


class TestVectorStoreBase:
    """Test the VectorStore abstract base class."""
    
    def test_cannot_instantiate_abstract_class(self):
        """VectorStore is abstract and cannot be instantiated directly."""
        from factor_pipeline.storage.base import VectorStore
        
        with pytest.raises(TypeError):
            VectorStore()
    
    def test_required_methods(self):
        """VectorStore defines all required abstract methods."""
        from factor_pipeline.storage.base import VectorStore
        import inspect
        
        abstract_methods = {
            "create_collection",
            "collection_info",
            "vector_dim",
            "count",
            "upsert",
            "delete",
            "exists",
            "scroll",
        }
        
        # Get actual abstract methods
        actual_abstract = set()
        for name, method in inspect.getmembers(VectorStore):
            if getattr(method, "__isabstractmethod__", False):
                actual_abstract.add(name)
        
        assert abstract_methods == actual_abstract


class TestQdrantVectorStore:
    """Test QdrantVectorStore implementation."""
    
    @pytest.fixture
    def qdrant_store(self, mock_qdrant_client):
        """Create QdrantVectorStore with mocked client."""
        with patch("factor_pipeline.storage.qdrant.QdrantClient") as mock_cls:
            mock_cls.return_value = mock_qdrant_client
            from factor_pipeline.storage.qdrant import QdrantVectorStore
            store = QdrantVectorStore(host="localhost", port=6333)
            return store
    
    def test_init_creates_client(self):
        """QdrantVectorStore creates client with correct host/port."""
        with patch("factor_pipeline.storage.qdrant.QdrantClient") as mock_cls:
            from factor_pipeline.storage.qdrant import QdrantVectorStore
            
            store = QdrantVectorStore(host="test-host", port=1234)
            
            mock_cls.assert_called_once_with(host="test-host", port=1234)
    
    def test_create_collection_cosine(self, qdrant_store, mock_qdrant_client):
        """create_collection creates collection with cosine distance."""
        from qdrant_client.models import Distance
        
        qdrant_store.create_collection(
            collection_name="test_collection",
            vector_dim=768,
            metric="cosine"
        )
        
        mock_qdrant_client.recreate_collection.assert_called_once()
        call_kwargs = mock_qdrant_client.recreate_collection.call_args
        assert call_kwargs.kwargs["collection_name"] == "test_collection"
    
    def test_create_collection_l2(self, qdrant_store, mock_qdrant_client):
        """create_collection supports L2 distance."""
        qdrant_store.create_collection(
            collection_name="test_collection",
            vector_dim=512,
            metric="l2"
        )
        
        mock_qdrant_client.recreate_collection.assert_called_once()
    
    def test_exists_delegates_to_client(self, qdrant_store, mock_qdrant_client):
        """exists() delegates to client.collection_exists()."""
        mock_qdrant_client.collection_exists.return_value = True
        
        result = qdrant_store.exists("my_collection")
        
        assert result is True
        mock_qdrant_client.collection_exists.assert_called_once_with(
            collection_name="my_collection"
        )
    
    def test_count_returns_count(self, qdrant_store, mock_qdrant_client):
        """count() returns the vector count from collection."""
        mock_qdrant_client.count.return_value = MagicMock(count=500)
        
        result = qdrant_store.count("my_collection")
        
        assert result == 500
        mock_qdrant_client.count.assert_called_once_with("my_collection")
    
    def test_upsert_converts_to_points(self, qdrant_store, mock_qdrant_client):
        """upsert() converts ids/vectors/payloads to PointStruct."""
        ids = ["id_1", "id_2"]
        vectors = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        payloads = [{"path": "/a.jpg"}, {"path": "/b.jpg"}]
        
        qdrant_store.upsert(
            collection_name="test",
            ids=ids,
            vectors=vectors,
            payloads=payloads
        )
        
        mock_qdrant_client.upsert.assert_called_once()
        call_kwargs = mock_qdrant_client.upsert.call_args
        assert call_kwargs.kwargs["collection_name"] == "test"
        assert call_kwargs.kwargs["wait"] is True
        assert len(call_kwargs.kwargs["points"]) == 2
    
    def test_upsert_without_payloads(self, qdrant_store, mock_qdrant_client):
        """upsert() works without payloads."""
        ids = ["id_1"]
        vectors = np.array([[1.0, 2.0]], dtype=np.float32)
        
        qdrant_store.upsert(
            collection_name="test",
            ids=ids,
            vectors=vectors,
            payloads=None
        )
        
        mock_qdrant_client.upsert.assert_called_once()
    
    def test_to_storage_id_is_deterministic(self, qdrant_store):
        """_to_storage_id produces deterministic UUIDs."""
        id1 = qdrant_store._to_storage_id("test_id")
        id2 = qdrant_store._to_storage_id("test_id")
        id3 = qdrant_store._to_storage_id("different_id")
        
        assert id1 == id2  # Same input -> same output
        assert id1 != id3  # Different input -> different output
        
        # Verify it's a valid UUID string
        uuid.UUID(id1)
    
    def test_scroll_delegates_to_client(self, qdrant_store, mock_qdrant_client):
        """scroll() delegates to client with correct parameters."""
        mock_qdrant_client.scroll.return_value = ([], None)
        
        qdrant_store.scroll("my_collection", offset="abc", limit=100)
        
        mock_qdrant_client.scroll.assert_called_once_with(
            "my_collection",
            offset="abc",
            limit=100,
            with_vectors=True,
            with_payload=True
        )
    
    def test_delete_delegates_to_client(self, qdrant_store, mock_qdrant_client):
        """delete() delegates to client."""
        ids = ["id_1", "id_2"]
        
        qdrant_store.delete("my_collection", ids)
        
        mock_qdrant_client.delete.assert_called_once_with(
            collection_name="my_collection",
            points_selector=ids
        )
    
    def test_collection_info_delegates_to_client(self, qdrant_store, mock_qdrant_client):
        """collection_info() returns client response."""
        mock_info = MagicMock()
        mock_qdrant_client.get_collection.return_value = mock_info
        
        result = qdrant_store.collection_info("my_collection")
        
        assert result is mock_info
        mock_qdrant_client.get_collection.assert_called_once_with("my_collection")
    
    def test_vector_dim_extracts_from_info(self, qdrant_store, mock_qdrant_client):
        """vector_dim() extracts dimension from collection info."""
        mock_info = MagicMock()
        mock_info.config.params.vectors.size = 768
        mock_qdrant_client.get_collection.return_value = mock_info
        
        result = qdrant_store.vector_dim("my_collection")
        
        assert result == 768
