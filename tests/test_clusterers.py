"""
Tests for clustering module (base class and implementations).
"""

import pytest
import numpy as np


class TestClustererBase:
    """Test Clusterer abstract base class."""
    
    def test_clusterer_is_abstract(self):
        """Clusterer cannot be instantiated directly."""
        from factor_pipeline.clustering.base import Clusterer
        
        with pytest.raises(TypeError):
            Clusterer()
    
    def test_clusterer_has_required_methods(self):
        """Clusterer defines required abstract methods."""
        from factor_pipeline.clustering.base import Clusterer
        import inspect
        
        abstract_methods = {"labels", "soft_labels"}
        
        actual_abstract = set()
        for name, method in inspect.getmembers(Clusterer):
            if getattr(method, "__isabstractmethod__", False):
                actual_abstract.add(name)
        
        assert abstract_methods == actual_abstract
    
    def test_clusterer_accepts_params(self):
        """Clusterer subclass can accept params."""
        from factor_pipeline.clustering.base import Clusterer
        
        class ConcreteClusterer(Clusterer):
            def labels(self):
                return np.array([0, 1, 0])
            
            def soft_labels(self):
                return np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2]])
        
        clusterer = ConcreteClusterer(n_clusters=3, min_samples=5)
        
        assert clusterer.params["n_clusters"] == 3
        assert clusterer.params["min_samples"] == 5


class TestClustererContract:
    """Test the contract that clusterer implementations should follow."""
    
    @pytest.fixture
    def mock_clusterer(self):
        """Create a mock clusterer implementation for testing."""
        from factor_pipeline.clustering.base import Clusterer
        
        class MockClusterer(Clusterer):
            def __init__(self, labels_result, soft_labels_result, **params):
                super().__init__(**params)
                self._labels = labels_result
                self._soft_labels = soft_labels_result
            
            def labels(self):
                return self._labels
            
            def soft_labels(self):
                return self._soft_labels
        
        return MockClusterer
    
    def test_labels_returns_ndarray(self, mock_clusterer):
        """labels() should return numpy array."""
        labels = np.array([0, 1, 2, 0, 1])
        soft = np.random.rand(5, 3)
        
        clusterer = mock_clusterer(labels, soft)
        result = clusterer.labels()
        
        assert isinstance(result, np.ndarray)
    
    def test_soft_labels_returns_probabilities(self, mock_clusterer):
        """soft_labels() should return probability matrix."""
        labels = np.array([0, 1, 2])
        soft = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8]
        ])
        
        clusterer = mock_clusterer(labels, soft)
        result = clusterer.soft_labels()
        
        assert result.shape == (3, 3)
        # Each row should sum to ~1 (probabilities)
        np.testing.assert_array_almost_equal(result.sum(axis=1), [1.0, 1.0, 1.0])


class TestClusteringHelpers:
    """Test clustering helper functions and utilities."""
    
    def test_cluster_quality_with_known_clusters(self, clustered_embeddings):
        """Verify clustering quality metrics on known clustered data."""
        embeddings, true_labels = clustered_embeddings(n_clusters=3, samples_per_cluster=30)
        
        # For now, just verify the fixture works
        assert embeddings.shape == (90, 768)
        assert len(true_labels) == 90
        assert len(np.unique(true_labels)) == 3


# Placeholder tests for future implementations
class TestHDBSCAN:
    """Tests for HDBSCAN clusterer (when implemented)."""
    
    @pytest.mark.skip(reason="HDBSCAN not yet implemented")
    def test_hdbscan_finds_clusters(self, clustered_embeddings):
        """HDBSCAN should find clusters in well-separated data."""
        pass
    
    @pytest.mark.skip(reason="HDBSCAN not yet implemented")
    def test_hdbscan_handles_noise(self, random_embeddings):
        """HDBSCAN should handle noise points."""
        pass


class TestDBSCAN:
    """Tests for DBSCAN clusterer (when implemented)."""
    
    @pytest.mark.skip(reason="DBSCAN not yet implemented")
    def test_dbscan_finds_clusters(self, clustered_embeddings):
        """DBSCAN should find clusters with appropriate eps."""
        pass
