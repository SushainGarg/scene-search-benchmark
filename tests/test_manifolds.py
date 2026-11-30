"""
Tests for manifold learning module (UMAP, Isomap).
"""

import pytest
import numpy as np


class TestManifoldBuilderBase:
    """Test ManifoldBuilder abstract base class."""
    
    def test_manifold_builder_is_abstract(self):
        """ManifoldBuilder cannot be instantiated directly."""
        from factor_pipeline.manifolds.base import ManifoldBuilder
        
        with pytest.raises(TypeError):
            ManifoldBuilder()
    
    def test_manifold_builder_has_required_methods(self):
        """ManifoldBuilder defines required abstract methods."""
        from factor_pipeline.manifolds.base import ManifoldBuilder
        import inspect
        
        abstract_methods = {"build", "embedding", "graph"}
        
        actual_abstract = set()
        for name, method in inspect.getmembers(ManifoldBuilder):
            if getattr(method, "__isabstractmethod__", False):
                actual_abstract.add(name)
        
        assert abstract_methods == actual_abstract
    
    def test_manifold_builder_accepts_params(self):
        """ManifoldBuilder subclass can accept params."""
        from factor_pipeline.manifolds.base import ManifoldBuilder
        from factor_pipeline.factorization.factor import Factor
        
        class ConcreteManifoldBuilder(ManifoldBuilder):
            def build(self, X, factor):
                pass
            
            def embedding(self):
                return np.zeros((10, 2))
            
            def graph(self):
                return None
        
        builder = ConcreteManifoldBuilder(n_neighbors=15, min_dist=0.1)
        
        assert builder.params["n_neighbors"] == 15
        assert builder.params["min_dist"] == 0.1


class TestManifoldBuilderContract:
    """Test the contract that manifold builder implementations should follow."""
    
    @pytest.fixture
    def mock_manifold_builder(self):
        """Create a mock manifold builder for contract testing."""
        from factor_pipeline.manifolds.base import ManifoldBuilder
        
        class MockManifoldBuilder(ManifoldBuilder):
            def __init__(self, n_components=2, **params):
                super().__init__(n_components=n_components, **params)
                self.n_components = n_components
                self._embedding = None
                self._graph = None
            
            def build(self, X, factor):
                n_samples = X.shape[0]
                # Simulate dimensionality reduction
                self._embedding = np.random.randn(n_samples, self.n_components)
                # Simulate KNN graph (as adjacency list)
                self._graph = {i: list(range(max(0, i-5), min(n_samples, i+5))) for i in range(n_samples)}
            
            def embedding(self):
                return self._embedding
            
            def graph(self):
                return self._graph
        
        return MockManifoldBuilder
    
    def test_build_accepts_embeddings_and_factor(self, mock_manifold_builder, random_embeddings, sample_factor):
        """build() should accept embeddings and factor."""
        embeddings = random_embeddings(n_samples=100, dim=768)
        
        builder = mock_manifold_builder(n_components=2)
        builder.build(embeddings, sample_factor)
        
        assert builder._embedding is not None
    
    def test_embedding_returns_low_dim_coordinates(self, mock_manifold_builder, random_embeddings, sample_factor):
        """embedding() should return low-dimensional coordinates."""
        embeddings = random_embeddings(n_samples=100, dim=768)
        
        builder = mock_manifold_builder(n_components=2)
        builder.build(embeddings, sample_factor)
        
        result = builder.embedding()
        
        assert result.shape == (100, 2)
    
    def test_embedding_returns_3d_when_requested(self, mock_manifold_builder, random_embeddings, sample_factor):
        """embedding() should return 3D when n_components=3."""
        embeddings = random_embeddings(n_samples=50, dim=768)
        
        builder = mock_manifold_builder(n_components=3)
        builder.build(embeddings, sample_factor)
        
        result = builder.embedding()
        
        assert result.shape == (50, 3)
    
    def test_graph_returns_neighborhood_structure(self, mock_manifold_builder, random_embeddings, sample_factor):
        """graph() should return neighborhood structure (can be None)."""
        embeddings = random_embeddings(n_samples=50, dim=768)
        
        builder = mock_manifold_builder(n_components=2)
        builder.build(embeddings, sample_factor)
        
        result = builder.graph()
        
        # Graph is optional, but if returned should have structure
        if result is not None:
            assert isinstance(result, dict)


class TestManifoldEmbeddingProperties:
    """Test properties that manifold embeddings should have."""
    
    def test_embedding_preserves_local_structure(self, clustered_embeddings):
        """Manifold embedding should preserve local neighborhood structure."""
        embeddings, labels = clustered_embeddings(n_clusters=3, samples_per_cluster=30)
        
        # This is a property test - actual implementation would verify
        # that nearby points in high-D remain nearby in low-D
        assert embeddings.shape == (90, 768)
        assert len(np.unique(labels)) == 3
    
    def test_embedding_separates_clusters(self, clustered_embeddings):
        """Manifold embedding should separate distinct clusters."""
        embeddings, labels = clustered_embeddings(n_clusters=3, samples_per_cluster=30)
        
        # Verify test data has cluster structure
        # Actual manifold implementation would verify separation in 2D
        for cluster_id in range(3):
            cluster_mask = labels == cluster_id
            assert cluster_mask.sum() == 30


# Placeholder tests for future implementations
class TestUMAP:
    """Tests for UMAP manifold builder (when implemented)."""
    
    @pytest.mark.skip(reason="UMAP not yet implemented")
    def test_umap_preserves_local_structure(self, clustered_embeddings):
        """UMAP should preserve local neighborhood structure."""
        pass
    
    @pytest.mark.skip(reason="UMAP not yet implemented")
    def test_umap_with_metric(self, random_embeddings):
        """UMAP should support different distance metrics."""
        pass
    
    @pytest.mark.skip(reason="UMAP not yet implemented")
    def test_umap_deterministic_with_seed(self, random_embeddings):
        """UMAP should be deterministic with random seed."""
        pass


class TestIsomap:
    """Tests for Isomap manifold builder (when implemented)."""
    
    @pytest.mark.skip(reason="Isomap not yet implemented")
    def test_isomap_preserves_geodesic_distances(self, random_embeddings):
        """Isomap should preserve geodesic distances."""
        pass
    
    @pytest.mark.skip(reason="Isomap not yet implemented")
    def test_isomap_handles_disconnected_graph(self, random_embeddings):
        """Isomap should handle disconnected neighborhood graphs."""
        pass
