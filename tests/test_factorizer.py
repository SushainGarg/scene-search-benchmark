"""
Tests for factorization module (PCA, NMF, ICA).
"""

import pytest
import numpy as np


class TestFactoriserBase:
    """Test Factoriser abstract base class."""
    
    def test_factoriser_is_abstract(self):
        """Factoriser cannot be instantiated directly."""
        from factor_pipeline.factorization.base import Factoriser
        
        with pytest.raises(TypeError):
            Factoriser()
    
    def test_factoriser_has_required_methods(self):
        """Factoriser defines required abstract methods."""
        from factor_pipeline.factorization.base import Factoriser
        import inspect
        
        abstract_methods = {"fit", "transforms", "extract_factors"}
        
        actual_abstract = set()
        for name, method in inspect.getmembers(Factoriser):
            if getattr(method, "__isabstractmethod__", False):
                actual_abstract.add(name)
        
        assert abstract_methods == actual_abstract
    
    def test_factoriser_accepts_params(self):
        """Factoriser subclass can accept params."""
        from factor_pipeline.factorization.base import Factoriser
        from factor_pipeline.factorization.factor import Factor
        
        class ConcreteFactoriser(Factoriser):
            def fit(self, X):
                pass
            
            def transforms(self, X):
                return X
            
            def extract_factors(self):
                return []
        
        factoriser = ConcreteFactoriser(n_components=10, whiten=True)
        
        assert factoriser.params["n_components"] == 10
        assert factoriser.params["whiten"] is True


class TestFactorDataclass:
    """Test Factor dataclass."""
    
    def test_factor_creation(self):
        """Factor stores all required fields."""
        from factor_pipeline.factorization.factor import Factor
        
        direction = np.random.randn(768).astype(np.float32)
        activations = np.random.randn(100).astype(np.float32)
        
        factor = Factor(
            id=0,
            method="pca",
            direction=direction,
            activations=activations,
            stats={"variance_explained": 0.15},
            metadata={"component_index": 0}
        )
        
        assert factor.id == 0
        assert factor.method == "pca"
        assert factor.direction.shape == (768,)
        assert factor.activations.shape == (100,)
        assert factor.stats["variance_explained"] == 0.15
    
    def test_factor_is_frozen(self):
        """Factor is immutable (frozen dataclass)."""
        from factor_pipeline.factorization.factor import Factor
        
        factor = Factor(
            id=0,
            method="pca",
            direction=np.zeros(10),
            activations=np.zeros(5),
        )
        
        with pytest.raises(AttributeError):
            factor.id = 1
    
    def test_factor_default_dicts(self):
        """Factor has default empty dicts for stats and metadata."""
        from factor_pipeline.factorization.factor import Factor
        
        factor = Factor(
            id=0,
            method="nmf",
            direction=np.zeros(10),
            activations=np.zeros(5),
        )
        
        assert factor.stats == {}
        assert factor.metadata == {}


class TestFactoriserContract:
    """Test the contract that factoriser implementations should follow."""
    
    @pytest.fixture
    def mock_factoriser(self):
        """Create a mock factoriser for contract testing."""
        from factor_pipeline.factorization.base import Factoriser
        from factor_pipeline.factorization.factor import Factor
        
        class MockFactoriser(Factoriser):
            def __init__(self, n_components=10, **params):
                super().__init__(n_components=n_components, **params)
                self.n_components = n_components
                self._fitted = False
                self._components = None
            
            def fit(self, X):
                self._fitted = True
                # Simulate PCA-like behavior
                self._components = np.random.randn(self.n_components, X.shape[1])
                self._activations = X @ self._components.T
            
            def transforms(self, X):
                if not self._fitted:
                    raise ValueError("Not fitted")
                return X @ self._components.T
            
            def extract_factors(self):
                if not self._fitted:
                    return []
                return [
                    Factor(
                        id=i,
                        method="mock",
                        direction=self._components[i],
                        activations=self._activations[:, i],
                        stats={"variance": float(i) / self.n_components}
                    )
                    for i in range(self.n_components)
                ]
        
        return MockFactoriser
    
    def test_fit_accepts_embeddings(self, mock_factoriser, random_embeddings):
        """fit() should accept embedding matrix."""
        embeddings = random_embeddings(n_samples=100, dim=768)
        
        factoriser = mock_factoriser(n_components=10)
        factoriser.fit(embeddings)
        
        assert factoriser._fitted is True
    
    def test_transforms_returns_activations(self, mock_factoriser, random_embeddings):
        """transforms() should return activation matrix."""
        embeddings = random_embeddings(n_samples=100, dim=768)
        
        factoriser = mock_factoriser(n_components=10)
        factoriser.fit(embeddings)
        
        result = factoriser.transforms(embeddings)
        
        assert result.shape == (100, 10)
    
    def test_extract_factors_returns_factor_list(self, mock_factoriser, random_embeddings):
        """extract_factors() should return list of Factor objects."""
        from factor_pipeline.factorization.factor import Factor
        
        embeddings = random_embeddings(n_samples=100, dim=768)
        
        factoriser = mock_factoriser(n_components=5)
        factoriser.fit(embeddings)
        
        factors = factoriser.extract_factors()
        
        assert len(factors) == 5
        assert all(isinstance(f, Factor) for f in factors)
    
    def test_factors_have_correct_dimensions(self, mock_factoriser, random_embeddings):
        """Extracted factors should have correct dimensions."""
        embeddings = random_embeddings(n_samples=50, dim=768)
        
        factoriser = mock_factoriser(n_components=3)
        factoriser.fit(embeddings)
        
        factors = factoriser.extract_factors()
        
        for factor in factors:
            assert factor.direction.shape == (768,)
            assert factor.activations.shape == (50,)


# Placeholder tests for future implementations
class TestPCA:
    """Tests for PCA factoriser (when implemented)."""
    
    @pytest.mark.skip(reason="PCA not yet implemented")
    def test_pca_captures_variance(self, random_embeddings):
        """PCA should capture variance in decreasing order."""
        pass
    
    @pytest.mark.skip(reason="PCA not yet implemented")
    def test_pca_components_orthogonal(self, random_embeddings):
        """PCA components should be orthogonal."""
        pass


class TestNMF:
    """Tests for NMF factoriser (when implemented)."""
    
    @pytest.mark.skip(reason="NMF not yet implemented")
    def test_nmf_non_negative(self, random_embeddings):
        """NMF should produce non-negative factors."""
        pass


class TestICA:
    """Tests for ICA factoriser (when implemented)."""
    
    @pytest.mark.skip(reason="ICA not yet implemented")
    def test_ica_independent_components(self, random_embeddings):
        """ICA should find statistically independent components."""
        pass
