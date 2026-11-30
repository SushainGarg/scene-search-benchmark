"""
Pytest configuration and shared fixtures for factor_pipeline tests.
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
from dataclasses import dataclass
from typing import List, Any


# =============================================================================
# NUMPY FIXTURES
# =============================================================================

@pytest.fixture
def random_embeddings():
    """Generate random normalized embeddings for testing."""
    def _generate(n_samples: int = 100, dim: int = 768, seed: int = 42):
        np.random.seed(seed)
        embeddings = np.random.randn(n_samples, dim).astype(np.float32)
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / norms
    return _generate


@pytest.fixture
def clustered_embeddings():
    """Generate embeddings with clear cluster structure."""
    def _generate(n_clusters: int = 3, samples_per_cluster: int = 50, dim: int = 768, seed: int = 42):
        np.random.seed(seed)
        embeddings = []
        labels = []
        
        for i in range(n_clusters):
            # Create cluster center
            center = np.random.randn(dim).astype(np.float32)
            center = center / np.linalg.norm(center)
            
            # Add noise around center
            cluster_points = center + 0.1 * np.random.randn(samples_per_cluster, dim).astype(np.float32)
            norms = np.linalg.norm(cluster_points, axis=1, keepdims=True)
            cluster_points = cluster_points / norms
            
            embeddings.append(cluster_points)
            labels.extend([i] * samples_per_cluster)
        
        return np.vstack(embeddings), np.array(labels)
    return _generate


@pytest.fixture
def sample_factor():
    """Create a sample Factor object for testing."""
    from factor_pipeline.factorization.factor import Factor
    
    return Factor(
        id=0,
        method="pca",
        direction=np.random.randn(768).astype(np.float32),
        activations=np.random.randn(100).astype(np.float32),
        stats={"variance_explained": 0.15},
        metadata={"component_index": 0}
    )


# =============================================================================
# INGESTION FIXTURES
# =============================================================================

@pytest.fixture
def temp_image_dir():
    """Create a temporary directory with fake image files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        
        # Create dataset structure
        for dataset_name in ["dataset_001", "dataset_002"]:
            dataset_dir = root / dataset_name / "images"
            dataset_dir.mkdir(parents=True)
            
            # Create fake image files
            for i in range(5):
                img_file = dataset_dir / f"image_{i:04d}.jpg"
                img_file.write_bytes(b"fake image data")
        
        yield root


@pytest.fixture
def data_records():
    """Create sample DataRecord objects."""
    from factor_pipeline.ingestion.models import DataRecord
    
    return [
        DataRecord(id="img_001", location="/path/to/img_001.jpg"),
        DataRecord(id="img_002", location="/path/to/img_002.jpg"),
        DataRecord(id="img_003", location="/path/to/img_003.jpg"),
    ]


@pytest.fixture
def image_batch(data_records):
    """Create a sample ImageBatch."""
    from factor_pipeline.ingestion.models import ImageBatch
    
    # Mock PIL images
    mock_images = [MagicMock() for _ in data_records]
    
    return ImageBatch(records=data_records, images=mock_images)


# =============================================================================
# BENCHMARK FIXTURES
# =============================================================================

@pytest.fixture
def sample_metadata_df():
    """Create a sample metadata DataFrame for benchmark testing."""
    import pandas as pd
    
    return pd.DataFrame({
        "file_id": [f"img_{i:04d}" for i in range(20)],
        "weather": ["Cloudy", "Clear", "Rainy", "Clear", "Cloudy"] * 4,
        "environment": ["Motorway A Road", "Country Road", "Suburban", "Motorway A Road", "Country Road"] * 4,
        "lighting_conditions": ["Normal", "Bright sunny", "Normal", "Sun glare", "Normal"] * 4,
        "exposure": ["Normal", "Overexposed", "Normal", "Underexposed", "Normal"] * 4,
        "degradation": ["None", "Blur", "None", "Noise", "None"] * 4,
        "traffic_density": ["sparse", "moderate", "dense", "sparse", "moderate"] * 4,
    })


@pytest.fixture
def sem_query():
    """Create a sample SemQuery."""
    from factor_pipeline.benchmark.models import SemQuery
    
    return SemQuery(
        data="Cloudy weather",
        meta={"weather": ["Cloudy"]}
    )


# =============================================================================
# STORAGE FIXTURES
# =============================================================================

@pytest.fixture
def mock_qdrant_client():
    """Mock QdrantClient for testing without actual Qdrant server."""
    with patch("factor_pipeline.storage.qdrant.QdrantClient") as mock_client:
        instance = MagicMock()
        mock_client.return_value = instance
        
        # Setup default responses
        instance.collection_exists.return_value = False
        instance.count.return_value = MagicMock(count=100)
        
        yield instance


# =============================================================================
# SIMILARITY FIXTURES
# =============================================================================

@pytest.fixture
def embedding_batch():
    """Create a sample EmbeddingBatch."""
    from factor_pipeline.similarity.models import EmbeddingBatch
    
    return EmbeddingBatch(
        vectors=np.random.randn(10, 768).astype(np.float32),
        dataset_ids=[f"id_{i}" for i in range(10)],
        locations=[f"/path/to/img_{i}.jpg" for i in range(10)]
    )
