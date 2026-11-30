"""
Tests for ingestion pipeline components.
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock


class TestDataRecord:
    """Test DataRecord dataclass."""
    
    def test_datarecord_creation(self):
        """DataRecord stores id and location."""
        from factor_pipeline.ingestion.models import DataRecord
        
        record = DataRecord(id="img_001", location="/path/to/img.jpg")
        
        assert record.id == "img_001"
        assert record.location == "/path/to/img.jpg"
    
    def test_datarecord_equality(self):
        """DataRecords with same values are equal."""
        from factor_pipeline.ingestion.models import DataRecord
        
        r1 = DataRecord(id="img", location="/path")
        r2 = DataRecord(id="img", location="/path")
        
        assert r1 == r2


class TestImageBatch:
    """Test ImageBatch dataclass."""
    
    def test_imagebatch_creation(self, data_records):
        """ImageBatch stores records and images."""
        from factor_pipeline.ingestion.models import ImageBatch
        
        images = [MagicMock() for _ in data_records]
        batch = ImageBatch(records=data_records, images=images)
        
        assert len(batch.records) == len(data_records)
        assert len(batch.images) == len(images)


class TestDiscoveryBase:
    """Test Discovery abstract base class."""
    
    def test_discovery_is_abstract(self):
        """Discovery cannot be instantiated directly."""
        from factor_pipeline.ingestion.discovery.base import Discovery
        
        with pytest.raises(TypeError):
            Discovery()
    
    def test_discovery_has_discover_method(self):
        """Discovery defines abstract discover method."""
        from factor_pipeline.ingestion.discovery.base import Discovery
        import inspect
        
        assert hasattr(Discovery, "discover")
        assert getattr(Discovery.discover, "__isabstractmethod__", False)


class TestLocalFileSystemDiscovery:
    """Test LocalIFileSystemDiscoveryV1."""
    
    def test_init_stores_paths(self):
        """__init__ stores root and relative path."""
        from factor_pipeline.ingestion.discovery.filesystem import LocalIFileSystemDiscoveryV1
        
        discovery = LocalIFileSystemDiscoveryV1(
            root_dir="/data/root",
            data_relative_path="images"
        )
        
        assert discovery.root == Path("/data/root")
        assert discovery.rel == Path("images")
    
    def test_discover_yields_data_records(self, temp_image_dir):
        """discover() yields DataRecord for each image."""
        from factor_pipeline.ingestion.discovery.filesystem import LocalIFileSystemDiscoveryV1
        from factor_pipeline.core.types import Item

        discovery = LocalIFileSystemDiscoveryV1(
            root_dir=str(temp_image_dir),
            data_relative_path="images"
        )

        records = list(discovery.discover())

        assert len(records) > 0
        assert all(isinstance(r, Item) and r.sources["camera"].modality == "camera" for r in records)
    
    def test_discover_extracts_id_from_stem(self, temp_image_dir):
        """discover() uses filename stem as id."""
        from factor_pipeline.ingestion.discovery.filesystem import LocalIFileSystemDiscoveryV1
        
        discovery = LocalIFileSystemDiscoveryV1(
            root_dir=str(temp_image_dir),
            data_relative_path="images"
        )
        
        records = list(discovery.discover())
        
        # All ids should be like "image_0000", "image_0001", etc.
        assert all(r.id.startswith("image_") for r in records)
    
    def test_discover_stores_full_path_as_location(self, temp_image_dir):
        """discover() stores full file path as location."""
        from factor_pipeline.ingestion.discovery.filesystem import LocalIFileSystemDiscoveryV1
        
        discovery = LocalIFileSystemDiscoveryV1(
            root_dir=str(temp_image_dir),
            data_relative_path="images"
        )
        
        records = list(discovery.discover())
        
        for record in records:
            assert Path(record.location).exists()
            assert record.location.endswith(".jpg")
    
    def test_discover_skips_non_directories(self, temp_image_dir):
        """discover() skips files in root directory."""
        from factor_pipeline.ingestion.discovery.filesystem import LocalIFileSystemDiscoveryV1
        
        # Create a file in root (not a directory)
        (temp_image_dir / "not_a_dir.txt").write_text("test")
        
        discovery = LocalIFileSystemDiscoveryV1(
            root_dir=str(temp_image_dir),
            data_relative_path="images"
        )
        
        # Should not raise
        records = list(discovery.discover())
        assert len(records) > 0
    
    def test_discover_skips_missing_image_dirs(self, temp_image_dir):
        """discover() skips datasets without image directory."""
        from factor_pipeline.ingestion.discovery.filesystem import LocalIFileSystemDiscoveryV1
        
        # Create directory without images subdirectory
        (temp_image_dir / "no_images_dir").mkdir()
        
        discovery = LocalIFileSystemDiscoveryV1(
            root_dir=str(temp_image_dir),
            data_relative_path="images"
        )
        
        # Should not raise
        records = list(discovery.discover())
        # Should still find images from other directories
        assert len(records) > 0


class TestImageEmbeddingIngestionStage:
    """Test ImageEmbeddingIngestionStage."""
    
    @pytest.fixture
    def mock_loader(self, image_batch):
        """Create mock loader that yields batches."""
        loader = MagicMock()
        loader.iter_batches.return_value = iter([image_batch])
        return loader
    
    @pytest.fixture
    def mock_encoder(self):
        """Create mock encoder."""
        encoder = MagicMock()
        encoder.encode_img.return_value = np.random.randn(3, 768).astype(np.float32)
        return encoder
    
    @pytest.fixture
    def mock_store(self):
        """Create mock vector store."""
        return MagicMock()
    
    def test_run_processes_batches(self, mock_loader, mock_encoder, mock_store, image_batch):
        """run() processes all batches from loader."""
        from factor_pipeline.ingestion.staging.imageEmbeddingIngestion import ImageEmbeddingIngestionStage
        
        stage = ImageEmbeddingIngestionStage(
            loader=mock_loader,
            encoder=mock_encoder,
            store=mock_store,
            collection_name="test_collection"
        )
        
        stage.run()
        
        mock_loader.iter_batches.assert_called_once()
        mock_encoder.encode_img.assert_called_once()
        mock_store.upsert.assert_called_once()
    
    def test_run_passes_correct_ids(self, mock_loader, mock_encoder, mock_store, data_records):
        """run() extracts ids from records for upsert."""
        from factor_pipeline.ingestion.staging.imageEmbeddingIngestion import ImageEmbeddingIngestionStage
        from factor_pipeline.ingestion.models import ImageBatch
        
        batch = ImageBatch(records=data_records, images=[MagicMock() for _ in data_records])
        mock_loader.iter_batches.return_value = iter([batch])
        mock_encoder.encode_img.return_value = np.random.randn(len(data_records), 768)
        
        stage = ImageEmbeddingIngestionStage(
            loader=mock_loader,
            encoder=mock_encoder,
            store=mock_store,
            collection_name="test"
        )
        
        stage.run()
        
        call_kwargs = mock_store.upsert.call_args.kwargs
        assert call_kwargs["ids"] == [r.id for r in data_records]
    
    def test_build_payloads(self, data_records):
        """_build_payloads creates correct payload structure."""
        from factor_pipeline.ingestion.staging.imageEmbeddingIngestion import ImageEmbeddingIngestionStage
        
        stage = ImageEmbeddingIngestionStage(
            loader=MagicMock(),
            encoder=MagicMock(),
            store=MagicMock(),
            collection_name="test"
        )
        
        payloads = stage._build_payloads(data_records)
        
        assert len(payloads) == len(data_records)
        for payload, record in zip(payloads, data_records):
            assert payload["path"] == record.location
            assert payload["dataset_id"] == record.id


class TestImageEmbeddingIngestionPipeline:
    """Test ImageEmbeddingIngestionPipeline."""
    
    @pytest.fixture
    def mock_discovery(self, data_records):
        """Create mock discovery."""
        discovery = MagicMock()
        discovery.discover.return_value = iter(data_records)
        return discovery
    
    @pytest.fixture
    def mock_encoder(self):
        """Create mock encoder with embedding_dim."""
        encoder = MagicMock()
        encoder.embedding_dim = 768
        encoder.encode_img.return_value = np.random.randn(3, 768).astype(np.float32)
        return encoder
    
    @pytest.fixture
    def mock_store(self):
        """Create mock store."""
        store = MagicMock()
        store.exists.return_value = False
        store.count.return_value = 100
        return store
    
    def test_ensure_collection_creates_if_missing(self, mock_discovery, mock_encoder, mock_store):
        """_ensure_collection creates collection if it doesn't exist."""
        from factor_pipeline.ingestion.pipeline import ImageEmbeddingIngestionPipeline
        
        mock_store.exists.return_value = False
        
        pipeline = ImageEmbeddingIngestionPipeline(
            discovery=mock_discovery,
            batch_size=16,
            loader_cls=MagicMock,
            encoder=mock_encoder,
            store=mock_store,
            collection_name="test_collection"
        )
        
        pipeline._ensure_collection()
        
        mock_store.create_collection.assert_called_once_with(
            "test_collection",
            mock_encoder.embedding_dim
        )
    
    def test_ensure_collection_skips_if_exists(self, mock_discovery, mock_encoder, mock_store):
        """_ensure_collection skips creation if collection exists."""
        from factor_pipeline.ingestion.pipeline import ImageEmbeddingIngestionPipeline
        
        mock_store.exists.return_value = True
        
        pipeline = ImageEmbeddingIngestionPipeline(
            discovery=mock_discovery,
            batch_size=16,
            loader_cls=MagicMock,
            encoder=mock_encoder,
            store=mock_store,
            collection_name="test_collection"
        )
        
        pipeline._ensure_collection()
        
        mock_store.create_collection.assert_not_called()
    
    def test_run_returns_results(self, mock_discovery, mock_encoder, mock_store):
        """run() returns collection name and count."""
        from factor_pipeline.ingestion.pipeline import ImageEmbeddingIngestionPipeline
        
        mock_store.count.return_value = 500
        
        # Mock the full pipeline execution
        with patch.object(ImageEmbeddingIngestionPipeline, '_build_loader') as mock_build:
            mock_loader = MagicMock()
            mock_loader.iter_batches.return_value = iter([])
            mock_build.return_value = mock_loader
            
            pipeline = ImageEmbeddingIngestionPipeline(
                discovery=mock_discovery,
                batch_size=16,
                loader_cls=MagicMock,
                encoder=mock_encoder,
                store=mock_store,
                collection_name="my_collection"
            )
            
            result = pipeline.run()
        
        assert result["collection_name"] == "my_collection"
        assert result["vector_count"] == 500
