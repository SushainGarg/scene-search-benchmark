"""
Image embedding ingestion pipeline.

Provides end-to-end pipeline for discovering images, encoding them to
embeddings, and storing in a vector database.
"""

from typing import Any, Dict, Type

from factor_pipeline.data.image_iter import ImageBatchIterator
from factor_pipeline.encoders.base import BaseEncoder
from factor_pipeline.storage.base import VectorStore
from .staging.imageEmbeddingIngestion import ImageEmbeddingIngestionStage
import logging

log = logging.getLogger(__name__)


class ImageEmbeddingIngestionPipeline:
    """
    End-to-end pipeline for ingesting images into vector storage.
    
    Orchestrates the full ingestion workflow:
    1. Discovery - Find image files to process
    2. Batching - Group images for efficient processing
    3. Loading - Load images as tensors
    4. Encoding - Generate embeddings with encoder model
    5. Storage - Upsert embeddings to vector database
    
    Args:
        discovery: Object with discover() method returning image records
        batch_size: Number of images to process per batch
        loader_cls: Class for loading images (instantiated with iterator)
        encoder: Encoder model for generating embeddings
        store: Vector storage backend
        collection_name: Name of collection to store embeddings
        
    Example:
        >>> pipeline = ImageEmbeddingIngestionPipeline(
        ...     discovery=FileDiscovery("/images"),
        ...     batch_size=64,
        ...     loader_cls=ImageLoader,
        ...     encoder=DinoEncoder(**config),
        ...     store=QdrantVectorStore("localhost"),
        ...     collection_name="dino_embeddings"
        ... )
        >>> result = pipeline.run()
        >>> print(f"Ingested {result['vector_count']} vectors")
    """
    
    def __init__(
        self,
        discovery: Any,
        batch_size: int,
        loader_cls: Type,
        encoder: BaseEncoder,
        store: VectorStore,
        collection_name: str
    ):
        """
        Initialize the ingestion pipeline.
        
        Args:
            discovery: Image discovery object with discover() method
            batch_size: Batch size for processing
            loader_cls: Image loader class
            encoder: Embedding encoder model
            store: Vector storage backend
            collection_name: Target collection name
        """
        self.discovery = discovery
        self.batch_size = batch_size
        self.loader_cls = loader_cls
        self.encoder = encoder
        self.store = store
        self.collection_name = collection_name
    
    def _ensure_collection(self) -> None:
        """Ensure the target collection exists, creating if necessary."""
        if not self.store.exists(self.collection_name):
            log.info(f"{self.collection_name} not found in {self.store}, creating {self.collection_name}")
            self.store.create_collection(self.collection_name, self.encoder.embedding_dim)

    def _build_loader(self):
        """Build the image loading pipeline."""
        log.info("Initiating Records discovery stream")
        records = self.discovery.discover()
        log.info("Initiating Records Batching stream")
        iterator = ImageBatchIterator(
            records=records,
            batch_size=self.batch_size
        )
        log.info("Initiating Records(Images) loading stream")
        return self.loader_cls(iterator)
    
    def run(self) -> Dict[str, Any]:
        """
        Execute the full ingestion pipeline.
        
        Discovers images, encodes them, and stores embeddings in the
        configured vector database collection.
        
        Returns:
            Dict with 'collection_name' and 'vector_count' keys
        """
        log.info(f"Checking if Collection {self.collection_name} exists in {self.store}")
        self._ensure_collection()
        log.info("Constructing Loader")
        loader = self._build_loader()
        log.info("Initiating Staging Sequence for Ingestion")
        stage = ImageEmbeddingIngestionStage(
            loader=loader,
            encoder=self.encoder,
            store=self.store,
            collection_name=self.collection_name
        )
        log.info("Instantiated all Objects, Beginning Ingestion")
        stage.run()
        
        return {
            "collection_name": self.collection_name,
            "vector_count": self.store.count(self.collection_name)
        }
        
        