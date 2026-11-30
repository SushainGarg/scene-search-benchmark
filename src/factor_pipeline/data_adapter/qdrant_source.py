"""
Qdrant embedding source adapter.

Provides streaming access to embeddings stored in Qdrant for use
with the similarity search pipeline.
"""

from typing import Iterator, Optional

import numpy as np

from factor_pipeline.data_adapter.base import EmbeddingSource
from factor_pipeline.similarity.models import EmbeddingBatch


class QdrantEmbeddingSource(EmbeddingSource):
    """
    Embedding source that streams from a Qdrant collection.
    
    Connects to a Qdrant server and yields embeddings in batches
    for efficient FAISS index building.
    
    Args:
        collection: Name of the Qdrant collection
        host: Qdrant server hostname (default: "localhost")
        batch_size: Number of embeddings per batch (default: 1024)
        port: Qdrant server port (default: 6333)
        
    Example:
        >>> source = QdrantEmbeddingSource(
        ...     collection="dino_embeddings",
        ...     host="localhost",
        ...     batch_size=1024
        ... )
        >>> print(f"Dimension: {source.embedding_dim()}")
        >>> print(f"Total vectors: {source.size()}")
        >>> for batch in source.iter_batches():
        ...     process(batch.vectors, batch.locations)
    """

    def __init__(
        self,
        collection: str,
        host: str = "localhost",
        batch_size: int = 1024,
        port: int = 6333,
        store=None
    ):
        """
        Initialize connection to Qdrant collection.
        
        Args:
            collection: Name of the Qdrant collection to read from
            host: Qdrant server hostname
            batch_size: Number of vectors to fetch per scroll call
            port: Qdrant server port
        """
        self.collection = collection
        self.batch_size = batch_size
        if store is None:
            from factor_pipeline.storage.qdrant import QdrantVectorStore
            store = QdrantVectorStore(host=host, port=port)
        self.store = store
    
    def embedding_dim(self) -> int:
        """Return the embedding dimension from the collection."""
        return self.store.vector_dim(self.collection)
    
    def size(self) -> int:
        """Return the total number of vectors in the collection."""
        return self.store.count(self.collection)

    def iter_batches(self, offset: Optional[str] = None) -> Iterator[EmbeddingBatch]:
        """
        Iterate through all embeddings in the collection.
        
        Yields EmbeddingBatch objects containing vectors, file paths,
        and dataset IDs for each batch.
        
        Args:
            offset: Optional pagination cursor to resume from
            
        Yields:
            EmbeddingBatch with vectors, locations, and dataset_ids
        """
        while True:
            points, offset = self.store.scroll(
                collection_name=self.collection,
                offset=offset,
                limit=self.batch_size
            )
            
            if not points:
                break
            
            vectors, dataset_ids, paths = zip(*[
                (p.vector, p.payload.get('dataset_id'), p.payload.get('path'))
                for p in points
            ])
            vectors = np.asarray(vectors, dtype=np.float32)
            yield EmbeddingBatch(
                vectors=vectors,
                locations=list(paths),
                dataset_ids=list(dataset_ids)
            )
            
            if offset is None:
                break