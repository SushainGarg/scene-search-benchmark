"""
Abstract base class for vector storage backends.

Defines the interface for storing and retrieving embedding vectors.
Implementations include Qdrant, and can be extended to support
Pinecone, Milvus, Weaviate, etc.
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional
import numpy as np


class VectorStore(ABC):
    """
    Abstract base class for vector storage backends.
    
    Provides a unified interface for vector database operations including
    collection management, vector upsert/delete, and batch retrieval.
    
    Implementations should handle:
    - Connection management
    - ID generation/mapping
    - Batch operations for efficiency
    
    Example:
        >>> store = QdrantVectorStore(host="localhost", port=6333)
        >>> store.create_collection("embeddings", vector_dim=768)
        >>> store.upsert("embeddings", ids, vectors, payloads)
        >>> points, offset = store.scroll("embeddings", limit=1000)
    """
    
    @abstractmethod
    def create_collection(
        self,
        collection_name: str,
        vector_dim: int,
        metric: str = "cosine"
    ) -> None:
        """
        Create a new vector collection.
        
        Args:
            collection_name: Unique name for the collection
            vector_dim: Dimensionality of vectors to store
            metric: Distance metric - 'cosine', 'l2', or 'dot'
        """
        pass
    
    @abstractmethod
    def collection_info(self, collection_name: str) -> Any:
        """
        Get collection metadata and configuration.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Collection info object (backend-specific)
        """
        pass
    
    @abstractmethod
    def vector_dim(self, collection_name: str) -> int:
        """
        Get the vector dimensionality for a collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Integer dimension of vectors in the collection
        """
        pass
    
    @abstractmethod
    def count(self, collection_name: str) -> int:
        """
        Get the number of vectors in a collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Total number of vectors stored
        """
        pass
    
    @abstractmethod
    def upsert(
        self,
        collection_name: str,
        ids: List[str],
        vectors: np.ndarray,
        payloads: Optional[List[dict]] = None
    ) -> None:
        """
        Insert or update vectors in the collection.
        
        Args:
            collection_name: Target collection
            ids: List of unique identifiers for each vector
            vectors: Numpy array of shape [N, D] containing vectors
            payloads: Optional list of metadata dicts for each vector
        """
        pass
    
    @abstractmethod
    def delete(self, collection_name: str, ids: List[str]) -> None:
        """
        Delete vectors by ID.
        
        Args:
            collection_name: Target collection
            ids: List of vector IDs to delete
        """
        pass
    
    @abstractmethod
    def exists(self, collection_name: str) -> bool:
        """
        Check if a collection exists.
        
        Args:
            collection_name: Name to check
            
        Returns:
            True if collection exists, False otherwise
        """
        pass
    
    @abstractmethod
    def scroll(
        self,
        collection_name: str,
        offset: Optional[str] = None,
        limit: int = 1024
    ) -> tuple:
        """
        Iterate through all vectors in a collection.
        
        Args:
            collection_name: Collection to scroll
            offset: Pagination cursor from previous call (None for start)
            limit: Maximum vectors to return per call
            
        Returns:
            Tuple of (points, next_offset) where next_offset is None when done
        """
        pass