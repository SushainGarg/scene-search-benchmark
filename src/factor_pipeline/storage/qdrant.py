"""
Qdrant vector database storage backend.

Provides integration with Qdrant for storing and retrieving embedding vectors.
Supports cosine, L2, and dot product distance metrics.
"""

import uuid
from typing import Any, List, Optional, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from factor_pipeline.storage.base import VectorStore


class QdrantVectorStore(VectorStore):
    """
    Qdrant vector database storage backend.
    
    Connects to a Qdrant server and provides methods for collection
    management and vector operations.
    
    Args:
        host: Qdrant server hostname
        port: Qdrant server port (default: 6333)
        
    Example:
        >>> store = QdrantVectorStore(host="localhost", port=6333)
        >>> store.create_collection("embeddings", vector_dim=768, metric="cosine")
        >>> store.upsert("embeddings", ["id1", "id2"], embeddings, payloads)
        >>> for points, offset in store.scroll("embeddings"):
        ...     process(points)
    """
    
    def __init__(self, host: str, port: int = 6333):
        """
        Initialize connection to Qdrant server.
        
        Args:
            host: Qdrant server hostname (e.g., "localhost")
            port: Qdrant server port (default: 6333)
        """
        self.client = QdrantClient(host=host, port=port)
    
    def create_collection(
        self,
        collection_name,
        vector_dim: int,
        metric: str="cosine"):
        
        """Create a Qdrant collection with the given dimension and distance."""
        distance_map = {
            "cosine": Distance.COSINE,
            "l2": Distance.EUCLID,
            "dot": Distance.DOT
        }
        
        self.client.recreate_collection(
            collection_name=collection_name,
            vectors_config = VectorParams(
                size=vector_dim,
                distance=distance_map[metric],
            )
        )
        
    def collection_info(self,collection_name: str,):
        """Qdrant collection description."""
        return self.client.get_collection(collection_name)
    
    def vector_dim(self, collection_name:str):
        """Vector dimension of a collection."""
        info = self.collection_info(collection_name)
        return info.config.params.vectors.size
    
    def count(self, collection_name):
        """Number of points."""
        return self.client.count(collection_name).count
    
    def _to_storage_id(self, dataset_id: str):
        """Deterministic UUID for a dataset id (Qdrant needs UUID or integer ids)."""
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, dataset_id))
    
    def upsert(self, collection_name, ids, vectors, payloads=None):
        """Insert or replace points with their payloads."""
        payloads=payloads or ({} for _ in range (len(ids)))
        points = [
            PointStruct(
                id=self._to_storage_id(id_),
                vector=vector.tolist(),
                payload=payload
            )
            for id_, vector, payload
            in zip(ids,vectors,payloads)
        ]
        self.client.upsert(collection_name=collection_name, points=points, wait=True)
        
    def delete(self, collection_name, ids):
        """Delete points by id."""
        self.client.delete(collection_name=collection_name, points_selector=ids)
    
    def exists(self, collection_name):
        """Whether the collection exists."""
        return self.client.collection_exists(collection_name=collection_name)
    
    def scroll(self, collection_name, offset=None, limit:int=1024):
        """Page through a collection with vectors and payloads."""
        return self.client.scroll(
            collection_name,
            offset=offset,
            limit=limit,
            with_vectors=True,
            with_payload=True)
    
