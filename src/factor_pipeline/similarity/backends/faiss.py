"""FAISS similarity backend (flat or IVF, cosine or L2) that keeps ids and locations alongside the vectors."""

from typing import Iterator , Union , Optional , Dict
import numpy as np
import faiss
from factor_pipeline.similarity.backends.base import SimilarityBackend
from factor_pipeline.similarity.models import QuerySearchResult , EmbeddingBatch , SemanticPrediction
from factor_pipeline.profiling import timed

class FaissBackend(SimilarityBackend):
    """
    Faiss Similarity Backend
    """
    
    def __init__(self, embedding_dim, **params):
        """Configure the index (metric, flat or IVF, k) for ``embedding_dim``-dimensional vectors."""
        self.params = params
        self.metric = params.get("metric" , 'cosine')
        self.index_type = params.get("index_type" , "flat")
        self.n_clusters = params.get("n_clusters" , 20)
        self.k = params.get("top_k", 2)
        self.radius = params.get("radius" , None)
        self.label_dim = params.get("label_dim" , 1)
        self.nprobe =  params.get("nprobe" , 1)
        self.index = None
        self.dim = None
        self.n_samples = 0
        self.emb_dim = embedding_dim
        self.sample_buffer : np.ndarray = np.empty((0,self.emb_dim))
        self.dataset_id_buffer = []
        self.path_buffer = []
        self._max_samples = params.get("sample_size", 10000)
        self._metric_map = {
            "cosine": faiss.METRIC_INNER_PRODUCT,
            "ip": faiss.METRIC_INNER_PRODUCT,
            'l2': faiss.METRIC_L2
        }
        self._index_map = {
            "flat": self._create_flat_index,
            "ivf": self._create_IVF_index,
        }
        self.metric = self._metric_map[self.metric]
    
    def clone(self):
        """A new, empty backend with the same settings."""
        return self.__class__(
            self.emb_dim,
            **self.params
        )
        
    #Constructing Index    
    def _normalise(self, batch: np.ndarray) -> np.ndarray:
        """Contiguous float32 copy with unit-norm rows (for cosine search)."""
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        faiss.normalize_L2(batch)
        return batch
    
    def _create_flat_index(self, batch = None):
        """Exact (flat) index."""
        return faiss.IndexFlat(self.dim , self.metric)
    
    def _create_IVF_index(self, batch):
        """Inverted-file index trained on ``batch``."""
        quantizer = faiss.IndexFlat(self.dim , self.metric)
        index = faiss.IndexIVFFlat(
            quantizer , self.dim , self.n_clusters , self.metric
        )
        index.nprobe = self.nprobe
        index.train(batch)
        return index
    
    def _init_index(self, batch: np.ndarray):
        """Create the index on the first batch."""
        self.dim = batch.shape[1]
        self.index = self._index_map[self.index_type](batch)
        
    @timed("index_build")
    def fit(self , X: Union[np.ndarray , Iterator[np.ndarray]]) -> None:
        """Add one ``EmbeddingBatch`` or an iterator of batches, keeping ids and locations in order."""
        batches = [X] if isinstance(X , EmbeddingBatch) else X
                
        for batch in batches:
            vectors = self._normalise(batch.vectors)
            if self.index is None:
                self._init_index(vectors)
            
            self.index.add(vectors)
            self._update_sample_buffer(vectors, batch)
            
            self.n_samples += vectors.shape[0]
    
    def _update_sample_buffer(self, vectors: np.ndarray, batch: EmbeddingBatch):
        # self.lab_buffer = np.concatenate((self.lab_buffer, batch[...,-self.label_dim]))
        """Keep the vectors, ids and locations of a batch for neighbourhood analysis."""
        if hasattr(batch , "dataset_ids") and batch.dataset_ids != None: self.dataset_id_buffer.extend(batch.dataset_ids) 
        if hasattr(batch , "locations") and batch.locations != None: self.path_buffer.extend(batch.locations) 
        left = self._max_samples - len(self.sample_buffer)
        if left <= 0:
            return
        self.sample_buffer = np.concatenate((self.sample_buffer, vectors[:left]))
    
    def neighborhood(self)-> Dict:
        """k nearest neighbours of every indexed vector (indexes and distances)."""
        samples = self.sample_buffer.astype(np.float32 , copy=False)
        k = self.k
        if k is not None:
            dists , indx = self.index.search(samples , k)
            return {
                "type": "knn",
                "distances": dists,
                "indexes": indx,
                "images": self.path_buffer
            }
    
    def search(
        self,
        queries,
        embs,
        k=None
    ):
        """Top-k neighbours for query embeddings, as ``QuerySearchResult`` objects with ids and paths."""
        embs_np = embs.cpu().numpy() if hasattr(embs, "cpu") else embs
        embs_norm = self._normalise(embs_np)
        
        k=k or self.k
        
        dists, inds = self.index.search(
            embs_norm,
            k
        )
        results: list[QuerySearchResult] = []
        for idx, i in enumerate(inds):
            paths, dataset_ids = zip(*[(self.path_buffer[j], self.dataset_id_buffer[j]) for j in i])
            results.append(
                QuerySearchResult(
                    query_idx=idx,
                    query_data=queries[idx],
                    distances=dists[idx],
                    indexes=i,
                    query_embeddings=embs_norm[idx],
                    paths = list(paths),
                    dataset_ids=list(dataset_ids),
                )
            )
        return results
    
    
    def search_image(
        self,
        info,
        embs,
        k=None
    ):
        """Top-k neighbours for image-query embeddings."""
        embs_np = embs.cpu().numpy() if hasattr(embs, "cpu") else embs
        embs_norm = self._normalise(embs_np)
        k = k or self.k
        dists, inds = self.index.search(embs_norm,k)
        results: list[QuerySearchResult] = []
        for idx, neighbors in enumerate(inds):
            labels = [self.dataset_id_buffer[j] for j in neighbors]
            results.append(
                SemanticPrediction(
                    image_id=info.dataset_ids[idx],
                    image_path=info.locations[idx],
                    predicted_label=labels,
                    distances=dists[idx],
                    indexes=neighbors
                )
            )
        return results