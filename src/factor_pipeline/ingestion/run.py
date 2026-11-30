"""Original (v1) ingestion entry point, kept for the Qdrant-based workflow."""

from factor_pipeline.ingestion.discovery.filesystem import LocalIFileSystemDiscoveryV1
from factor_pipeline.data_adapter.image_data import LocalImageSource
from factor_pipeline.ingestion.pipeline import ImageEmbeddingIngestionPipeline
    
def run_ingestion(
    cfg,
    model_cfg,
    encoder,
    store):
    """Connect to the store, create the collection and ingest the configured source with ``encoder``."""
    print("Initiating Connection with VectoDB")
    store = store(
        host="localhost"
    )

    print("Instantiating Ingestion Pipeline")
    pipeline = ImageEmbeddingIngestionPipeline(
        discovery=LocalIFileSystemDiscoveryV1(
            root_dir=cfg["root_dir"],
            data_relative_path=cfg["data_relative_path"]
        ),
        batch_size=cfg["batch_size"],
        loader_cls=LocalImageSource,
        encoder=encoder(**model_cfg),
        store=store,
        collection_name=cfg["collection"]
    )

    return pipeline.run()
