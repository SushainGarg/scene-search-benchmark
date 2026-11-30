"""Original (v1) ingestion stage: encode image batches and upsert them."""

class ImageEmbeddingIngestionStage:
    """Pulls image batches from a loader, encodes them and stores them with path payloads."""

    def __init__(
        self,
        loader,
        encoder,
        store,
        collection_name,
    ):
        self.loader = loader
        self.encoder = encoder
        self.store = store
        self.collection_name = collection_name

    def _build_payloads(self, records):
        """Payload (path, dataset id) for every record."""
        return [
            {
                "path":record.location,
                "dataset_id" : record.id
            }
            for record in records
        ]
        
    def run(self):
        """Ingest every batch and report the number of items."""
        print("Loading first batch from stream")
        count=0
        for image_batch in self.loader.iter_batches():
            count += 1
            print(f"Loaded Image Batch {count}")
            print("Initiating Batch Embedding")
            embeddings = self.encoder.encode_img(data=image_batch)
            ids = [record.id for record in image_batch.records]
            print(f"Building Payloads for batch {count}")
            payloads = self._build_payloads(image_batch.records)
            print(f"Uploading batch {count} to VectorDB with collection name {self.collection_name}")
            self.store.upsert(
                collection_name=self.collection_name,
                ids=ids,
                vectors=embeddings,
                payloads=payloads,
            )