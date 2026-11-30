"""Discovery of images in an S3 bucket."""

from pathlib import PurePosixPath
import boto3
from factor_pipeline.ingestion.models import DataRecord
from .base import Discovery


class S3DiscoveryV1(Discovery):
    """Objects under ``s3://<bucket>/<prefix>/`` whose key contains ``data_relative_path`` and ends with
    ``suffix``, optionally resuming after a key.
    """

    def __init__(self, bucket, prefix, data_relative_path="images", suffix=".jpg", start_after=None):
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.rel = data_relative_path
        self.suffix = suffix
        self.start_after = start_after

    def discover(self):
        """Yield one record per matching object, listing page by page."""
        kwargs = {"StartAfter": self.start_after} if self.start_after else {}
        pages = boto3.client("s3").get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=f"{self.prefix}/", **kwargs)
        for page in pages:
            for obj in page.get("Contents", []):
                key = PurePosixPath(obj["Key"])
                if key.suffix == self.suffix and key.parent.name == self.rel and len(key.relative_to(self.prefix).parts) == 3:
                    yield DataRecord(id=key.stem, location=f"s3://{self.bucket}/{key}")
