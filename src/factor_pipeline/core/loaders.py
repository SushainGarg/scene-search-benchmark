"""Sensor-data loaders, registered per modality. ``load(ref)`` returns the decoded data for a ``SensorRef``
(an RGB image for cameras, local or S3).
"""

from functools import lru_cache
from io import BytesIO
from PIL import Image

LOADERS = {}
MIRRORS = []


def register_loader(modality):
    """Decorator that registers ``fn`` as the loader for ``modality``."""
    def decorator(fn):
        LOADERS[modality] = fn
        return fn
    return decorator


def load(ref):
    """Load the data behind a sensor reference with the loader registered for its modality."""
    if ref.modality not in LOADERS:
        raise KeyError(f"no loader registered for modality '{ref.modality}'")
    return LOADERS[ref.modality](ref)


@lru_cache(maxsize=1)
def _s3():
    """Shared boto3 S3 client (created once)."""
    import boto3
    return boto3.client("s3")


def _open_image(uri):
    """Open a local or ``s3://`` image as RGB."""
    if uri.startswith("s3://"):
        bucket, key = uri.removeprefix("s3://").split("/", 1)
        source = BytesIO(_s3().get_object(Bucket=bucket, Key=key)["Body"].read())
    else:
        source = uri
    with Image.open(source) as img:
        return img.convert("RGB")


@register_loader("camera")
def load_camera(ref):
    """Load a camera image, trying the configured path mirrors (``MIRRORS``) before the original URI."""
    uris = [ref.uri] + [m["to"] + ref.uri[len(m["from"]):] for m in MIRRORS if ref.uri.startswith(m["from"])]
    for uri in uris[:-1]:
        try:
            return _open_image(uri)
        except Exception:
            pass
    return _open_image(uris[-1])
