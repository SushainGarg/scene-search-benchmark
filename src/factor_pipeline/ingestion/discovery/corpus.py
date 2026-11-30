"""Discovery from a prepared dataset: every item of a view (optionally one split) that has a sensor source."""

from omegaconf import OmegaConf
from factor_pipeline.core.builders import dataset_from_config
from .base import Discovery


class CorpusDiscovery(Discovery):
    """Items of a dataset view in corpus order, optionally from one split, and optionally resuming after the
    item whose location is ``start_after``.
    """

    def __init__(self, dataset, view="camera_frame", split=None, start_after=None):
        self.dataset = OmegaConf.to_container(dataset, resolve=True) if OmegaConf.is_config(dataset) else dataset
        self.view = view
        self.split = split
        self.start_after = start_after

    def discover(self):
        """Yield every item with a sensor source. Raises if ``start_after`` is never found."""
        corpus = dataset_from_config(self.dataset).corpora[self.view]
        keep = set(corpus.filter({"split": [self.split]})) if self.split else None
        waiting = bool(self.start_after)
        for item in corpus:
            if waiting:
                waiting=item.location != self.start_after
                continue
            if item.sources and (keep is None or item.item_id in keep):
                yield item
        if waiting:
            raise ValueError(f"Start After not vound in {self.view}: {self.start_after}")
