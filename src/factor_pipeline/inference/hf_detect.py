"""Grounding DINO (or any transformers zero-shot detector) as a ``Detector``."""

import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from factor_pipeline.inference.base import Detector
from factor_pipeline.profiling import timer, TIMINGS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class HFDetector(Detector):
    """Zero-shot detection from class names, run locally in batches."""

    def __init__(self, model_path, box_threshold=0.35, text_threshold=0.25, batch_size=8, device=None, name=None):
        self.device = device or DEVICE
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_path).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.box_threshold, self.text_threshold, self.batch_size = box_threshold, text_threshold, batch_size
        self.name = name or str(model_path).rstrip("/").split("/")[-1]
        self.latency_ms = []

    def _run(self, images, text):
        """Raw detections for a batch of images and one text prompt."""
        inputs = self.processor(images=images, text=[text] * len(images), return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(outputs, inputs["input_ids"], threshold=self.box_threshold, text_threshold=self.text_threshold, target_sizes=[im.size[::-1] for im in images])
        return [[{"label": str(l), "score": float(s), "bbox_xyxy_px": [float(v) for v in b], "image_wh": list(im.size)} for l, s, b in zip(r.get("text_labels", r.get("labels")), r["scores"].tolist(), r["boxes"].tolist())] for r, im in zip(results, images)]

    def detect(self, images, classes):
        """Boxes above the thresholds for every image, with per-batch latency."""
        text = ". ".join(c.lower() for c in classes) + "."
        boxes, self.latency_ms = [], []
        for i in range(0, len(images), self.batch_size):
            with timer(f"{self.name}.batch"):
                batch = self._run(images[i:i + self.batch_size], text)
            self.latency_ms += [TIMINGS[f"{self.name}.batch"][-1] / len(batch)] * len(batch)
            boxes += batch
        return boxes
