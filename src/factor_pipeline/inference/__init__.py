"""Inference backends for annotation: VLMs (local or OpenAI-compatible servers such as vLLM) and zero-shot detectors."""

from factor_pipeline.inference.base import VLM, Detector, parse, valid

__all__ = ["VLM", "Detector", "parse", "valid"]
