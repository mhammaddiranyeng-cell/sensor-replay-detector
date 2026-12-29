"""Detect replayed or forged sensor data on control loops with a keyed watermark."""

from .detector import Detector, DetectorConfig, Verdict
from .model import ArxModel, fit_arx
from .watermark import Watermark

__all__ = ["ArxModel", "Detector", "DetectorConfig", "Verdict", "Watermark", "fit_arx"]
__version__ = "0.1.0"
