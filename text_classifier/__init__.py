"""Classificador de texto em portugues com scikit-learn."""

from .data import load_dataset
from .pipeline import build_pipeline, evaluate, load_model, save_model, train

__all__ = [
    "load_dataset",
    "build_pipeline",
    "train",
    "evaluate",
    "save_model",
    "load_model",
]

__version__ = "0.1.0"
