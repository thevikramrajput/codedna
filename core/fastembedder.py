"""
CodeDNA Fast Embedder
=====================
Dense code embeddings through fastembed (ONNX runtime), so CodeDNA can
produce 384-dimension vectors on a small free host without installing
PyTorch or a GPU stack.

The public surface mirrors core.embedder.CodeEmbedder, so the rest of the
pipeline does not care which one is in use.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from core.parser import CodeUnit

logger = logging.getLogger(__name__)


class FastEmbedder:
    """Generates dense embeddings with fastembed's ONNX models."""

    def __init__(self, model_name: Optional[str] = None):
        from fastembed import TextEmbedding

        self.model_name = model_name or getattr(
            config, "FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"
        )
        logger.info("Loading fastembed model: %s", self.model_name)
        self.model = TextEmbedding(
            model_name=self.model_name,
            max_length=getattr(config, "EMBED_MAX_TOKENS", 256),
        )
        probe = next(iter(self.model.embed(["dimension probe"])))
        self.dimension = int(np.asarray(probe).size)
        logger.info("Model loaded. Embedding dimension: %s", self.dimension)

    def _prepare_code_text(self, unit: CodeUnit) -> str:
        parts = [f"{unit.unit_type}: {unit.name}", f"language: {unit.language}"]
        if unit.docstring:
            parts.append(f"description: {unit.docstring[:200]}")
        if unit.parameters:
            parts.append(f"parameters: {', '.join(unit.parameters)}")
        parts.append(f"code:\n{unit.code[: getattr(config, 'EMBED_CODE_CHARS', 600)]}")
        return "\n".join(parts)

    @staticmethod
    def _normalize(vectors) -> List[List[float]]:
        matrix = np.asarray(list(vectors), dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).tolist()

    def embed_unit(self, unit: CodeUnit) -> List[float]:
        return self.embed_text(self._prepare_code_text(unit))

    def embed_units(self, units: List[CodeUnit], batch_size: int = 8) -> List[List[float]]:
        if not units:
            return []
        texts = [self._prepare_code_text(unit) for unit in units]
        logger.info("Generating embeddings for %s code units...", len(texts))
        return self._normalize(self.model.embed(texts, batch_size=batch_size))

    def embed_query(self, query: str) -> List[float]:
        return self.embed_text(query)

    def embed_text(self, text: str) -> List[float]:
        return self._normalize(self.model.embed([text]))[0]

    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        a = np.asarray(embedding1, dtype=np.float32)
        b = np.asarray(embedding2, dtype=np.float32)
        denominator = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
        return float(np.dot(a, b) / denominator)

    def get_dimension(self) -> int:
        return self.dimension
