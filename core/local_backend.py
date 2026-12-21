"""
CodeDNA Local Backend
=====================
An in-process vector store that implements the same surface the app uses
from Endee, so CodeDNA can run on a plain free Python host (Streamlit
Community Cloud and friends) with no separate database server.

The dense index is exact cosine search over the embedding matrix
(numpy), the hybrid index blends dense cosine with TF-IDF sparse cosine,
and the anti-pattern index holds the curated pattern library.

Nothing here needs a network service. Endee stays available as an
optional backend: set VECTOR_BACKEND=endee (or ENDEE_HOST) to use it.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from core.parser import CodeUnit

logger = logging.getLogger(__name__)


@dataclass
class LocalSearchResult:
    """Same shape as core.searcher.SearchResult."""

    id: str
    similarity: float
    metadata: Dict[str, Any]
    code_preview: str = ""

    def __repr__(self) -> str:
        return (
            f"LocalSearchResult(name={self.metadata.get('name', '?')}, "
            f"sim={self.similarity:.4f})"
        )


@dataclass
class UnitHit:
    """A search hit that still carries its parsed code unit."""

    unit: CodeUnit
    score: float
    metadata: Dict[str, Any]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _minmax(scores: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Scale scores to 0-1 across the candidate set (optionally only masked rows)."""
    values = scores[mask] if mask is not None else scores
    if not values.size:
        return np.zeros_like(scores, dtype=np.float32)
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-9:
        return np.zeros_like(scores, dtype=np.float32)
    scaled = (scores - low) / (high - low)
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def _normalize_sparse(indices, values) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(indices, dtype=np.int64).ravel()
    val = np.asarray(values, dtype=np.float32).ravel()
    if idx.size != val.size:
        size = min(idx.size, val.size)
        idx, val = idx[:size], val[:size]
    norm = float(np.linalg.norm(val)) or 1.0
    return idx, val / norm


class LocalIndex:
    """A single in-memory vector index."""

    def __init__(self, name: str, dimension: int, sparse_dim: Optional[int] = None):
        self.name = name
        self.dimension = dimension
        self.sparse_dim = sparse_dim
        self._ids: List[str] = []
        self._metas: List[Dict[str, Any]] = []
        self._filters: List[Dict[str, Any]] = []
        self._sparse: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
        self._row_of: Dict[str, int] = {}
        self._matrix: Optional[np.ndarray] = None

    # ── writes ──────────────────────────────────────────────────────
    def clear(self) -> None:
        self._ids, self._metas, self._filters, self._sparse = [], [], [], []
        self._row_of = {}
        self._matrix = None

    def upsert(self, vectors: List[Dict[str, Any]]) -> int:
        if not vectors:
            return 0
        position = {vid: i for i, vid in enumerate(self._ids)}
        rows = self._matrix.tolist() if self._matrix is not None else []

        for item in vectors:
            vector = np.asarray(item["vector"], dtype=np.float32).ravel()
            if vector.size != self.dimension:
                logger.warning(
                    "Skipping %s: dimension %s != index %s",
                    item.get("id"), vector.size, self.dimension,
                )
                continue
            sparse = None
            if item.get("sparse_indices") is not None:
                sparse = _normalize_sparse(
                    item["sparse_indices"], item.get("sparse_values", [])
                )
            row = (
                vector.tolist(),
                item.get("meta") or {},
                item.get("filter") or {},
                sparse,
            )
            vid = str(item["id"])
            if vid in position:
                rows[position[vid]] = row
            else:
                position[vid] = len(rows)
                rows.append(row)
                self._ids.append(vid)

        if rows:
            self._row_of = {vid: position[vid] for vid in self._ids}
            self._matrix = _normalize_rows(np.asarray([r[0] for r in rows], dtype=np.float32))
            self._metas = [r[1] for r in rows]
            self._filters = [r[2] for r in rows]
            self._sparse = [r[3] for r in rows]
        return len(vectors)

    # ── reads ───────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self._ids)

    @property
    def size(self) -> int:
        return len(self._ids)

    def _mask(self, filters: Optional[Dict[str, Any]]) -> np.ndarray:
        mask = np.ones(len(self._ids), dtype=bool)
        if not filters:
            return mask
        for i, row_filter in enumerate(self._filters):
            for field, condition in filters.items():
                value = row_filter.get(field)
                if isinstance(condition, dict):
                    if "$eq" in condition and value != condition["$eq"]:
                        mask[i] = False
                    if "$in" in condition and value not in condition["$in"]:
                        mask[i] = False
                    if "$range" in condition:
                        bounds = condition["$range"]
                        if "gte" in bounds and (value is None or value < bounds["gte"]):
                            mask[i] = False
                        if "lte" in bounds and (value is None or value > bounds["lte"]):
                            mask[i] = False
                elif value != condition:
                    mask[i] = False
        return mask

    def vector_for(self, vector_id: str) -> Optional[List[float]]:
        row = self._row_of.get(vector_id)
        if row is None or self._matrix is None:
            return None
        return self._matrix[row].tolist()

    def query(
        self,
        vector: List[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        sparse_indices: Optional[List[int]] = None,
        sparse_values: Optional[List[float]] = None,
        alpha: float = 0.5,
    ) -> List[Dict[str, Any]]:
        if self._matrix is None or not len(self._ids):
            return []

        query_vector = np.asarray(vector, dtype=np.float32).ravel()
        if query_vector.size != self.dimension:
            raise ValueError(
                f"Query dimension {query_vector.size} does not match index {self.dimension}"
            )
        norm = float(np.linalg.norm(query_vector)) or 1.0
        query_vector = query_vector / norm

        scores = self._matrix @ query_vector

        mask = self._mask(filter)
        if not mask.any():
            return []

        if sparse_indices is not None and any(self._sparse):
            s_idx, s_val = _normalize_sparse(sparse_indices, sparse_values or [])
            sparse_scores = np.zeros(len(self._ids), dtype=np.float32)
            if s_idx.size:
                for i, row_sparse in enumerate(self._sparse):
                    if not row_sparse:
                        continue
                    r_idx, r_val = row_sparse
                    common, a_pos, b_pos = np.intersect1d(
                        r_idx, s_idx, assume_unique=False, return_indices=True
                    )
                    if common.size:
                        sparse_scores[i] = float(np.dot(r_val[a_pos], s_val[b_pos]))
            if sparse_scores.any():
                # Dense cosine and TF-IDF cosine live on different scales: for a
                # 300-unit repo the dense scores sit in a narrow 0.55-0.80 band
                # while sparse runs 0-0.4, so averaging them raw let keyword noise
                # outrank the semantic match ("how are proxies mounted" ranked
                # httpx.request above httpx.Proxy). Scale both to 0-1 across the
                # candidates, then blend.
                dense_norm = _minmax(scores, mask)
                sparse_norm = _minmax(sparse_scores, mask)
                scores = alpha * dense_norm + (1.0 - alpha) * sparse_norm
        masked = np.where(mask, scores, -np.inf)
        k = int(min(max(top_k, 1), int(mask.sum())))
        top = np.argpartition(-masked, k - 1)[:k]
        top = top[np.argsort(-masked[top])]
        return [
            {
                "id": self._ids[i],
                "similarity": float(masked[i]),
                "meta": self._metas[i],
            }
            for i in top
            if np.isfinite(masked[i])
        ]


class LocalVectorStore:
    """Process-wide registry of local indexes (survives Streamlit reruns)."""

    _instance: Optional["LocalVectorStore"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._indexes: Dict[str, LocalIndex] = {}
        self._lock = threading.Lock()

    @classmethod
    def instance(cls) -> "LocalVectorStore":
        with LocalVectorStore._lock:
            if cls._instance is None:
                cls._instance = LocalVectorStore()
            return cls._instance

    def create_index(self, name: str, dimension: int, sparse_dim: Optional[int] = None) -> LocalIndex:
        with self._lock:
            index = self._indexes.get(name)
            if index is None or index.dimension != dimension:
                index = LocalIndex(name=name, dimension=dimension, sparse_dim=sparse_dim)
                self._indexes[name] = index
            return index

    def get_index(self, name: str) -> Optional[LocalIndex]:
        return self._indexes.get(name)

    def list_indexes(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": idx.name,
                "dimension": idx.dimension,
                "sparse_dim": idx.sparse_dim,
                "size": idx.size,
            }
            for idx in self._indexes.values()
        ]

    def delete_index(self, name: str) -> None:
        with self._lock:
            self._indexes.pop(name, None)


class LocalIndexer:
    """Drop-in replacement for EndeeIndexer backed by LocalVectorStore."""

    def __init__(self, embedder=None, sparse_gen=None, store: Optional[LocalVectorStore] = None):
        self.embedder = embedder
        self.sparse_gen = sparse_gen
        self.store = store or LocalVectorStore.instance()

    def _dimension(self, fallback: int) -> int:
        return self.embedder.get_dimension() if self.embedder else fallback

    def setup_indexes(self) -> Dict[str, bool]:
        dim = self._dimension(config.DENSE_DIMENSION)
        self.store.create_index(config.DENSE_INDEX_NAME, dim)
        self.store.create_index(config.HYBRID_INDEX_NAME, dim, sparse_dim=config.HYBRID_SPARSE_DIM)
        self.store.create_index(config.ANTIPATTERN_INDEX_NAME, dim)
        return {"dense": True, "hybrid": True, "antipattern": True}

    def list_indexes(self) -> List[Dict[str, Any]]:
        return self.store.list_indexes()

    def delete_all_indexes(self) -> None:
        for name in (
            config.DENSE_INDEX_NAME,
            config.HYBRID_INDEX_NAME,
            config.ANTIPATTERN_INDEX_NAME,
        ):
            self.store.delete_index(name)

    def get_index_stats(self) -> Dict[str, Any]:
        stats = {}
        for name in (
            config.DENSE_INDEX_NAME,
            config.HYBRID_INDEX_NAME,
            config.ANTIPATTERN_INDEX_NAME,
        ):
            index = self.store.get_index(name)
            stats[name] = (
                {"status": "active", "size": index.size} if index else {"status": "not_found"}
            )
        return stats

    def upsert_to_dense(self, units: List[CodeUnit], embeddings=None) -> int:
        index = self.store.create_index(
            config.DENSE_INDEX_NAME, self._dimension(config.DENSE_DIMENSION)
        )
        embeddings = embeddings or self.embedder.embed_units(units)
        vectors = [
            {
                "id": unit.id,
                "vector": embedding,
                "meta": unit.to_metadata(),
                "filter": unit.to_filter(),
            }
            for unit, embedding in zip(units, embeddings)
        ]
        return index.upsert(vectors)

    def upsert_to_hybrid(self, units: List[CodeUnit], embeddings=None) -> int:
        if not self.sparse_gen or not getattr(self.sparse_gen, "is_fitted", False):
            return 0
        index = self.store.create_index(
            config.HYBRID_INDEX_NAME,
            self._dimension(config.HYBRID_DENSE_DIM),
            sparse_dim=config.HYBRID_SPARSE_DIM,
        )
        embeddings = embeddings or self.embedder.embed_units(units)
        sparse_vectors = self.sparse_gen.generate_sparse_vectors(units)
        vectors = []
        for unit, dense, sparse in zip(units, embeddings, sparse_vectors):
            sparse_idx, sparse_val = sparse
            vectors.append(
                {
                    "id": f"hybrid_{unit.id}",
                    "vector": dense,
                    "sparse_indices": sparse_idx,
                    "sparse_values": sparse_val,
                    "meta": unit.to_metadata(),
                    "filter": unit.to_filter(),
                }
            )
        return index.upsert(vectors)

    def upsert_antipatterns(self, patterns: List[Dict[str, Any]]) -> int:
        index = self.store.create_index(
            config.ANTIPATTERN_INDEX_NAME, self._dimension(config.ANTIPATTERN_DIMENSION)
        )
        vectors = []
        for pattern in patterns:
            vectors.append(
                {
                    "id": pattern["id"],
                    "vector": self.embedder.embed_text(pattern["code"]),
                    "meta": {
                        "name": pattern["name"],
                        "category": pattern["category"],
                        "severity": pattern["severity"],
                        "description": pattern["description"],
                    },
                    "filter": {
                        "category": pattern["category"],
                        "severity": pattern["severity"],
                    },
                }
            )
        count = index.upsert(vectors)
        logger.info("Indexed %s anti-patterns", count)
        return count

    def index_codebase(self, units: List[CodeUnit]) -> Dict[str, int]:
        # Start clean so one analysis never bleeds into the next.
        self.store.delete_index(config.DENSE_INDEX_NAME)
        self.store.delete_index(config.HYBRID_INDEX_NAME)
        self.setup_indexes()

        if self.sparse_gen and len(units) > 5:
            self.sparse_gen.fit(units)

        # Embed once, index twice: dense and hybrid share the same vectors.
        embeddings = self.embedder.embed_units(units)
        results = {"dense": self.upsert_to_dense(units, embeddings)}
        results["hybrid"] = self.upsert_to_hybrid(units, embeddings)
        return results


class LocalSearcher:
    """Drop-in replacement for CodeSearcher backed by LocalVectorStore."""

    def __init__(self, embedder=None, sparse_gen=None, store: Optional[LocalVectorStore] = None):
        self.embedder = embedder
        self.sparse_gen = sparse_gen
        self.store = store or LocalVectorStore.instance()

    # ── helpers ─────────────────────────────────────────────────────
    @staticmethod
    def _to_results(raw: List[Dict[str, Any]]) -> List[LocalSearchResult]:
        return [
            LocalSearchResult(
                id=item.get("id", ""),
                similarity=float(item.get("similarity", 0.0)),
                metadata=item.get("meta", {}) or {},
            )
            for item in raw
        ]

    @staticmethod
    def _build_filters(
        language: Optional[str] = None,
        unit_type: Optional[str] = None,
        min_complexity: Optional[int] = None,
        max_complexity: Optional[int] = None,
        min_loc: Optional[int] = None,
        max_loc: Optional[int] = None,
    ) -> Dict[str, Any]:
        filters: Dict[str, Any] = {}
        if language:
            filters["language"] = {"$eq": language}
        if unit_type:
            filters["unit_type"] = {"$eq": unit_type}
        if min_complexity is not None or max_complexity is not None:
            bounds = {}
            if min_complexity is not None:
                bounds["gte"] = min_complexity
            if max_complexity is not None:
                bounds["lte"] = max_complexity
            filters["complexity"] = {"$range": bounds}
        if min_loc is not None or max_loc is not None:
            bounds = {}
            if min_loc is not None:
                bounds["gte"] = min_loc
            if max_loc is not None:
                bounds["lte"] = max_loc
            filters["loc"] = {"$range": bounds}
        return filters

    def _query(self, index_name: str, vector: List[float], top_k: int, **kwargs):
        index = self.store.get_index(index_name)
        if index is None:
            logger.warning("Index '%s' is not built yet", index_name)
            return []
        try:
            return index.query(vector=vector, top_k=top_k, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Query on '%s' failed: %s", index_name, exc)
            return []

    # ── dense / hybrid search ───────────────────────────────────────
    def search_dense(
        self,
        query: str,
        top_k: int = 10,
        language: Optional[str] = None,
        unit_type: Optional[str] = None,
        min_complexity: Optional[int] = None,
        max_complexity: Optional[int] = None,
        min_loc: Optional[int] = None,
        max_loc: Optional[int] = None,
    ) -> List[LocalSearchResult]:
        filters = self._build_filters(
            language, unit_type, min_complexity, max_complexity, min_loc, max_loc
        )
        raw = self._query(
            config.DENSE_INDEX_NAME,
            self.embedder.embed_query(query),
            top_k,
            filter=filters or None,
        )
        return self._to_results(raw)

    def search_hybrid(
        self,
        query: str,
        top_k: int = 10,
        language: Optional[str] = None,
        unit_type: Optional[str] = None,
        min_complexity: Optional[int] = None,
        max_complexity: Optional[int] = None,
        min_loc: Optional[int] = None,
        max_loc: Optional[int] = None,
    ) -> List[LocalSearchResult]:
        filters = self._build_filters(
            language=language,
            unit_type=unit_type,
            min_complexity=min_complexity,
            max_complexity=max_complexity,
            min_loc=min_loc,
            max_loc=max_loc,
        )
        dense = self.embedder.embed_query(query)
        sparse_indices = sparse_values = None
        if self.sparse_gen and getattr(self.sparse_gen, "is_fitted", False):
            try:
                sparse_indices, sparse_values = self.sparse_gen.query_sparse(query)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Sparse query failed, falling back to dense: %s", exc)
        if sparse_indices is None:
            raw = self._query(config.DENSE_INDEX_NAME, dense, top_k, filter=filters or None)
        else:
            raw = self._query(
                config.HYBRID_INDEX_NAME,
                dense,
                top_k,
                filter=filters or None,
                sparse_indices=sparse_indices,
                sparse_values=sparse_values,
                alpha=getattr(config, "HYBRID_ALPHA", 0.5),
            )
        return self._to_results(raw)

    def hybrid_search(
        self,
        query: str,
        units: List[CodeUnit],
        top_k: int = 5,
        language: Optional[str] = None,
        unit_type: Optional[str] = None,
        min_complexity: Optional[int] = None,
        max_complexity: Optional[int] = None,
        min_loc: Optional[int] = None,
        max_loc: Optional[int] = None,
    ) -> List[UnitHit]:
        """Search and return hits that still carry their parsed code unit."""
        by_id = {unit.id: unit for unit in units}
        by_id.update({f"hybrid_{unit.id}": unit for unit in units})
        hits: List[UnitHit] = []
        for result in self.search_hybrid(
            query,
            top_k=top_k,
            language=language,
            unit_type=unit_type,
            min_complexity=min_complexity,
            max_complexity=max_complexity,
            min_loc=min_loc,
            max_loc=max_loc,
        ):
            unit = by_id.get(result.id)
            if unit is not None:
                hits.append(UnitHit(unit=unit, score=result.similarity, metadata=result.metadata))
        return hits

    def find_similar_code(self, code_snippet: str, top_k: int = 10) -> List[LocalSearchResult]:
        raw = self._query(
            config.DENSE_INDEX_NAME, self.embedder.embed_text(code_snippet), top_k
        )
        return self._to_results(raw)

    def find_antipattern_matches_for_unit(
        self, unit: CodeUnit, top_k: int = 5
    ) -> List[LocalSearchResult]:
        """Check a parsed unit against the anti-pattern library without re-embedding it."""
        dense = self.store.get_index(config.DENSE_INDEX_NAME)
        vector = dense.vector_for(unit.id) if dense is not None else None
        if vector is None:
            return self.find_antipattern_matches(unit.code, top_k=top_k)
        raw = self._query(config.ANTIPATTERN_INDEX_NAME, vector, top_k)
        return self._to_results(raw)

    def find_antipattern_matches(self, code_snippet: str, top_k: int = 5) -> List[LocalSearchResult]:
        raw = self._query(
            config.ANTIPATTERN_INDEX_NAME, self.embedder.embed_text(code_snippet), top_k
        )
        return self._to_results(raw)

    def search_across_languages(
        self, query: str, languages: List[str], top_k_per_language: int = 5
    ) -> Dict[str, List[LocalSearchResult]]:
        return {
            language: self.search_dense(query, top_k=top_k_per_language, language=language)
            for language in languages
        }


def build_backend(embedder, sparse_gen):
    """Return (indexer, searcher) for the configured vector backend."""
    backend = (getattr(config, "VECTOR_BACKEND", "local") or "local").lower()
    if backend == "endee":
        from core.indexer import EndeeIndexer
        from core.searcher import CodeSearcher

        return EndeeIndexer(embedder=embedder, sparse_gen=sparse_gen), CodeSearcher(
            embedder=embedder, sparse_gen=sparse_gen
        )
    return LocalIndexer(embedder=embedder, sparse_gen=sparse_gen), LocalSearcher(
        embedder=embedder, sparse_gen=sparse_gen
    )
