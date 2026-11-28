"""Exact cosine retrieval using the native image-search kernel."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys

import numpy as np


@lru_cache(maxsize=1)
def _native_search():
    name = "asuna_vector_search.dll" if sys.platform == "win32" else "libasuna_vector_search.dylib" if sys.platform == "darwin" else "libasuna_vector_search.so"
    build = Path(__file__).resolve().parents[1] / "native" / "build"
    configured = os.environ.get("ASUNA_SEARCH_LIBRARY")
    candidates = [Path(configured)] if configured else [build / name, build / "Release" / name]
    for path in candidates:
        if path.is_file():
            library = ctypes.CDLL(str(path))
            function = library.asuna_search
            pointer = ctypes.POINTER(ctypes.c_float)
            function.argtypes = [pointer, pointer, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                                 ctypes.POINTER(ctypes.c_size_t), pointer]
            function.restype = ctypes.c_int
            return function
    raise RuntimeError("Native search library not found; build BE/native with CMake")

def _normalized(values: np.ndarray, axis: int) -> np.ndarray:
    """Normalize without overflowing or underflowing on finite inputs."""
    scale = np.max(np.abs(values), axis=axis, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("embedding vectors must not be zero")
    values = values / scale
    return values / np.sqrt(np.sum(values * values, axis=axis, keepdims=True))


def image_id(path: str) -> str:
    """``db/P01_01.jpg`` -> ``P01_01`` (same rule as processing/evaluate.py)."""
    return PurePosixPath(path.replace("\\", "/")).stem


class ImageIndex:
    """Load an NPZ once and rank images by descending similarity.

    ``metric`` is ``"cosine"`` (embeddings, native kernel) or ``"intersection"``
    (color histograms: sum of element-wise minimum, in [0, 1]). ``scope`` keeps
    only paths starting with that prefix, e.g. ``"db/"`` so the 10 query images
    never appear as results; an empty scope keeps every path.

    Ties are resolved by original archive row order. A nonnegative ``top_k``
    larger than the number of images returns all images; zero returns none.
    """

    def __init__(self, path: Path, scope: str = "", metric: str = "cosine"):
        if metric not in ("cosine", "intersection"):
            raise ValueError("metric must be cosine or intersection")
        self.metric = metric
        with np.load(path, allow_pickle=False) as archive:
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ValueError("index must be an NPZ archive")
            if "embeddings" not in archive or "paths" not in archive:
                raise ValueError("index must contain embeddings and paths")
            embeddings = archive["embeddings"]
            paths = archive["paths"]

        if embeddings.ndim != 2 or embeddings.shape[1] == 0:
            raise ValueError("embeddings must have shape (images, dimensions) with positive dimensions")
        if embeddings.dtype.kind not in "fiu":
            raise ValueError("embeddings must be real numeric values")
        if paths.ndim != 1 or len(paths) != len(embeddings) or paths.dtype.kind != "U":
            raise ValueError("paths must be a one-dimensional string array matching embeddings")
        for value in paths:
            posix = PurePosixPath(value)
            windows = PureWindowsPath(value)
            if (not value or "\x00" in value or posix.is_absolute() or windows.is_absolute()
                    or windows.drive or ".." in posix.parts or ".." in windows.parts
                    or value in (".", "..")):
                raise ValueError("paths must be nonempty relative image paths")

        if scope:
            keep = np.array([str(value).startswith(scope) for value in paths], dtype=bool)
            if not keep.any():
                raise ValueError(f"no indexed paths start with {scope!r}")
            embeddings, paths = embeddings[keep], paths[keep]

        dtype = np.float64 if embeddings.dtype.kind == "f" and embeddings.dtype.itemsize > 4 else np.float32
        embeddings = np.asarray(embeddings, dtype=dtype, order="C")
        if not np.isfinite(embeddings).all():
            raise ValueError("embeddings must be finite")
        if metric == "intersection":
            if (embeddings < 0).any():
                raise ValueError("histograms must be nonnegative")
            sums = embeddings.sum(axis=1, keepdims=True)
            if np.any(sums == 0):
                raise ValueError("histograms must not be empty")
            self._embeddings = np.ascontiguousarray(embeddings / sums, dtype=np.float32)
        else:
            self._embeddings = np.ascontiguousarray(
                _normalized(embeddings, axis=1) if len(embeddings) else embeddings, dtype=np.float32
            )
        self._paths = paths.tolist()
        self._ids = [image_id(value) for value in self._paths]

    def __len__(self) -> int:
        return len(self._paths)

    def search_excluding(self, vector: np.ndarray, top_k: int, exclude_ids=(), duplicate_threshold: float = 1.01):
        """Rank, then drop the query image itself.

        A result is dropped when its ID is in ``exclude_ids`` (uploaded file name
        matches a database image) or when its score is at least
        ``duplicate_threshold`` (same picture under another name). Returns
        ``(results, excluded)`` where ``excluded`` lists the dropped paths.
        """
        exclude_ids = set(exclude_ids)
        ranked = self.search(vector, len(self._paths)) if top_k else []
        results, excluded = [], []
        for match in ranked:
            if image_id(match["path"]) in exclude_ids or match["score"] >= duplicate_threshold:
                excluded.append(match["path"])
            elif len(results) < top_k:
                results.append(match)
        return results, excluded

    def search(self, vector: np.ndarray, top_k: int) -> list[dict]:
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        vector = np.asarray(vector)
        if vector.ndim != 1 or vector.shape[0] != self._embeddings.shape[1]:
            raise ValueError("query must be a one-dimensional vector matching the index dimension")
        if vector.dtype.kind not in "fiu":
            raise ValueError("query must contain real numeric values")
        vector = np.asarray(vector, dtype=np.float64 if vector.dtype.itemsize > 4 else np.float32)
        if not np.isfinite(vector).all():
            raise ValueError("query must be finite")
        count = min(int(top_k), len(self._paths))
        if self.metric == "intersection":
            if (vector < 0).any() or vector.sum() == 0:
                raise ValueError("query histogram must be nonnegative and nonempty")
            vector = (vector / vector.sum()).astype(np.float32)
            scores = np.minimum(self._embeddings, vector).sum(axis=1)
            order = np.argsort(-scores, kind="stable")[:count]
            return [{"path": self._paths[i], "score": float(scores[i])} for i in order]
        vector = np.ascontiguousarray(_normalized(vector, axis=0), dtype=np.float32)
        if count == 0:
            return []

        ids = np.empty(count, dtype=np.uintp)
        scores = np.empty(count, dtype=np.float32)
        float_ptr = ctypes.POINTER(ctypes.c_float)
        status = _native_search()(
            self._embeddings.ctypes.data_as(float_ptr), vector.ctypes.data_as(float_ptr),
            len(self._paths), self._embeddings.shape[1], count,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)), scores.ctypes.data_as(float_ptr),
        )
        if status:
            raise RuntimeError(f"Native search failed with code {status}")
        return [{"path": self._paths[index], "score": float(score)} for index, score in zip(ids, scores)]
