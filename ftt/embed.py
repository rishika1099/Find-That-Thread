"""Dense encoders. MiniLM runs from the local Hugging Face cache; LSA needs no download at all."""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-9)).astype(np.float32)


class MiniLM:
    name = "minilm"
    model_id = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.model_id, local_files_only=True, device="cpu")

    def fit(self, texts: list[str]):
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.model.encode(texts, batch_size=128, show_progress_bar=False, convert_to_numpy=True))

    def save(self, path: Path):
        (path / "embedder.txt").write_text(self.name)


class LSA:
    """TF-IDF plus truncated SVD: a cheap dense baseline that captures some co-occurrence synonymy."""

    name = "lsa"

    def __init__(self, dims: int = 256):
        self.dims = dims
        self.vec = None
        self.svd = None

    def fit(self, texts: list[str]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1, stop_words="english")
        x = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(self.dims, x.shape[1] - 1, x.shape[0] - 1), random_state=0)
        self.svd.fit(x)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.svd.transform(self.vec.transform(texts)))

    def save(self, path: Path):
        (path / "embedder.txt").write_text(self.name)
        with open(path / "lsa.pkl", "wb") as f:
            pickle.dump((self.vec, self.svd), f)


def make(kind: str = "auto"):
    if kind in ("auto", "minilm"):
        try:
            return MiniLM()
        except Exception:
            if kind == "minilm":
                raise
    return LSA()


def load(path: Path):
    kind = (path / "embedder.txt").read_text().strip()
    if kind == "minilm":
        return MiniLM()
    e = LSA()
    with open(path / "lsa.pkl", "rb") as f:  # written by LSA.save in this index directory
        e.vec, e.svd = pickle.load(f)
    return e
