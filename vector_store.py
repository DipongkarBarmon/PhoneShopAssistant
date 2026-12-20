import hashlib
import json
from pathlib import Path

import numpy as np


def file_hash(path) -> str:
    """A short 'fingerprint' of a file. If the file changes, the fingerprint changes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class VectorStore:
    """A tiny vector store: add, search, search with MMR, save to disk, load from disk."""

    def __init__(self):
        self.texts = []
        self.metadatas = []
        self.vectors = np.zeros((0, 0))

    def add(self, texts, vectors, metadatas=None):
        vectors = np.array(vectors, dtype=float)
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)   # length 1
        if len(self.texts) == 0:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])
        self.texts.extend(texts)
        self.metadatas.extend(metadatas or [{} for _ in texts])

    def _unit(self, query_vector):
        q = np.array(query_vector, dtype=float)
        return q / np.linalg.norm(q)

    def search(self, query_vector, k=3):
        """Normal search: the k most similar chunks."""
        if len(self.texts) == 0:
            return []
        scores = self.vectors @ self._unit(query_vector)
        best = np.argsort(scores)[::-1][:k]
        return [(float(scores[i]), self.texts[i], self.metadatas[i]) for i in best]

    def search_mmr(self, query_vector, k=3, fetch_k=10, lambda_mult=0.6):
        """MMR search: relevant AND different from the chunks already chosen.
        lambda_mult: 1.0 = only relevance, 0.0 = only variety."""
        if len(self.texts) == 0:
            return []
        scores = self.vectors @ self._unit(query_vector)
        candidates = [int(i) for i in np.argsort(scores)[::-1][:fetch_k]]
        selected = []
        while candidates and len(selected) < k:
            best_i, best_value = None, -1e9
            for i in candidates:
                relevance = scores[i]
                # how similar is this chunk to the ones I already picked?
                redundancy = max((float(self.vectors[i] @ self.vectors[j]) for j in selected),
                                 default=0.0)
                value = lambda_mult * relevance - (1 - lambda_mult) * redundancy
                if value > best_value:
                    best_i, best_value = i, value
            selected.append(best_i)
            candidates.remove(best_i)
        return [(float(scores[i]), self.texts[i], self.metadatas[i]) for i in selected]

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        data = {"texts": self.texts, "metadatas": self.metadatas}
        (folder / "items.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        store = cls()
        store.vectors = np.load(folder / "vectors.npy")
        data = json.loads((folder / "items.json").read_text(encoding="utf-8"))
        store.texts = data["texts"]
        store.metadatas = data["metadatas"]
        return store

    @staticmethod
    def exists(folder) -> bool:
        folder = Path(folder)
        return (folder / "vectors.npy").exists() and (folder / "items.json").exists()