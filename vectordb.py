import hashlib
import os

import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"


class VectorDB:
    def __init__(self):
        self.embedder = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
        self.texts: list[str] = []
        self.matrix = np.empty((0, 0))  # one row per chunk
        self.query_cache: dict[str, np.ndarray] = {}
        self.dims: int | None = None  # None means use all numbers
        self.normalize = True

    def add(self, texts: list[str], cache_dir: str | None = None) -> None:
        self.texts = texts
        cache_file = None
        if cache_dir:
            # The file name comes from a hash of the model name and the texts.
            # Edit one word of the handbook and the hash changes, so the old
            # cache is never used by mistake.
            key = hashlib.sha256(
                (EMBED_MODEL + "\n" + "\n".join(texts)).encode("utf-8")
            ).hexdigest()[:12]
            cache_file = os.path.join(cache_dir, f"cache_{key}.npy")
            if os.path.exists(cache_file):
                self.matrix = np.load(cache_file)
                return
        self.matrix = np.array(self.embedder.embed_documents(texts))
        if cache_file:
            np.save(cache_file, self.matrix)

    def search(self, query: str, k: int = 3, threshold: float = 0.0):
        if query not in self.query_cache:
            self.query_cache[query] = np.array(self.embedder.embed_query(query))
        q = self.query_cache[query]
        matrix = self.matrix
        if self.dims:
            matrix, q = matrix[:, : self.dims], q[: self.dims]  # keep first N numbers
            if self.normalize:  # divide each vector by its own length
                matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
                q = q / np.linalg.norm(q)
        scores = matrix @ q  # one dot product per chunk
        best_first = np.argsort(scores)[::-1]
        results = []
        for i in best_first[:k]:
            if scores[i] >= threshold:
                results.append((float(scores[i]), self.texts[i]))
        return results


def load_chunks(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    parts = [p.strip() for p in text.split("\n\n")]
    return [p for p in parts if p and not p.startswith("#")]