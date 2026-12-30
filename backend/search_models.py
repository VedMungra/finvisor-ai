"""The two small models behind document search, run with ONNX Runtime.

Both are 8-bit versions of the PyTorch models used before. In evaluate_retrieval.py they find the
same passages, and their vectors are close enough to the old ones (cosine similarity above 0.995)
that existing documents don't need to be indexed again. They fit in a 512 MB server; PyTorch did
not.
"""
import logging
import os
import threading
from pathlib import Path

from langchain_core.embeddings import Embeddings

logger = logging.getLogger("SearchModels")

EMBEDDING_REPO = "Xenova/bge-small-en-v1.5"
RERANKER_REPO = "Xenova/ms-marco-MiniLM-L-6-v2"
MODEL_FILE = "onnx/model_quantized.onnx"

# Inside the project, because that is what Render keeps from the build for the running server.
MODEL_DIR = os.getenv("FASTEMBED_CACHE_PATH") or str(Path(__file__).with_name(".models"))
THREADS = int(os.getenv("SEARCH_MODEL_THREADS") or 0) or None

# Small batches: peak memory grows with batch size, and speed on a CPU barely changes.
BATCH_SIZE = 4

_models = {}
_lock = threading.Lock()


class OnnxEmbeddings(Embeddings):
    def __init__(self):
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType

        TextEmbedding.add_custom_model(
            "finvisor/embedding", sources=ModelSource(hf=EMBEDDING_REPO), model_file=MODEL_FILE,
            dim=384, pooling=PoolingType.CLS, normalization=True,
        )
        self._model = TextEmbedding("finvisor/embedding", cache_dir=MODEL_DIR, threads=THREADS)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts, batch_size=BATCH_SIZE)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class OnnxReranker:
    def __init__(self):
        from fastembed.common.model_description import ModelSource
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        TextCrossEncoder.add_custom_model(
            "finvisor/reranker", sources=ModelSource(hf=RERANKER_REPO), model_file=MODEL_FILE
        )
        self._model = TextCrossEncoder("finvisor/reranker", cache_dir=MODEL_DIR, threads=THREADS)

    def score(self, pairs: list) -> list[float]:
        """How well each (question, passage) pair matches. Higher is better."""
        return list(self._model.rerank_pairs(pairs, batch_size=BATCH_SIZE))


def _load(name: str, build):
    # Requests run on several threads; without the lock each could load its own copy.
    with _lock:
        if name not in _models:
            logger.info(f"Loading the {name} model...")
            _models[name] = build()
        return _models[name]


def get_embeddings_model() -> OnnxEmbeddings:
    return _load("embedding", OnnxEmbeddings)


def get_cross_encoder_model() -> OnnxReranker:
    return _load("reranking", OnnxReranker)


if __name__ == "__main__":
    # Run at build time so that the first question doesn't wait for a download.
    get_embeddings_model()
    get_cross_encoder_model()
    print(f"Search models are ready in {MODEL_DIR}")
