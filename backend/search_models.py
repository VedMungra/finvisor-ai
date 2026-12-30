"""The two small models behind document search, run with ONNX Runtime.

Both are 8-bit versions of the PyTorch models used before. In evaluate_retrieval.py they find the
same passages, and their vectors are close enough to the old ones (cosine similarity above 0.995)
that existing documents don't need to be indexed again. They fit in a 512 MB server; PyTorch did
not.
"""
import logging
import os
import threading
import time
from pathlib import Path

# Read when huggingface_hub is first imported. Its default is to give up after 10 seconds, and its
# newer "xet" transfer can hang for good on an unreliable connection.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

from langchain_core.embeddings import Embeddings  # noqa: E402

logger = logging.getLogger("SearchModels")

EMBEDDING_REPO = "Xenova/bge-small-en-v1.5"
RERANKER_REPO = "Xenova/ms-marco-MiniLM-L-6-v2"
MODEL_FILE = "onnx/model_quantized.onnx"
FILES = [MODEL_FILE, "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
DOWNLOAD_ATTEMPTS = 8

# Inside the project, because that is what Render keeps from the build for the running server.
MODEL_DIR = os.getenv("FASTEMBED_CACHE_PATH") or str(Path(__file__).with_name(".models"))
THREADS = int(os.getenv("SEARCH_MODEL_THREADS") or 0) or None

# Small batches: peak memory grows with batch size, and speed on a CPU barely changes.
BATCH_SIZE = 4

_models = {}
_lock = threading.Lock()


def _model_folder(repo: str) -> str:
    """Returns the folder holding a model's files, downloading them if they aren't all there.

    Once downloaded, a model never touches the network again.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import close_session

    wanted = {"repo_id": repo, "allow_patterns": FILES, "cache_dir": MODEL_DIR}
    try:
        folder = snapshot_download(**wanted, local_files_only=True)
        if all((Path(folder) / name).exists() for name in FILES):
            return folder
    except Exception:
        pass  # Nothing downloaded yet.

    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            # One file at a time: when a connection drops, huggingface_hub replaces its shared
            # client, which breaks any other download still using the old one.
            return snapshot_download(**wanted, max_workers=1)
        except Exception as e:
            reason = f"{type(e).__name__}: {e}".splitlines()[0][:200]
            if attempt == DOWNLOAD_ATTEMPTS:
                raise RuntimeError(
                    f"Could not download {repo} after {attempt} attempts. Check the internet "
                    f"connection and run this again; finished files are kept. ({reason})"
                ) from e
            wait = min(2 ** attempt, 20)
            logger.warning(f"Download of {repo} was interrupted ({reason}). Trying again in {wait}s "
                           f"({attempt}/{DOWNLOAD_ATTEMPTS})...")
            close_session()
            time.sleep(wait)


class OnnxEmbeddings(Embeddings):
    def __init__(self):
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType

        TextEmbedding.add_custom_model(
            "finvisor/embedding", sources=ModelSource(hf=EMBEDDING_REPO), model_file=MODEL_FILE,
            dim=384, pooling=PoolingType.CLS, normalization=True,
        )
        self._model = TextEmbedding(
            "finvisor/embedding", specific_model_path=_model_folder(EMBEDDING_REPO), threads=THREADS
        )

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
        self._model = TextCrossEncoder(
            "finvisor/reranker", specific_model_path=_model_folder(RERANKER_REPO), threads=THREADS
        )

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
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        get_embeddings_model()
        get_cross_encoder_model()
    except RuntimeError as e:
        raise SystemExit(str(e))
    print(f"Search models are ready in {MODEL_DIR}")
