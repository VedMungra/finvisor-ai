"""Document search: a vector search and a word search make a shortlist, then a reranker orders it.

Every chunk has a `user_id`: its uploader, or SHARED_OWNER for the bundled samples. All reads go
through visible_filter(), so one user's documents can't reach another's answers.
"""
import logging
import os
import threading
from itertools import zip_longest
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from search_models import get_cross_encoder_model, get_embeddings_model
from settings import SHARED_OWNER, UNKNOWN_OWNER, sample_names
from word_search import word_scores

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("Retriever")

# Relative to this file, not the working directory. Chroma silently creates an empty database
# when the path is wrong, and every question is then answered with "I don't know".
CHROMA_DB_DIR = os.path.abspath(os.path.expanduser(
    os.getenv("CHROMA_DB_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
))
COLLECTION_NAME = "tech_documents"
KEEP_WORD_MATCHES = 2


class TwoStageRetriever:
    def __init__(self, shortlist: int = 10, keep: int = 6):
        self.shortlist = shortlist
        self.keep = keep
        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DB_DIR,
            embedding_function=get_embeddings_model(),
        )
        self.reranker = get_cross_encoder_model()
        self._adopt_unowned_chunks()

    # --- Ownership ---

    def _adopt_unowned_chunks(self) -> None:
        """Gives an owner to chunks stored before owners were recorded: the samples are shared,
        and anything else is hidden, because nobody can tell whose upload it was. An earlier
        version shared those too. They have no `position`, which every newer chunk does."""
        try:
            data = self.vectorstore.get(include=["metadatas"])
            samples, stale = set(sample_names()), []
            for chunk_id, metadata in zip(data["ids"], data["metadatas"]):
                m = metadata or {}
                old = not m.get("user_id") or (m["user_id"] == SHARED_OWNER and "position" not in m)
                owner = SHARED_OWNER if m.get("source") in samples else UNKNOWN_OWNER
                if old and m.get("user_id") != owner:
                    stale.append((chunk_id, {**m, "user_id": owner}))
            if stale:
                ids, metadatas = zip(*stale)
                self.vectorstore._collection.update(ids=list(ids), metadatas=list(metadatas))
                hidden = sorted({str(m.get("source")) for m in metadatas if m["user_id"] == UNKNOWN_OWNER})
                logger.info(f"Assigned owners to {len(stale)} old chunk(s).")
                if hidden:
                    logger.warning(f"Hidden, because their owner is unknown: {', '.join(hidden)}. "
                                   f"Upload them again to use them.")
        except Exception as e:
            logger.error(f"Could not assign owners to existing chunks: {e}", exc_info=True)

    def _has(self, owner: str, source_filename: str) -> bool:
        where = {"$and": [{"user_id": owner}, {"source": source_filename}]}
        return bool(self.vectorstore.get(where=where, limit=1, include=[])["ids"])

    def owner_of(self, source_filename: str, user_id: str) -> Optional[str]:
        """Whose copy of a document this user means: their own first, then the shared one."""
        return next((o for o in (user_id, SHARED_OWNER) if self._has(o, source_filename)), None)

    def visible_filter(self, user_id: str, source_filename: Optional[str] = None) -> dict:
        """Chroma `where` clause for what a user may read, optionally within one document."""
        if source_filename:
            owner = self.owner_of(source_filename, user_id) or user_id
            return {"$and": [{"user_id": owner}, {"source": source_filename}]}
        return {"user_id": {"$in": [user_id, SHARED_OWNER]}}

    def chunks_of(self, source_filename: str, user_id: str) -> list[str]:
        """The text of every chunk of a document this user can read, in document order."""
        data = self.vectorstore.get(
            where=self.visible_filter(user_id, source_filename), include=["documents", "metadatas"]
        )
        rows = list(zip(data.get("documents") or [], data.get("metadatas") or []))
        rows.sort(key=lambda row: (row[1] or {}).get("position", 0))
        return [text for text, _ in rows]

    # --- Search ---

    def pages(
        self, query: str, source_filename: Optional[str], user_id: str, limit: int
    ) -> list[Document]:
        """The whole pages (or sections) around the best matches by meaning and by words, taking
        turns: a report's own terms find some pages that nothing else does."""
        pages, seen = [], set()
        found = self.invoke(query, source_filename, user_id)
        by_words = self._word_matches(query, self.visible_filter(user_id, source_filename)) if found else []
        turns = [match for pair in zip_longest(found, by_words) for match in pair if match]
        for match in turns:
            m = match.metadata
            section = {key: m[key] for key in ("user_id", "source", "heading") if key in m}
            if len(pages) == limit:
                break
            if tuple(section.values()) in seen:
                continue
            seen.add(tuple(section.values()))
            data = self.vectorstore.get(
                where={"$and": [{key: value} for key, value in section.items()]},
                include=["documents", "metadatas"],
            )
            parts = sorted(
                zip(data["documents"], data["metadatas"]), key=lambda part: part[1].get("position", 0)
            )
            text = "\n".join(part.removeprefix(m.get("heading", "")).strip() for part, _ in parts)
            pages.append(Document(page_content=text, metadata=m))
        return pages

    def _word_matches(self, query: str, where: dict) -> list[Document]:
        """The passages sharing the most telling words with the query. Reads every passage the
        user can see, which takes about 0.1 seconds per 1,000."""
        data = self.vectorstore.get(where=where, include=["documents", "metadatas"])
        scores = word_scores(query, data["documents"])
        best = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:self.shortlist]
        return [
            Document(id=data["ids"][i], page_content=data["documents"][i], metadata=data["metadatas"][i])
            for i in best if scores[i] > 0
        ]

    def invoke(
        self, query: str, source_filename: Optional[str] = None, user_id: str = SHARED_OWNER
    ) -> list[Document]:
        """Returns the best passages, best first. Never raises: a search failure becomes an empty
        result, which the agent handles by searching the web or saying it doesn't know."""
        try:
            where = self.visible_filter(user_id, source_filename)
            docs = self.vectorstore.similarity_search(query, k=self.shortlist, filter=where)
            word_matches = self._word_matches(query, where)
        except Exception as e:
            logger.error(f"Vector search failed in '{CHROMA_DB_DIR}': {e}", exc_info=True)
            return []
        if not docs:  # Then there are no word matches either: both searched the same passages.
            logger.info(f"No passages found for '{query}' (document: {source_filename}).")
            return []

        try:
            scores = self.reranker.score([[query, doc.page_content] for doc in docs])
        except Exception as e:
            logger.error(f"Reranking failed ({e}); using the vector search order.", exc_info=True)
            return docs[:self.keep]
        ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)
        best = [doc for doc, _ in ranked[:self.keep]]
        # The closest word matches are added without reranking: it marks down a long passage that
        # answers in one sentence, and lets weaker word matches push out better passages.
        kept = {doc.id for doc in best}
        return best + [doc for doc in word_matches[:KEEP_WORD_MATCHES] if doc.id not in kept]


_retriever_instance = None
_retriever_lock = threading.Lock()


def get_retriever_instance() -> TwoStageRetriever:
    """The one retriever this process uses, created on first call."""
    global _retriever_instance
    with _retriever_lock:
        if _retriever_instance is None:
            _retriever_instance = TwoStageRetriever()
        return _retriever_instance
