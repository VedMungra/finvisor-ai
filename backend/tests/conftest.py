"""Runs the real API, agent graph and vector store with fake models and an in-memory MongoDB, so
the tests need no API keys, downloads or services."""
import hashlib
import math
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.update(
    CHROMA_DB_DIR=tempfile.mkdtemp(prefix="finvisor-test-"),
    MONGODB_URI="mongodb://localhost:1",
    REDIS_URL="redis://localhost:1/0",
    GRADER_PROVIDERS="openai",
    SYNTHESIS_PROVIDERS="openai",
    VISION_PROVIDERS="openai",
    OPENAI_API_KEY="test",
    TAVILY_API_KEY="",
    JWT_SECRET_KEY="a-private-secret-used-only-by-the-tests",
    ANONYMIZED_TELEMETRY="False",
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mongomock  # noqa: E402
import mongomock.gridfs  # noqa: E402
import pytest  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

mongomock.gridfs.enable_gridfs_integration()

import mongo_client  # noqa: E402

mongo_client._db = mongomock.MongoClient().finvisor

import retriever  # noqa: E402
import search_models  # noqa: E402

_words = lambda text: re.findall(r"[a-z0-9]+", text.lower())  # noqa: E731


class FakeEmbeddings(Embeddings):
    broken = False

    def embed_query(self, text):
        vector = [0.0] * 256
        for word in _words(text):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
        length = math.sqrt(sum(x * x for x in vector)) or 1
        return [x / length for x in vector]

    def embed_documents(self, texts):
        if FakeEmbeddings.broken:
            raise RuntimeError("embedding failed")
        return [self.embed_query(t) for t in texts]


class FakeCrossEncoder:
    def score(self, pairs):
        return [len(set(_words(a)) & set(_words(b))) for a, b in pairs]


search_models._models.update(embedding=FakeEmbeddings(), reranking=FakeCrossEncoder())

import agent  # noqa: E402
import api  # noqa: E402
import auth_routes  # noqa: E402
import db  # noqa: E402
import document_routes  # noqa: E402
import web  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class FakeLLM:
    """Records what each model role is sent. `reply` decides what the answering model says."""

    def __init__(self):
        self.sent = []
        self.rewrites = []
        self.reply = lambda messages: AIMessage(content="ok")
        self.rewrite = lambda messages: AIMessage(content="")
        self.relevant = "yes"
        self.graded = 0

    def for_role(self, role):
        return _Role(self, role)

    @property
    def last(self):
        return self.sent[-1]

    def saw(self, text):
        return any(text in str(m.content) for m in self.last)


class _Role:
    def __init__(self, llm, role):
        self.llm, self.role = llm, role

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        return _Structured(self.llm, schema)

    def invoke(self, messages):
        if self.role == "grader":
            self.llm.rewrites.append(messages)
            return self.llm.rewrite(messages)
        self.llm.sent.append(messages)
        return self.llm.reply(messages)


class _Structured:
    def __init__(self, llm, schema):
        self.llm, self.schema = llm, schema

    def invoke(self, prompt):
        if "binary_score" in self.schema.model_fields:
            self.llm.graded += 1
            return self.schema(binary_score=self.llm.relevant)
        return self.schema(questions=["First?", "Second?"])


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(agent, "get_llm_for_role", fake.for_role)
    monkeypatch.setattr(document_routes, "get_primary_llm", lambda: fake.for_role("synthesis"))
    return fake


@pytest.fixture(autouse=True)
def clean():
    """Every test starts with no users, documents, conversations or rate-limit history."""
    yield
    FakeEmbeddings.broken = False
    for name in mongo_client._db.list_collection_names():
        mongo_client._db[name].delete_many({})
    if retriever._retriever_instance:
        store = retriever._retriever_instance.vectorstore
        if ids := store.get()["ids"]:
            store.delete(ids=ids)
    agent.memory.storage.clear()
    for limiter in (web.chat_limit, web.upload_limit, auth_routes._failed_logins):
        limiter._hits.clear()


@pytest.fixture
def client(llm):
    db.init_db()
    return TestClient(api.app)


class User:
    def __init__(self, client, name):
        self.client = client
        reply = client.post("/auth/register", json={
            "username": name, "email": f"{name}@example.com", "password": "password1"}).json()
        self.id = reply["user"]["id"]
        self.headers = {"Authorization": f"Bearer {reply['token']}"}

    def get(self, path, **kw):
        return self.client.get(path, headers=self.headers, **kw)

    def delete(self, path):
        return self.client.delete(path, headers=self.headers)

    def upload(self, name, text, kind="text/markdown"):
        content = text if isinstance(text, bytes) else text.encode()
        return self.client.post("/ingest", files={"file": (name, content, kind)}, headers=self.headers)

    def ask(self, prompt, thread="t1", **extra):
        return self.client.post("/chat", headers=self.headers, json={
            "prompt": prompt, "thread_id": thread, "context_key": "global", **extra})


@pytest.fixture
def asha(client):
    return User(client, "asha")


@pytest.fixture
def bilal(client):
    return User(client, "bilal")
