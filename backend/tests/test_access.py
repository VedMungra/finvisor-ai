"""Who can see and do what."""
import time

import pytest
from jose import jwt

import auth
import db
import ingest


@pytest.mark.parametrize("method, path", [
    ("GET", "/documents"), ("DELETE", "/documents"), ("DELETE", "/documents/a.md"),
    ("GET", "/documents/stats"), ("POST", "/chat"), ("POST", "/chat/stream"),
    ("POST", "/ingest"), ("POST", "/feedback"),
    ("GET", "/suggest_questions?filename=a.md"), ("GET", "/portfolio"), ("GET", "/chat-history"),
    ("GET", "/health/providers"),
])
def test_everything_but_health_needs_a_login(client, method, path):
    assert client.request(method, path).status_code == 401


def test_public_health_does_not_describe_the_server(client):
    assert set(client.get("/health").json()["providers"]) == {"ok"}


@pytest.mark.parametrize("secret", sorted(auth._PUBLISHED_SECRETS))
def test_a_token_signed_with_a_published_secret_is_rejected(client, asha, secret):
    forged = jwt.encode({"sub": asha.id, "email": "x", "exp": time.time() + 999}, secret, "HS256")
    assert client.get("/portfolio", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


@pytest.mark.parametrize("configured", ["", *sorted(auth._PUBLISHED_SECRETS)])
def test_a_missing_or_published_secret_is_replaced(monkeypatch, configured):
    monkeypatch.setenv("JWT_SECRET_KEY", configured)
    assert auth._load_jwt_secret() not in {configured, *auth._PUBLISHED_SECRETS}
    assert auth._load_jwt_secret() != auth._load_jwt_secret()


def test_one_users_documents_never_reach_another(asha, bilal, llm):
    asha.upload("plan.md", "# Plan\n\nSecret merger with Zeta Corp")
    assert asha.get("/documents").json() == {"documents": ["plan.md"], "deletable": ["plan.md"]}
    assert bilal.get("/documents").json() == {"documents": [], "deletable": []}
    assert bilal.get("/documents/stats").json() == {"documents": []}

    bilal.ask("merger with Zeta Corp?")
    assert not llm.saw("Secret merger")
    bilal.ask("merger with Zeta Corp?", source_filename="plan.md")
    assert not llm.saw("Secret merger")
    asha.ask("merger with Zeta Corp?")
    assert llm.saw("Secret merger")


def test_the_model_cannot_open_another_users_document(asha, bilal):
    from agent import summarize_document
    from vision_tool import analyze_document_visually

    asha.upload("plan.md", "# Plan\n\nSecret merger")
    as_bilal = {"configurable": {"user_id": bilal.id}}
    assert "not found" in summarize_document.invoke({"source_filename": "plan.md"}, as_bilal)
    looked = analyze_document_visually.invoke(
        {"source_filename": "plan.md", "page_number": 1, "question": "?"}, as_bilal)
    assert "not available" in looked


def test_two_users_can_upload_the_same_filename(asha, bilal, llm):
    asha.upload("q1.md", "# Q\n\nrevenue was 111")
    bilal.upload("q1.md", "# Q\n\nrevenue was 222")
    asha.ask("revenue?", source_filename="q1.md")
    assert llm.saw("111") and not llm.saw("222")
    asha.delete("/documents/q1.md")
    bilal.ask("revenue?", source_filename="q1.md")
    assert llm.saw("222")


def test_shared_samples_can_be_read_but_not_deleted(asha, llm):
    ingest.process_and_ingest("# S\n\nsample revenue 333", {"source": "sample.md"})
    assert asha.get("/documents").json() == {"documents": ["sample.md"], "deletable": []}
    asha.ask("sample revenue?")
    assert llm.saw("333")
    assert asha.delete("/documents/sample.md").status_code == 403
    asha.delete("/documents")
    assert asha.get("/documents").json()["documents"] == ["sample.md"]


def test_deleting_removes_every_copy_of_only_my_documents(asha, bilal):
    asha.upload("a.md", "# A\n\ntext")
    asha.upload("b.md", "# B\n\ntext")
    bilal.upload("c.md", "# C\n\ntext")
    assert asha.delete("/documents/nope.md").status_code == 404
    assert asha.delete("/documents").json()["message"] == "Deleted 2 documents"
    assert asha.get("/documents").json()["documents"] == []
    assert asha.get("/documents/stats").json()["documents"] == []
    assert bilal.get("/documents").json()["documents"] == ["c.md"]


@pytest.mark.parametrize("owner", [{}, {"user_id": "shared"}])  # as first stored; as once migrated
def test_uploads_from_before_ownership_are_hidden_but_samples_are_not(asha, llm, owner):
    store = ingest.get_retriever_instance()
    store.vectorstore.add_texts(
        ["private revenue 777", "sample revenue 333"],
        metadatas=[{"source": "old.pdf", **owner}, {"source": "q2_earnings.md", **owner}],
    )
    store._adopt_unowned_chunks()
    assert asha.get("/documents").json() == {"documents": ["q2_earnings.md"], "deletable": []}
    asha.ask("revenue?")
    assert llm.saw("333") and not llm.saw("777")
    asha.ask("revenue?", thread="b", source_filename="old.pdf")
    assert not llm.saw("777")
    assert asha.delete("/documents/old.pdf").status_code == 404
    asha.upload("old.pdf.md", "# Mine\n\nrevenue 888")
    assert asha.get("/documents").json()["deletable"] == ["old.pdf.md"]


def test_adopting_old_chunks_leaves_newer_shared_documents_alone(asha):
    ingest.process_and_ingest("# S\n\ntext", {"source": "added-by-the-operator.md"})
    ingest.get_retriever_instance()._adopt_unowned_chunks()
    assert asha.get("/documents").json()["documents"] == ["added-by-the-operator.md"]


def test_old_metadata_index_is_replaced(client):
    documents = db._get_db()[db.DOCUMENTS_COLLECTION]
    documents.create_index("filename", unique=True)
    documents.insert_many([{"filename": "old.md"}, {"filename": "q2_earnings.md"},
                           {"filename": "migrated.md", "user_id": "shared"}])
    db.init_db()
    owners = {d["filename"]: d["user_id"] for d in documents.find()}
    assert owners == {"old.md": "unknown", "migrated.md": "unknown", "q2_earnings.md": "shared"}
    assert "filename_1" not in documents.index_information()


def test_a_thread_id_does_not_open_someone_elses_chat(asha, bilal, llm):
    asha.ask("my salary is 42 lakh", thread="same")
    bilal.ask("what did I say?", thread="same")
    assert not llm.saw("42 lakh")


def register(client, **change):
    body = {"username": "Cara", "email": "cara@example.com", "password": "password1", **change}
    return client.post("/auth/register", json=body)


def test_a_password_too_long_for_bcrypt_is_a_clear_error(client):
    assert register(client, password="a" * 72).status_code == 200
    reply = register(client, email="c2@example.com", password="a" * 73)
    assert reply.status_code == 422 and "too long" in reply.text
    login = client.post("/auth/login", json={"email": "cara@example.com", "password": "a" * 73})
    assert login.status_code == 401


def test_simultaneous_signups_for_one_email(client, monkeypatch):
    register(client)
    monkeypatch.setattr(db, "get_user_by_email", lambda email: None)
    assert register(client).status_code == 409


def test_password_guessing_is_slowed_down(client, asha):
    def login(password):
        return client.post("/auth/login", json={"email": "asha@example.com", "password": password})

    assert [login("wrong").status_code for _ in range(10)] == [401] * 10
    assert login("password1").status_code == 429


def test_one_account_cannot_spend_without_limit(asha, monkeypatch):
    import web
    monkeypatch.setattr(web.chat_limit, "limit", 2)
    assert [asha.ask("hi").status_code for _ in range(3)] == [200, 200, 429]


def test_a_database_outage_is_reported_as_one(client, monkeypatch):
    from pymongo.errors import ServerSelectionTimeoutError

    def down(email):
        raise ServerSelectionTimeoutError("no servers")

    monkeypatch.setattr(db, "get_user_by_email", down)
    reply = client.post("/auth/login", json={"email": "a@example.com", "password": "x"})
    assert reply.status_code == 503 and "database" in reply.json()["detail"]
