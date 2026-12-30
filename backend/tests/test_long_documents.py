"""A long report: hundreds of passages that say nearly the same thing."""
import time

import agent
import ingest
import pytest
from langchain_core.messages import AIMessage
from word_search import word_scores

FILLER = "Management reviewed liquidity, pricing and segment results and expects no material change."


@pytest.fixture
def report(asha):
    pages = [f"### Page {n}\n\n{FILLER}" for n in range(1, 301)]
    pages[87] += " The Osaka battery plant was impaired by $412 million."
    asha.upload("report.md", "\n\n".join(pages))
    return asha


def search(question, client):
    found = ingest.get_retriever_instance().invoke(question, "report.md", client.id)
    return [doc.page_content for doc in found]


def test_exact_words_find_a_passage_the_vector_search_misses(report, monkeypatch):
    store = ingest.get_retriever_instance()
    misses = [d for d in store.vectorstore.similarity_search("x", k=40) if "Osaka" not in d.page_content]
    monkeypatch.setattr(store.vectorstore, "similarity_search", lambda *a, **k: misses[:10])
    assert any("$412 million" in text for text in search("Why was the Osaka plant impaired?", report))


def test_the_best_word_match_survives_a_reranker_that_dislikes_it(report, monkeypatch):
    store = ingest.get_retriever_instance()
    monkeypatch.setattr(store, "reranker", type("R", (), {
        "score": staticmethod(lambda pairs: [-1 if "Osaka" in text else 1 for _, text in pairs])
    }))
    found = search("Why was the Osaka plant impaired?", report)
    assert any("$412 million" in text for text in found) and len(found) <= 5


def test_word_search_stays_inside_the_users_own_documents(asha, bilal, llm):
    asha.upload("a.md", "# A\n\nThe Osaka plant lost 111")
    bilal.upload("b.md", "# B\n\nThe Osaka plant lost 222")
    asha.ask("What did the Osaka plant lose?")
    assert llm.saw("111") and not llm.saw("222")


@pytest.mark.parametrize("question, text", [
    ("How much was spent on R&D?", "Research and development expense was $3,918 million."),
    ("What was diluted EPS?", "Diluted earnings per share were $9.37."),
    ("How many shares were repurchased?", "It repurchases shares when prices are low."),
    ("Was there an impairment?", "The plant was impaired in June."),
    ("What about note 14?", "See note 14 for details."),
])
def test_word_search_knows_endings_and_short_forms(question, text):
    scores = word_scores(question, [FILLER, text, "Note 141 covers tax."])
    assert scores[1] == max(scores) > 0


def test_word_search_copes_with_nothing_to_match():
    assert word_scores("what is it?", ["a", "b"]) == [0.0, 0.0]
    assert word_scores("(((", ["a"]) == [0.0]
    assert word_scores("revenue", []) == []


def summarise(client, llm, monkeypatch, note, limit=120):
    monkeypatch.setattr(agent, "SUMMARY_READ_SECONDS", limit)
    llm.rewrite = note
    llm.reply = lambda messages: AIMessage(content="SUMMARY")
    config = {"configurable": {"user_id": client.id}}
    return agent.summarize_document.invoke({"source_filename": "report.md"}, config)


def test_a_long_report_is_summarised_in_a_few_calls(report, llm, monkeypatch):
    assert summarise(report, llm, monkeypatch, lambda m: AIMessage(content="note")) == "SUMMARY"
    assert len(llm.rewrites) == agent.SUMMARY_MAX_PARTS and len(llm.sent) == 1
    read = "".join(str(m.content) for call in llm.rewrites for m in call)
    assert "Page 1\n" in read and "Page 300\n" in read and "Osaka" in read


def test_a_slow_summary_says_what_it_leaves_out(report, llm, monkeypatch):
    calls = []

    def note(messages):
        calls.append(1)
        if len(calls) > 3:
            time.sleep(2)
        return AIMessage(content="note")

    started = time.time()
    assert summarise(report, llm, monkeypatch, note, limit=0.5) == "SUMMARY"
    assert time.time() - started < 1.9
    assert "of 12 sections of this document could not be processed" in str(llm.last[0].content)
