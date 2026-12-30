"""A long report: hundreds of passages that say nearly the same thing."""
import time

import agent
import ingest
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from prompts import sendable_history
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
    assert any("$412 million" in text for text in found) and len(found) <= store.keep + 2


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


def searching_for(query, answer):
    """A model that searches once, then answers."""
    def reply(messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=answer)
        call = {"name": "search_documents", "args": {"query": query}, "id": "1"}
        return AIMessage(content="", tool_calls=[call])
    return reply


BALANCE = "\n\n".join([
    "### Page 97\n\nNotes about long-term debt of 42 and leases.",
    "### Page 98\n\nConsolidated balance sheets\n\n" + "Loans and other assets are listed here. " * 40
    + "\n\nCustomer deposits 110239\n\nTotal liabilities 203643",
])


def test_the_model_can_search_again_and_gets_the_whole_page(asha, llm):
    asha.upload("bank.md", BALANCE)
    llm.reply = searching_for("consolidated balance sheets", "Deposits. 【Source: bank.md, p. 98】")
    answer = asha.ask("What do they owe most of?", source_filename="bank.md").json()
    result = next(m for m in llm.last if isinstance(m, ToolMessage))
    assert "Customer deposits 110239" in result.content and "Total liabilities 203643" in result.content
    assert "[Source: bank.md, p. 98]" in answer["response"]
    assert {s["page"] for s in answer["sources"]} == {98} and not answer["unverified_citations"]


def test_searching_again_stays_in_the_chosen_document_and_account(asha, bilal, llm):
    asha.upload("a.md", "### Page 1\n\nsecret revenue 111")
    asha.upload("other.md", "### Page 1\n\nsecret revenue 333")
    bilal.upload("a.md", "### Page 1\n\nsecret revenue 222")
    llm.reply = searching_for("secret revenue", "ok")
    bilal.ask("revenue?", source_filename="a.md")
    assert llm.saw("222") and not llm.saw("111") and not llm.saw("333")


def test_pages_from_an_earlier_question_are_not_sent_again():
    call = AIMessage(content="", tool_calls=[{"name": "search_documents", "args": {}, "id": "1"}])
    pages = ToolMessage(content="x" * 9000, name="search_documents", tool_call_id="1")
    earlier = [HumanMessage(content="a"), call, pages, AIMessage(content="b"), HumanMessage(content="c")]
    assert sum(len(str(m.content)) for m in sendable_history(earlier)) < 100
    assert pages in sendable_history(earlier[:3])


def test_a_citation_can_name_several_pages():
    from chat_routes import _check_citations
    sources = [{"name": "r.pdf", "page": n} for n in (27, 29, 31)]
    assert [s["page"] for s in _check_citations("[Source: r.pdf, p. 27, p. 29]", sources)[0]] == [27, 29]


def test_a_hash_in_a_pdf_table_does_not_hide_the_page_number(monkeypatch):
    page = type("P", (), {"extract_text": lambda self: "Exhibit\n# Description\n#\nSales were 5"})
    monkeypatch.setattr(ingest, "PdfReader", lambda data: type("R", (), {"pages": [page(), page()]}))
    chunks = ingest.split_document(ingest.extract_text_from_pdf(b""), "r.pdf")
    assert [c.metadata["heading"] for c in chunks] == ["r > Page 1", "r > Page 2"]


@pytest.mark.parametrize("answer, searches", [
    ("The report does not state this.", 1),
    ("I don't know.", 1),
    ("I couldn\u2019t find it, but I can search the document again.", 1),
    ("Deposits were 110239.", 0),
])
def test_an_answer_that_gives_up_is_replaced_after_another_search(asha, llm, answer, searches):
    asha.upload("bank.md", BALANCE)
    llm.rewrite = lambda messages: AIMessage(content='"consolidated balance sheets"')
    llm.reply = lambda messages: AIMessage(
        content="Deposits, 110239 [Source: bank.md, p. 98]" if isinstance(messages[-1], ToolMessage) else answer
    )
    reply = asha.ask("What do they owe most of?", source_filename="bank.md").json()["response"]
    assert "110239" in reply
    assert len(llm.sent) == 1 + searches
    if searches:  # The search used the reworded query, not the question.
        call = next(m for m in llm.last if getattr(m, "tool_calls", None))
        assert call.tool_calls[0]["args"] == {"query": "consolidated balance sheets"}
    assert not searches or not any(answer in str(m.content) for m in llm.last)


def test_giving_up_twice_ends_the_search(asha, llm):
    asha.upload("bank.md", BALANCE)
    llm.reply = lambda messages: AIMessage(content="The report does not state this.")
    assert asha.ask("Super Bowl?", source_filename="bank.md").json()["response"] == "The report does not state this."
    assert len(llm.sent) == 2


def test_market_answers_without_documents_do_not_trigger_a_search(asha, llm):
    llm.reply = lambda messages: AIMessage(content="I don't know.")
    asha.ask("What is the price of AAPL stock?")
    assert not any(isinstance(m, ToolMessage) for m in llm.last)
