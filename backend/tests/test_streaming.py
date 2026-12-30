"""POST /chat/stream."""
import asyncio
import json
import threading
import time

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import agent
import chat_routes


class StreamingModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def events(user, prompt, thread="t1"):
    reply = user.client.post("/chat/stream", headers=user.headers, json={
        "prompt": prompt, "thread_id": thread, "context_key": "global"})
    assert reply.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[6:]) for line in reply.text.splitlines() if line.startswith("data: ")]


@pytest.fixture
def says(monkeypatch, llm):
    def set_replies(*replies):
        model = StreamingModel(messages=iter(replies))
        monkeypatch.setattr(agent, "get_llm_for_role",
                            lambda role: model if role == "synthesis" else llm.for_role(role))
    return set_replies


def test_the_answer_arrives_in_pieces_then_complete(asha, says):
    asha.upload("a.md", "# A\n\nnet sales were 119")
    says(AIMessage("Net sales were 119 [Source: a.md]"))
    got = events(asha, "net sales?")
    assert [e["text"] for e in got if e["type"] == "status"] == [
        "Searching your documents", "Checking the passages", "Writing the answer"]
    tokens = [e for e in got if e["type"] == "token"]
    assert len(tokens) > 3 and len({t["id"] for t in tokens}) == 1
    done = got[-1]
    assert done["type"] == "done" and done["sources"][0]["name"] == "a.md"
    assert "".join(t["text"] for t in tokens) == done["response"]
    assert asha.get("/chat-history/global").json()["messages"][-1]["content"] == done["response"]


def test_tools_are_announced(asha, llm):
    call = {"name": "calculator", "args": {"expression": "2^10"}, "id": "c1"}
    llm.reply = lambda m: AIMessage("It is 1024.") if m[-1].type == "tool" else AIMessage("", tool_calls=[call])
    got = events(asha, "2^10?")
    assert "Calculating" in [e.get("text") for e in got]
    assert got[-1]["response"] == "It is 1024."


def test_a_failure_is_an_event_not_a_dropped_connection(asha, monkeypatch):
    def broken(*args):
        raise RuntimeError("429 quota exceeded")
        yield

    monkeypatch.setattr(chat_routes.agent_app, "stream", broken)
    got = events(asha, "hi")
    assert got[-1]["type"] == "error" and "quota" in got[-1]["detail"]


def test_a_slow_answer_keeps_the_connection_open_then_gives_up(asha, llm, monkeypatch):
    monkeypatch.setattr(chat_routes, "KEEP_ALIVE_SECONDS", 0.05)
    monkeypatch.setattr(chat_routes, "CHAT_TIMEOUT_SECONDS", 0.3)
    llm.reply = lambda m: time.sleep(1) or AIMessage("late")
    reply = asha.client.post("/chat/stream", headers=asha.headers,
                             json={"prompt": "hi", "thread_id": "t"})
    assert ": still working" in reply.text and "took longer than" in reply.text


def test_leaving_stops_the_agent(asha, llm):
    """Cancelling used to stop only the page; the server carried on paying for model calls."""
    writing, let_go = threading.Event(), threading.Event()
    call = {"name": "calculator", "args": {"expression": "1+1"}, "id": "c1"}

    def reply(messages):
        writing.set()
        let_go.wait(5)
        return AIMessage("", tool_calls=[call]) if len(llm.sent) == 1 else AIMessage("done")

    llm.reply = reply

    async def ask_then_leave():
        request = chat_routes.ChatRequest(prompt="hi", thread_id="t", context_key="global")
        response = await chat_routes.chat_stream(request, {"user_id": asha.id})
        await anext(response.body_iterator)
        await asyncio.to_thread(writing.wait, 5)
        await response.body_iterator.aclose()
        let_go.set()
        await asyncio.sleep(0.5)

    asyncio.run(ask_then_leave())
    assert len(llm.sent) == 1
    assert asha.get("/chat-history/global").json()["messages"] == []
