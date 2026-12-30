"""Asking the agent a question, as one reply or as a live stream."""
import asyncio
import base64
import json
import logging
import re
import threading
from typing import Any, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field, field_validator

import db
from agent import app as agent_app
from auth import get_current_user
from mongo_storage import load_chart
from settings import CHAT_TIMEOUT_SECONDS
from web import chat_limit, dependency_error, executor, run_with_timeout

logger = logging.getLogger("API")
router = APIRouter()

# How much of a saved conversation to give back to the agent when it has no memory of it.
RESTORED_MESSAGES = 12

# Proxies close a connection that stays silent, so say something at least this often.
KEEP_ALIVE_SECONDS = 10


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    thread_id: str = Field(..., min_length=1, max_length=200)
    source_filename: Optional[str] = None
    context_key: Optional[str] = None  # For chat history persistence

    @field_validator("source_filename")
    @classmethod
    def _blank_scope_means_global(cls, value: Optional[str]) -> Optional[str]:
        """An empty string is not the same as "no document scope": it would be passed
        straight into ChromaDB as filter {"source": ""}, which matches nothing and makes
        every question look unanswerable. Normalise it to None (= global agent)."""
        if value is None:
            return None
        value = value.strip()
        return value or None


# --- Reading the agent's answer ---

# Permissive on whitespace/casing because this tag is produced by an LLM copying an
# instruction, and models are inconsistent about exactly how they reproduce markup.
_CHART_TAG_RE = re.compile(r"<\s*chart\s*>(.*?)<\s*/\s*chart\s*>", re.IGNORECASE | re.DOTALL)

# Any leftover half-tag (model wrote an opening tag but never closed it) must still be
# scrubbed, otherwise raw markup leaks into the chat bubble.
_STRAY_CHART_TAG_RE = re.compile(r"<\s*/?\s*chart\s*>", re.IGNORECASE)

# plot_stock_chart builds ids as "<ticker>_<uuid8>"; recovering the ticker lets the
# fallback sentence below say something specific instead of something generic.
_CHART_ID_TICKER_RE = re.compile(r"^([A-Za-z][A-Za-z0-9.\-]{0,9})_[0-9a-fA-F]{6,}$")


def _message_text(content: Any) -> str:
    """Flattens a LangChain message's `content` into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        return text if isinstance(text, str) else ""
    if isinstance(content, (list, tuple)):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "\n".join(part for part in parts if part.strip())
    return str(content)


def _find_chart_ids(text: str) -> List[str]:
    """Returns every chart id mentioned in `text`, in order. The original code used
    re.search and therefore only ever saw the first tag -- when a model plotted two tickers
    the second tag was left in the prose as literal markup."""
    ids = []
    for match in _CHART_TAG_RE.finditer(text or ""):
        chart_id = match.group(1).strip()
        # A well-formed id has no whitespace; anything else is the model hallucinating
        # prose inside the tag rather than a real reference.
        if chart_id and not re.search(r"\s", chart_id):
            ids.append(chart_id)
    return ids


def _strip_chart_tags(text: str) -> str:
    """Removes all <chart> tags (matched or stray) and tidies the hole they leave behind."""
    text = text or ""
    if "<" not in text or "chart" not in text.lower():
        return text.strip()

    cleaned = _CHART_TAG_RE.sub("", text)
    cleaned = _STRAY_CHART_TAG_RE.sub("", cleaned)
    if cleaned == text:
        return text.strip()

    cleaned = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", cleaned)  # "and  for" -> "and for"
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)      # "chart ." -> "chart."
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _current_turn_messages(messages: List[Any]) -> List[Any]:
    """Narrows the checkpointed message history down to just this turn: everything after the most
    recent human message."""
    last_human_index = -1
    for index, message in enumerate(messages):
        if getattr(message, "type", None) == "human":
            last_human_index = index
    if last_human_index >= 0:
        return list(messages[last_human_index + 1:])
    return list(messages)


def _chart_fallback_text(chart_id: str) -> str:
    """Prose to return when a chart was produced but the model wrote nothing around it."""
    match = _CHART_ID_TICKER_RE.match(chart_id)
    if match:
        return (
            f"Here is the requested price chart for {match.group(1).upper()}. "
            f"Ask a follow-up if you'd like the trend, volatility, or key support and "
            f"resistance levels interpreted."
        )
    return (
        "Here is the chart you requested. Ask a follow-up if you'd like me to walk through "
        "what it shows."
    )


def _saved_conversation(user_id: str, context_key: Optional[str]) -> List[Any]:
    """The user's last messages in this chat, for an agent that has no memory of it.

    The agent's memory is in this process and is lost on every restart, while the page restores
    the conversation from MongoDB. Without this the user sees their chat but the agent doesn't.
    """
    if not context_key:
        return []
    try:
        saved = db.get_recent_chat(user_id, context_key, RESTORED_MESSAGES)
    except Exception as e:
        logger.warning(f"Could not restore the conversation: {e}")
        return []
    return [
        (HumanMessage if m["role"] == "user" else AIMessage)(content=m["content"])
        for m in saved if (m.get("content") or "").strip()
    ]


_CITATION_RE = re.compile(r"\[Source:\s*([^\]]+)\]", re.IGNORECASE)
_LOOKS_LIKE_FILE_RE = re.compile(r"\.(pdf|md|txt)\b", re.IGNORECASE)


def _check_citations(answer: str, sources: List[dict]) -> tuple:
    """Splits what the answer cites into sources it was given and files it was not.

    Returns (cited_sources, unverified_labels). A cited file that was never retrieved means the
    model made the citation up, which the page should show instead of hiding.
    """
    cited, unverified = [], []
    for label in dict.fromkeys(c.strip() for c in _CITATION_RE.findall(answer)):
        matches = [s for s in sources if s["name"] in label]
        pages = {int(n) for n in re.findall(r"\bp\.?\s*(\d+)", label)}
        if pages:
            matches = [s for s in matches if s.get("page") in pages]
        if matches:
            cited += [s for s in matches if s not in cited]
        elif _LOOKS_LIKE_FILE_RE.search(label):
            unverified.append(label)
    return cited, unverified


NO_ANSWER_FALLBACK = (
    "I wasn't able to produce an answer for that request. Please try rephrasing it, or ask "
    "about a specific document or ticker."
)


class _Turn:
    """One question: what to send the agent, and what to do with its answer."""

    def __init__(self, request: ChatRequest, user_id: str):
        self.request = request
        self.user_id = user_id
        # thread_id comes from the browser, so on its own it would let anyone continue (and read)
        # someone else's conversation. The user id comes from the signed token.
        self.config = {
            "configurable": {"thread_id": f"{user_id}:{request.thread_id}", "user_id": user_id}
        }
        history = []
        if not agent_app.get_state(self.config).values.get("messages"):
            history = _saved_conversation(user_id, request.context_key)
        self.input = {
            "messages": history + [HumanMessage(content=request.prompt)],
            "source_filename": request.source_filename,
        }

    def finish(self, state: dict) -> dict:
        """Builds the reply from the agent's final state, and saves the exchange."""
        messages = _current_turn_messages(state.get("messages") or [])
        # The tool's own output carries the chart id too, so the chart survives a model that
        # forgets to repeat it.
        chart_ids = [i for m in messages for i in _find_chart_ids(_message_text(m.content))]
        chart_id = chart_ids[-1] if chart_ids else None
        chart = self._chart(chart_id)

        answers = (_strip_chart_tags(_message_text(m.content)) for m in reversed(messages) if m.type == "ai")
        text = next((a for a in answers if a), None)
        if not text:
            logger.warning(f"The agent wrote no text for thread '{self.request.thread_id}'.")
            text = _chart_fallback_text(chart_id) if chart_id else NO_ANSWER_FALLBACK

        # Some models write citations in these brackets, which would lose their link to the source.
        text = re.sub(r"【\s*(Source:[^】]*?)\s*】", r"[\1]", text, flags=re.I)
        sources, unverified = _check_citations(text, state.get("sources") or [])
        if unverified:
            logger.warning(f"The answer cites sources that were not retrieved: {unverified}")
        self._save(text, {
            "chart_id": chart_id if chart else None,
            "sources": sources,
            "unverified_citations": unverified,
        })
        return {
            "response": text,
            "chart_base64": chart,
            "sources": sources,
            "unverified_citations": unverified,
        }

    def _chart(self, chart_id: Optional[str]) -> Optional[str]:
        """A missing chart is logged, not raised: the written answer is still worth having."""
        if not chart_id:
            return None
        try:
            png = load_chart(chart_id)
        except Exception as e:
            logger.warning(f"Could not load chart '{chart_id}': {e}")
            return None
        if not png:
            logger.warning(f"Chart '{chart_id}' was mentioned but is not stored.")
            return None
        return base64.b64encode(png).decode()

    def _save(self, answer: str, extra: dict) -> None:
        if not self.request.context_key:
            return
        extra = {k: v for k, v in extra.items() if v}
        try:
            for role, content, more in (("user", self.request.prompt, None), ("agent", answer, extra)):
                db.save_chat_message(
                    user_id=self.user_id, thread_id=self.request.thread_id,
                    context_key=self.request.context_key, role=role, content=content, extra=more or None,
                )
        except Exception as e:
            logger.warning(f"Could not save the conversation: {e}")


@router.post("/chat")
def chat(request: ChatRequest, user: dict = Depends(get_current_user)):
    """Answers in one reply: {"response", "chart_base64", "sources", "unverified_citations"}."""
    chat_limit.spend(user["user_id"])
    turn = _Turn(request, user["user_id"])
    try:
        state = run_with_timeout(
            lambda: agent_app.invoke(turn.input, turn.config), CHAT_TIMEOUT_SECONDS, "The assistant"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing chat request: {e}", exc_info=True)
        raise dependency_error(e, "Could not complete this request")
    return turn.finish(state)


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest, user: dict = Depends(get_current_user)):
    """Answers as server-sent events, each a JSON object with a "type":

    status  {"text"}        what the agent is doing now
    token   {"id", "text"}  more of the answer; a new id means it started again
    done    the same reply as POST /chat
    error   {"detail"}

    Closing the connection stops the agent at its next step.
    """
    chat_limit.spend(user["user_id"])
    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()
    stopped = threading.Event()

    def send(event: dict) -> None:
        loop.call_soon_threadsafe(events.put_nowait, event)

    def work() -> None:
        try:
            turn = _Turn(request, user["user_id"])
            for event in agent_app.stream(turn.input, turn.config):
                if stopped.is_set():
                    logger.info("The reader left; stopped answering.")
                    return
                if event["type"] == "state":
                    event = {"type": "done", **turn.finish(event["state"])}
                send(event)
        except Exception as e:
            logger.error(f"Error while streaming an answer: {e}", exc_info=True)
            error = dependency_error(e, "Could not complete this request")
            send({"type": "error", "detail": error.detail})

    async def body():
        deadline = loop.time() + CHAT_TIMEOUT_SECONDS
        loop.run_in_executor(executor, work)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(events.get(), KEEP_ALIVE_SECONDS)
                except asyncio.TimeoutError:
                    if loop.time() < deadline:
                        yield ": still working\n\n"
                        continue
                    event = {"type": "error", "detail": (
                        f"The assistant took longer than {CHAT_TIMEOUT_SECONDS:g} seconds. "
                        f"Please try again, or ask something simpler.")}
                yield f"data: {json.dumps(event)}\n\n"
                if event["type"] in ("done", "error"):
                    return
        finally:
            stopped.set()

    return StreamingResponse(
        body(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
