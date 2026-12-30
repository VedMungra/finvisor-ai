"""The agent: a LangGraph that decides where to look, looks, and answers.

    prepare -> retrieve -> grade -> (web search) -> generate <-> tools
        \\______ clearly about market data ______/

`prepare` resets everything from the previous turn, because the graph's memory carries it over.
generate and tools can loop at most MAX_TOOL_LOOPS times; then the model must answer from what it
has.
"""
import concurrent.futures
import logging
import math
import os
import re
import threading
import uuid
from collections import OrderedDict
from typing import Annotated, Any, Iterator, Literal, Optional, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import InjectedState, ToolNode
from pydantic import BaseModel, Field

from llm_config import get_llm, get_llm_for_role
from market_tools import (
    calculate_intrinsic_value,
    calculator,
    compare_stocks,
    get_news_sentiment,
    get_stock_fundamentals,
    plot_stock_chart,
)
from prompts import (
    BASE_SYSTEM_PROMPT,
    REWRITE_PROMPT,
    SEARCH_AGAIN_PROMPT,
    build_system_prompt,
    context_message,
    sendable_history,
)
from retriever import get_retriever_instance
from settings import SHARED_OWNER
from vision_tool import analyze_document_visually

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("Agent")


class AgentState(TypedDict):
    # The message history
    messages: Annotated[Sequence[BaseMessage], add_messages]
    # The retrieved context (either from local vector DB or web)
    context: str
    # Flag to indicate if web search is needed
    web_search_required: bool
    # The current question being processed
    question: str
    # The question rewritten to stand on its own, for searching (same as `question` unless this
    # is a follow-up)
    search_query: str
    # What `context` was built from: [{"name", "page", "url", "snippet"}]
    sources: list
    # The document scope filter (if any)
    source_filename: str
    tool_loops: int
    # True while this run is on the retrieval-skipping market-data fast path. Cleared as soon
    # as we fall back to retrieval so the fallback can only ever happen once.
    fast_path: bool


# For grading we want structured output.
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")


def _as_text(content: Any) -> str:
    """Flattens any LangChain message content shape into a plain string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts).strip()
    return str(content)


def _message_text(message: Any) -> str:
    """_as_text() for a message object (or anything with a .content)."""
    return _as_text(getattr(message, "content", message))


def _latest_question(messages: Sequence[BaseMessage]) -> str:
    """Returns the most recent human turn as plain text."""
    for message in reversed(list(messages or [])):
        if isinstance(message, HumanMessage):
            return _message_text(message).strip()
    if messages:
        return _message_text(messages[-1]).strip()
    return ""


def get_primary_llm():
    """The 'synthesis' role (see llm_config.py), used by api.py's /suggest_questions endpoint. grade_documents_node and generate_node use
    get_llm_for_role() directly for the 'grader' and 'synthesis' roles respectively --
    see llm_config.py's module docstring for why these are split into separate roles with
    their own provider fallback chains."""
    return get_llm()


_web_search_tool = None
_web_search_unavailable = False


def get_web_search_tool():
    """Returns the Tavily web search tool, or None if it cannot be constructed."""
    global _web_search_tool, _web_search_unavailable
    if _web_search_tool is not None:
        return _web_search_tool
    if _web_search_unavailable:
        return None
    if not os.getenv("TAVILY_API_KEY"):
        logger.warning("TAVILY_API_KEY is not set -- web search is disabled for this process.")
        _web_search_unavailable = True
        return None
    try:
        from langchain_tavily import TavilySearch
        _web_search_tool = TavilySearch(max_results=3)
        return _web_search_tool
    except Exception as e:
        logger.warning(f"Could not initialise Tavily web search ({e}); continuing without web search.")
        _web_search_unavailable = True
        return None


# --- Market questions skip document search ---

ENABLE_MARKET_FAST_PATH = os.getenv("ENABLE_MARKET_FAST_PATH", "1").strip().lower() not in ("0", "false", "no")

# Charting is only possible via the plot_stock_chart tool, so an unscoped "plot/chart/graph"
# request is by construction a market-data request.
_CHART_INTENT_RE = re.compile(r"\b(plot|chart|charts|graph|candlestick)\b")

# Metrics that only ever come from a live quote feed, not from a static uploaded document.
_MARKET_METRIC_RE = re.compile(
    r"\b("
    r"stock price|share price|current price|price today|today'?s price|live price|"
    r"market cap|market capitali[sz]ation|p/e|pe ratio|price[- ]to[- ]earnings|forward p/e|"
    r"beta|dividend yield|52[- ]?week|moving average|intrinsic value|dcf|discounted cash flow|"
    r"fundamental|fundamentals|valuation|debt[- ]to[- ]equity|short ratio|"
    r"ticker|stock quote|analyst rating"
    r")\b"
)

# Anything hinting the user is asking about an uploaded document vetoes the fast path.
_DOCUMENT_SIGNAL_RE = re.compile(
    r"\b("
    r"document|documents|report|reports|filing|filings|pdf|10[- ]?k|10[- ]?q|8[- ]?k|"
    r"transcript|earnings call|press release|slide|slides|appendix|footnote|"
    r"page \d+|this file|the file|uploaded|attachment|"
    r"summar(?:y|ise|ize|ised|ized|ising|izing)|according to|as stated|in the text|"
    r"q[1-4]\b|fiscal|quarter|quarterly|revenue|net sales|net income|guidance|segment|"
    r"management|md&a|risk factor"
    r")\b"
)


def should_take_fast_path(question: str, source_filename: Optional[str]) -> bool:
    """True when a question is unscoped and unambiguously about live market data."""
    if not ENABLE_MARKET_FAST_PATH:
        return False
    # A question scoped to an uploaded document ALWAYS goes through retrieval. Skipping it
    # would be the same failure decide_to_generate() guards against, one node earlier.
    if source_filename:
        return False
    text = (question or "").lower()
    if not text:
        return False
    if _DOCUMENT_SIGNAL_RE.search(text):
        return False
    return bool(_CHART_INTENT_RE.search(text) or _MARKET_METRIC_RE.search(text))


def prepare_node(state: AgentState):
    """Normalises the incoming question and resets all per-run state."""
    question = _latest_question(state.get("messages", []))
    source_filename = state.get("source_filename")
    fast_path = should_take_fast_path(question, source_filename)
    if fast_path:
        logger.info(f"Fast path: '{question}' looks like a live market-data query -- skipping retrieval + grading.")
    return {
        "question": question,
        "search_query": question,
        "sources": [],
        "context": "",
        "web_search_required": False,
        "tool_loops": 0,
        "fast_path": fast_path,
    }


def route_after_prepare(state: AgentState) -> Literal["retrieve", "generate"]:
    """Sends clearly-quantitative unscoped queries straight to the tool-calling generator."""
    return "generate" if state.get("fast_path") else "retrieve"


# --- Finding context ---

def _standalone_question(messages: Sequence[BaseMessage], question: str) -> str:
    """Resolves a follow-up such as "and its margin?" into something searchable.

    Search only sees this text, not the conversation, so an unresolved "it" retrieves noise.
    The first message of a conversation needs no rewriting and costs no extra model call.
    """
    spoken = [
        m for m in messages
        if isinstance(m, HumanMessage)
        or (isinstance(m, AIMessage) and not m.tool_calls and _message_text(m).strip())
    ]
    if sum(isinstance(m, HumanMessage) for m in spoken) < 2:
        return question
    transcript = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {_message_text(m)[:600]}"
        for m in spoken[-7:]
    )
    try:
        reply = get_llm_for_role("grader").invoke(
            [SystemMessage(content=REWRITE_PROMPT), HumanMessage(content=transcript)]
        )
        rewritten = _message_text(reply).strip().strip('"')
    except Exception as e:
        logger.warning(f"Could not rewrite the follow-up question ({e}); searching with it as written.")
        return question
    if not rewritten or len(rewritten) > 600:
        return question
    if rewritten != question:
        logger.info(f"Searching for '{rewritten}' (from '{question}').")
    return rewritten


_PAGE_RE = re.compile(r"^Page (\d+)$")


def _source_of(doc) -> dict:
    """Describes a retrieved chunk for citation."""
    page = _PAGE_RE.match(str(doc.metadata.get("Section", "")))
    text = doc.page_content.removeprefix(doc.metadata.get("heading") or "")
    text = re.sub(r"^#+ .*$", "", text, flags=re.M)
    return {
        "name": doc.metadata.get("source", "Unknown"),
        "page": int(page.group(1)) if page else None,
        "url": None,
        "snippet": " ".join(text.split())[:240],
    }


def _source_label(source: dict) -> str:
    return f"{source['name']}, p. {source['page']}" if source.get("page") else source["name"]


def route_after_retrieve(state: AgentState) -> Literal["grade_documents", "generate"]:
    """Grading only decides whether to search the web, which a question about a chosen document
    never does. Skipping it there saves a model call."""
    return "generate" if state.get("source_filename") else "grade_documents"


def retrieve_node(state: AgentState, config: RunnableConfig):
    """Retrieves context from ChromaDB based on the current question."""
    question = state.get("question") or _latest_question(state.get("messages", []))
    source_filename = state.get("source_filename")
    logger.info(f"Retrieving local context for: '{question}' in scope: '{source_filename}'...")

    search_query = _standalone_question(state.get("messages", []), question)
    user_id = (config.get("configurable") or {}).get("user_id") or SHARED_OWNER
    update: dict = {"question": question, "search_query": search_query, "fast_path": False}

    if state.get("fast_path"):
        messages = list(state.get("messages", []))
        if messages:
            last = messages[-1]
            if isinstance(last, AIMessage) and not getattr(last, "tool_calls", None) and getattr(last, "id", None):
                update["messages"] = [RemoveMessage(id=last.id)]

    try:
        retriever = get_retriever_instance()
        docs = retriever.invoke(search_query, source_filename, user_id)
        
        if source_filename:
            identity_docs = retriever.invoke("What company, organization, or entity is the primary subject of this document?", source_filename, user_id)
            if identity_docs:
                identity_chunk = identity_docs[0]
                if not any(d.page_content == identity_chunk.page_content for d in docs):
                    docs.insert(0, identity_chunk)
                    
    except Exception as e:
        logger.error(f"Retrieval failed for '{question}': {e}", exc_info=True)
        docs = []

    sources = [_source_of(doc) for doc in docs]
    update["sources"] = sources
    update["context"] = "\n\n".join(
        f"Source: {_source_label(source)}\n{doc.page_content}" for source, doc in zip(sources, docs)
    )
    return update


def grade_documents_node(state: AgentState):
    """Determines whether the retrieved documents are relevant to the question."""
    logger.info("Grading document relevance...")
    question = state.get("search_query") or state.get("question", "")
    context = state.get("context", "") or ""

    if not context.strip():
        logger.info("No local documents found. Falling back to web search.")
        return {"web_search_required": True}

    prompt = f"""You are a grader assessing relevance of a retrieved document to a user question.
    Here is the retrieved document:
    \n ------- \n
    {context}
    \n ------- \n
    Here is the user question: {question}
    If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""

    grader_llm = get_llm_for_role("grader")
    try:
        score = grader_llm.with_structured_output(GradeDocuments).invoke(prompt)
        grade = _as_text(getattr(score, "binary_score", "")).strip().lower()
    except Exception as e:
        logger.warning(f"Structured output failed ({e}), using fallback prompt...")
        fallback_prompt = prompt + "\nRespond ONLY with 'yes' or 'no'."
        try:
            res = grader_llm.invoke(fallback_prompt)
            grade = _as_text(getattr(res, "content", res)).strip().lower()
        except Exception as inner:
            logger.error(f"Grader unavailable ({inner}); assuming retrieved documents are relevant.")
            return {"web_search_required": False}

    if "yes" in grade:
        logger.info("Documents are relevant.")
        return {"web_search_required": False}
    else:
        logger.info("Documents are NOT relevant. Falling back to web search.")
        return {"web_search_required": True}


def web_search_node(state: AgentState):
    """Searches the web for the answer when local documents fail."""
    question = state.get("search_query") or state.get("question", "")
    search_tool = get_web_search_tool()
    if search_tool is None:
        logger.warning("Web search requested but unavailable; continuing with no additional context.")
        return {"context": "", "sources": []}

    logger.info("Searching the web using Tavily...")
    try:
        docs = search_tool.invoke({"query": question})
    except Exception as e:
        logger.warning(f"Tavily web search failed ({e}); continuing with no additional context.")
        return {"context": "", "sources": []}

    # TavilySearch returns a dict with a 'results' key in newer versions
    results_list = docs.get('results', []) if isinstance(docs, dict) else docs
    if not isinstance(results_list, list):
        results_list = []
    tavily_answer = docs.get('answer') if isinstance(docs, dict) else None
    logger.info(f"Tavily returned {len(results_list)} result(s) for query: '{question}'. Has synthesized answer: {bool(tavily_answer)}")

    context_parts = []
    sources = []
    if tavily_answer:
        context_parts.append(f"Tavily AI Summary: {tavily_answer}")
    for d in results_list:
        if not isinstance(d, dict):
            continue
        content = (d.get('content') or "").strip()
        if content:
            url = d.get("url") or "Unknown"
            context_parts.append(f"Source: {url}\n{content}")
            sources.append({"name": url, "page": None, "url": url,
                            "snippet": " ".join(content.split())[:240]})

    web_results = "\n\n".join(context_parts)
    logger.info(f"Web results context length: {len(web_results)} chars.")

    # Replace existing context with web results
    return {"context": web_results, "sources": sources}


# --- Tools ---

SUMMARY_MAX_PARTS = 12
SUMMARY_READ_SECONDS = 120


@tool
def summarize_document(source_filename: str, config: RunnableConfig) -> str:
    """
    Generates a comprehensive executive summary of an entire document using a Map-Reduce strategy.
    Use this tool ONLY when the user explicitly asks for a general summary of the whole report.
    """
    logger.info(f"Generating comprehensive summary for {source_filename}...")

    try:
        # 1. Fetch all chunks for this document from ChromaDB
        user_id = (config.get("configurable") or {}).get("user_id") or SHARED_OWNER
        docs = get_retriever_instance().chunks_of(source_filename, user_id)
        if not docs:
            return f"Error: Document {source_filename} not found in the database."

        # 2. Split into parts: more pages make longer parts, not more calls to the model
        batch_size = max(20, math.ceil(len(docs) / SUMMARY_MAX_PARTS))
        batches = [docs[i:i + batch_size] for i in range(0, len(docs), batch_size)]

        # The cheaper model reads the parts, and the stronger one writes the summary from its notes.
        reader, llm = get_llm_for_role("grader"), get_llm_for_role("synthesis")

        # 3. Map Step: Summarize each batch concurrently
        def summarize_batch(batch, batch_index):
            text = "\n\n".join(batch)
            prompt = f"Extract the key financial metrics, risks, and strategic updates from the following text excerpt of a larger document. Be concise but comprehensive:\n\n{text}"
            logger.info(f"Summarizing batch {batch_index+1}/{len(batches)}...")
            res = reader.invoke([HumanMessage(content=prompt)])
            return _as_text(getattr(res, "content", res))

        results: list = [None] * len(batches)
        failed_batches = 0
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        try:
            future_to_index = {
                executor.submit(summarize_batch, batch, i): i
                for i, batch in enumerate(batches)
            }
            # Whatever isn't read in time is left out, and the summary says so. Waiting longer
            # would run into the limit on the whole answer and lose everything.
            done, unfinished = concurrent.futures.wait(future_to_index, timeout=SUMMARY_READ_SECONDS)
            failed_batches += len(unfinished)
            for future in done:
                index = future_to_index[future]
                try:
                    summary = future.result()
                except Exception as e:
                    failed_batches += 1
                    logger.warning(f"Batch {index+1}/{len(batches)} of '{source_filename}' failed to summarize: {e}")
                    continue
                if summary and summary.strip():
                    results[index] = summary
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        chunk_summaries = [summary for summary in results if summary]

        if failed_batches:
            logger.warning(
                f"{failed_batches}/{len(batches)} batches of '{source_filename}' failed; "
                f"summarizing from the {len(chunk_summaries)} that succeeded."
            )

        # 4. Reduce Step: Final Summary
        if len(chunk_summaries) > 1:
            logger.info("Combining batch summaries into final executive summary...")
            combined_summaries = "\n\n--- Next Section ---\n\n".join(chunk_summaries)
            coverage_note = ""
            if failed_batches:
                coverage_note = (
                    f"\n\nNote: {failed_batches} of {len(batches)} sections of this document could not be "
                    f"processed, so state plainly at the end of your summary that it covers "
                    f"{len(chunk_summaries)} of {len(batches)} sections of the document."
                )
            final_prompt = f"You are a financial analyst. Based on the following section summaries of a large document, provide a comprehensive, unified executive summary highlighting the most critical strategic and financial insights. Structure it professionally with clear headings:\n\n{combined_summaries}{coverage_note}"
            final_res = llm.invoke([HumanMessage(content=final_prompt)])
            return _as_text(getattr(final_res, "content", final_res))
        elif len(chunk_summaries) == 1:
            return chunk_summaries[0]

        if failed_batches:
            return (f"Error: every section of {source_filename} failed to summarize "
                    f"({failed_batches}/{len(batches)} batches errored). The language-model "
                    f"providers may be rate-limited -- try again shortly.")
        return "Error: Could not generate summary."
    except Exception as e:
        logger.error(f"Error summarizing document {source_filename}: {e}", exc_info=True)
        return f"Error summarizing document: {e}"


PAGES_PER_SEARCH = 3
MAX_SEARCH_CHARS = 14000  # About 4,000 tokens; the fallback provider rejects much larger requests.


@tool(response_format="content_and_artifact")
def search_documents(query: str, state: Annotated[dict, InjectedState], config: RunnableConfig):
    """
    Searches the user's documents again and returns whole pages, so tables arrive complete.
    Use it when the passages you were given don't answer the question, or answer only part of it.
    Write the query in the words a company report would use, not the user's words: for "how much do
    they owe", search "consolidated balance sheets total liabilities". Search once per fact.
    """
    logger.info(f"Searching again for '{query}'...")
    user_id = (config.get("configurable") or {}).get("user_id") or SHARED_OWNER
    pages = get_retriever_instance().pages(
        query, state.get("source_filename"), user_id, limit=PAGES_PER_SEARCH
    )
    if not pages:
        return "Nothing was found. Try different words.", []
    sources = [_source_of(page) for page in pages]
    text = "\n\n".join(
        f"Source: {_source_label(source)}\n{page.page_content[:MAX_SEARCH_CHARS // len(pages)]}"
        for source, page in zip(sources, pages)
    )
    return text, sources


tools = [search_documents, calculator, plot_stock_chart, get_stock_fundamentals, compare_stocks, get_news_sentiment,
         calculate_intrinsic_value, analyze_document_visually, summarize_document]


def _format_tool_error(e: Exception) -> str:
    logger.warning(f"Tool call raised: {e}")
    return (f"Error: that tool failed with: {e}. Do not retry it with identical arguments -- "
            f"either try a different approach or tell the user what could not be determined.")


_tool_node = ToolNode(tools, handle_tool_errors=_format_tool_error)

MAX_TOOL_LOOPS = int(os.getenv("AGENT_MAX_TOOL_LOOPS", "5"))
GRAPH_RECURSION_LIMIT = int(os.getenv("AGENT_RECURSION_LIMIT", str(2 * MAX_TOOL_LOOPS + 15)))


def tools_node(state: AgentState, config: RunnableConfig):
    """Runs the prebuilt ToolNode and increments the per-run tool-loop counter."""
    result = _tool_node.invoke(state, config)
    update = dict(result) if isinstance(result, dict) else {"messages": result}
    update["tool_loops"] = state.get("tool_loops", 0) + 1
    # Pages found by a tool can be cited too.
    found = [
        source for message in update.get("messages", [])
        if getattr(message, "name", "") == "search_documents"
        for source in message.artifact or []
    ]
    if found:
        update["sources"] = (state.get("sources") or []) + found
    return update


# --- Answering ---

UNAVAILABLE = (
    "I couldn't reach any AI provider for this question. The usual causes are a dropped internet "
    "connection, a rate limit or an expired API key. Please try again in a moment."
)


def generate_node(state: AgentState):
    """Generates the final answer using the retrieved context."""
    logger.info("Synthesizing answer...")
    context = state.get("context", "") or ""

    history = sendable_history(state.get("messages", []))
    if context.strip():
        # Just before the current question, so tool calls and their results stay together.
        asked = max((n for n, m in enumerate(history) if isinstance(m, HumanMessage)), default=0)
        history.insert(asked, context_message(context))
    messages = [SystemMessage(content=build_system_prompt(context))] + history

    try:
        response = get_llm_for_role("synthesis").bind_tools(tools).invoke(messages)
    except Exception as e:
        logger.error(f"Synthesis failed on every configured provider: {e}", exc_info=True)
        return {"messages": [AIMessage(content=UNAVAILABLE)]}

    return {"messages": [response]}


# An answer that gives up. Models often do this without searching again, although told to.
_GIVES_UP_RE = re.compile(
    r"\b(?:do(?:es)?|did|could|can|was|were|is|are)(?: not|n['’]t|not) (?:\w+ly |able to )?"
    r"(?:know|state|contain|mention|provide|specify|say|include|disclose|give|find|determine|address|"
    r"report|available|stated|mentioned|provided|specified|disclosed|included)"
    r"|\b(?:no|any) (?:\w+ )?(?:information|mention|reference|data)\b|\bunable to\b|search (?:\w+ ){0,3}again",
    re.I,
)


def _gave_up_early(state: AgentState) -> bool:
    """Whether the answer says something is missing from the documents after only one search."""
    messages = list(state.get("messages", []))
    if not messages or not state.get("context"):
        return False
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if getattr(message, "name", None) == "search_documents":
            return False
    return bool(_GIVES_UP_RE.search(_message_text(messages[-1])))


def search_again_node(state: AgentState):
    """Replaces an answer that gave up with another search, in the words a report would use."""
    question = state.get("search_query") or state.get("question", "")
    try:
        reply = get_llm_for_role("grader").invoke(
            [SystemMessage(content=SEARCH_AGAIN_PROMPT), HumanMessage(content=question)]
        )
        query = _message_text(reply).strip().strip('"')[:300] or question
    except Exception as e:
        logger.warning(f"Could not reword the search ({e}); searching for the question itself.")
        query = question
    logger.info("The first passages didn't answer this.")
    call = {"name": "search_documents", "args": {"query": query}, "id": f"again-{uuid.uuid4().hex[:12]}"}
    gave_up = [RemoveMessage(id=state["messages"][-1].id)]
    return {"messages": gave_up + [AIMessage(content="", tool_calls=[call])]}


def _collect_tool_findings(messages: Sequence[BaseMessage], limit_chars: int = 24000) -> str:
    """Flattens the ToolMessages into plain text for a final synthesis pass, keeping the latest."""
    findings = []
    for message in messages or []:
        if isinstance(message, ToolMessage):
            text = _message_text(message).strip()
            if text:
                name = getattr(message, "name", None) or "tool"
                findings.append(f"[{name}]\n{text}")
    joined = "\n\n".join(findings)
    return joined[-limit_chars:]


def _answer_from_findings(messages: Sequence[BaseMessage], question: str, context: str, reason: str) -> str:
    """Produces a final answer from data the tools already returned, without calling tools."""
    findings = _collect_tool_findings(messages)

    prompt = (
        BASE_SYSTEM_PROMPT
        + "\n\nIMPORTANT: You have run out of tool budget for this request and CANNOT call any "
          "more tools. Write the best possible final answer using only the data below. If it is "
          "not enough to answer fully, say clearly and specifically what you could not determine "
          "rather than inventing it.\n"
        + "If any of the data below contains a tag of the form <chart>SOME_ID</chart>, reproduce "
          "that tag verbatim on its own line at the end of your answer, alongside your written "
          "analysis."
    )
    data = context_message(
        f"From documents or the web:\n{context or '(none)'}\n\n"
        f"From tools:\n{findings or '(no tool results were returned)'}"
    )

    try:
        response = get_llm_for_role("synthesis").invoke(
            [SystemMessage(content=prompt), data,
             HumanMessage(content=question or "Please answer my question.")]
        )
        text = _as_text(getattr(response, "content", response)).strip()
        if text:
            return text
        logger.warning("Final synthesis returned empty content; falling back to raw tool findings.")
    except Exception as e:
        logger.error(f"Final synthesis after {reason} failed: {e}", exc_info=True)

    # Last resort: hand back the raw tool output. It is not polished, but it is real data --
    # and if a chart was generated its <chart> tag survives, so api.py can still render it.
    if findings:
        return (
            "I wasn't able to finish composing a full analysis for this request, but here is the "
            "data I gathered:\n\n" + findings
        )
    return (
        "I wasn't able to complete this request -- I kept needing more data and couldn't converge "
        "on an answer. Please try rephrasing the question, or ask about one thing at a time."
    )


def force_answer_node(state: AgentState):
    """Terminates the tool loop with a real answer once the tool budget is exhausted."""
    logger.warning(
        f"Tool budget of {MAX_TOOL_LOOPS} loop(s) exhausted; forcing a final answer from "
        f"the results gathered so far."
    )
    answer = _answer_from_findings(
        state.get("messages", []),
        state.get("question", ""),
        state.get("context", "") or "",
        reason="tool budget exhaustion",
    )
    # The last message is the tool request we are refusing. Left in the saved conversation, it
    # would be a tool call with no result.
    messages = list(state.get("messages", []))
    refused = [
        RemoveMessage(id=m.id) for m in messages[-1:]
        if isinstance(m, AIMessage) and m.tool_calls and m.id
    ]
    return {"messages": refused + [AIMessage(content=answer)]}


# --- Routing ---

# Conditional routing logic for generation to tools
def should_continue(state: AgentState) -> Literal["tools", "retrieve", "search_again", "force_answer", END]:
    """Routes after generation: another tool round, a fast-path rescue, a forced answer, or done."""
    messages = list(state.get("messages", []))
    last_message = messages[-1] if messages else None
    tool_calls = getattr(last_message, "tool_calls", None) if last_message else None

    if tool_calls:
        # Only used for logging, so never let an unexpected tool_call shape break routing.
        first = tool_calls[0]
        name = (first.get("name") if isinstance(first, dict) else getattr(first, "name", None)) or "unknown"
        tool_loops = state.get("tool_loops", 0)
        if tool_loops >= MAX_TOOL_LOOPS:
            logger.warning(
                f"Model requested '{name}' after {tool_loops} tool loop(s) -- "
                f"budget exhausted, forcing a final answer."
            )
            return "force_answer"
        logger.info(f"Calling tool: {name} (loop {tool_loops + 1}/{MAX_TOOL_LOOPS})...")
        return "tools"

    if state.get("fast_path") and state.get("tool_loops", 0) == 0:
        logger.info("Fast path produced no tool call -- falling back to the full retrieval pipeline.")
        return "retrieve"

    return "search_again" if _gave_up_early(state) else END


# Conditional routing logic for web search
def decide_to_generate(state: AgentState) -> Literal["generate", "web_search"]:
    """Determines whether to generate an answer, or route to web search."""
    if state.get("web_search_required"):
        return "web_search"
    else:
        return "generate"


workflow = StateGraph(AgentState)
for name, node in {
    "prepare": prepare_node,
    "retrieve": retrieve_node,
    "grade_documents": grade_documents_node,
    "web_search": web_search_node,
    "generate": generate_node,
    "tools": tools_node,
    "search_again": search_again_node,
    "force_answer": force_answer_node,
}.items():
    workflow.add_node(name, node)

workflow.add_edge(START, "prepare")
workflow.add_conditional_edges("prepare", route_after_prepare, ["retrieve", "generate"])
workflow.add_conditional_edges("retrieve", route_after_retrieve, ["grade_documents", "generate"])
workflow.add_conditional_edges("grade_documents", decide_to_generate, ["web_search", "generate"])
workflow.add_edge("web_search", "generate")
workflow.add_conditional_edges("generate", should_continue, ["tools", "retrieve", "search_again", "force_answer", END])
workflow.add_edge("search_again", "tools")
workflow.add_edge("tools", "generate")
workflow.add_edge("force_answer", END)

memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)


# What the user sees while each step runs. The key is the step that just finished.
_NEXT_STEP = {
    "web_search": "Writing the answer",
    "tools": "Writing the answer",
}
_TOOL_STEPS = {
    "search_documents": "Searching the document again",
    "calculator": "Calculating",
    "plot_stock_chart": "Drawing the chart",
    "get_stock_fundamentals": "Getting market data",
    "compare_stocks": "Comparing the companies",
    "get_news_sentiment": "Reading the news",
    "calculate_intrinsic_value": "Estimating the value",
    "analyze_document_visually": "Looking at the page",
    "summarize_document": "Reading the whole document",
}


def _status_after(node: str, update: dict, scoped: bool) -> Optional[str]:
    update = update or {}
    if node == "prepare":
        return "Choosing the right data" if update.get("fast_path") else "Searching your documents"
    if node == "retrieve":
        return "Writing the answer" if scoped else "Checking the passages"
    if node == "grade_documents":
        return "Searching the web" if update.get("web_search_required") else "Writing the answer"
    if node in ("generate", "search_again"):
        calls = getattr((update.get("messages") or [None])[-1], "tool_calls", None)
        return _TOOL_STEPS.get(calls[0]["name"], "Using a tool") if calls else None
    return _NEXT_STEP.get(node)


class AgentApp:
    """The graph, plus a limit on conversations kept in memory and a real answer when a run
    reaches its step limit."""

    def __init__(self, graph, max_threads: int = 200):
        self._graph = graph
        self._max_threads = max_threads
        self._threads = OrderedDict()
        self._threads_lock = threading.Lock()

    def get_state(self, config):
        return self._graph.get_state(config)

    def _remember(self, config) -> None:
        """Keeps only the most recently used conversations. chat_routes.py reloads an older one
        from MongoDB if its user comes back."""
        thread_id = config["configurable"]["thread_id"]
        with self._threads_lock:
            self._threads[thread_id] = None
            self._threads.move_to_end(thread_id)
            stale = [self._threads.popitem(last=False)[0]
                     for _ in range(len(self._threads) - self._max_threads)]
        for old in stale:
            self._graph.checkpointer.delete_thread(old)

    def invoke(self, input: dict, config: dict) -> dict:
        config = {"recursion_limit": GRAPH_RECURSION_LIMIT, **config}
        self._remember(config)
        try:
            return self._graph.invoke(input, config=config)
        except GraphRecursionError as e:
            return self._answer_anyway(config, e)

    def stream(self, input: dict, config: dict) -> Iterator[dict]:
        """Runs one turn, yielding what happens:

        {"type": "status", "text"}       a new step has started
        {"type": "token", "id", "text"}  more of an answer; a new id means it started again
        {"type": "state", "state"}       the final state, once, last
        """
        config = {"recursion_limit": GRAPH_RECURSION_LIMIT, **config}
        self._remember(config)
        scoped = bool(input.get("source_filename"))
        try:
            for mode, data in self._graph.stream(input, config=config, stream_mode=["updates", "messages"]):
                if mode == "updates":
                    for node, update in data.items():
                        if text := _status_after(node, update, scoped):
                            yield {"type": "status", "text": text}
                    continue
                message, metadata = data
                writing = metadata.get("langgraph_node") in ("generate", "force_answer")
                if writing and isinstance(message, AIMessageChunk) and (text := _message_text(message)):
                    yield {"type": "token", "id": message.id, "text": text}
            state = self._graph.get_state(config).values
        except GraphRecursionError as e:
            state = self._answer_anyway(config, e)
        yield {"type": "state", "state": state}

    def _answer_anyway(self, config: dict, error: Exception) -> dict:
        """The tool limit should make this unreachable, but a cycle in a graph deserves a second
        guard: without it the user gets an error page instead of an answer."""
        logger.error(f"The graph reached its step limit of {GRAPH_RECURSION_LIMIT}: {error}")
        values = self._graph.get_state(config).values or {}
        messages = list(values.get("messages", []))
        answer = _answer_from_findings(
            messages, _latest_question(messages), values.get("context") or "", reason="the step limit"
        )
        return {**values, "messages": sendable_history(messages) + [AIMessage(content=answer)]}


app = AgentApp(graph)
