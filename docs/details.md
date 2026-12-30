# Finvisor details

Configuration, troubleshooting, the retrieval pipeline and design notes. Start with the [README](../README.md).

## Environment variables

Create a `.env` file in the `backend/` directory (or copy `.env.example`) and set:

See `backend/.env.example` for the full annotated list. The essentials:

| Variable | Required | Description |
|---|---|---|
| `GRADER_PROVIDERS` | Optional | Comma-separated provider chain for relevance grading. Default if unset: `openai,groq` |
| `SYNTHESIS_PROVIDERS` | Optional | Comma-separated provider chain for final answer generation. Default if unset: `openai,gemini` |
| `VISION_PROVIDERS` | Optional | Comma-separated provider chain for multimodal page analysis. Default if unset: `openai,gemini` |
| `OPENAI_API_KEY` | Yes, for OpenAI in any chain | From [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |
| `OPENAI_GRADER_MODEL` / `OPENAI_SYNTHESIS_MODEL` / `OPENAI_VISION_MODEL` | Optional | Per-role model ids. Defaults `gpt-4.1-mini` / `gpt-4.1` / `gpt-4.1`. Set `OPENAI_MODEL` alone to use one model everywhere |
| `OPENAI_BASE_URL` | Optional | Azure OpenAI or any OpenAI-compatible gateway |
| `GOOGLE_API_KEY` | Yes, for Gemini in any chain | Free key from [Google AI Studio](https://aistudio.google.com/apikey) |
| `GEMINI_MODEL` / `GEMINI_VISION_MODEL` | Optional | Default: `gemini-flash-latest` (auto-updating alias) |
| `ANTHROPIC_API_KEY` | Yes, for Claude in any chain | From [console.anthropic.com](https://console.anthropic.com) |
| `GROQ_API_KEY` | Yes, for Groq in any chain | From [console.groq.com](https://console.groq.com/) |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` / `OLLAMA_VISION_MODEL` | Yes, for Ollama in any chain | Defaults `http://localhost:11434`, `llama3.2`, `llava`. The model must actually be pulled (`ollama list`) — a configured-but-unpulled model is reported by `/health` as unusable |
| `TAVILY_API_KEY` | Yes | Live web search key from [Tavily](https://tavily.com/) |
| `MONGODB_URI` | Yes | `mongodb://localhost:27017` for local dev, or an Atlas `mongodb+srv://...` connection string |
| `MONGODB_DB_NAME` | Optional | Defaults to `finvisor` |
| `REDIS_URL` | Optional | `redis://localhost:6379` for local dev caching |
| `JWT_SECRET_KEY` | Yes, when deployed | Private key for signing logins. If it is blank, a random key is used and everyone has to sign in again after a restart |
| `JWT_EXPIRY_MINUTES` | Optional | JWT token lifetime. Default: `1440` (24 hours) |
| `CORS_ORIGINS` | Optional | Comma-separated browser origins allowed to call the API. Default: `http://localhost:5173,http://127.0.0.1:5173`. Set this when deploying, or the browser blocks the deployed frontend |
| `CHROMA_DB_DIR` | Optional | Vector-store location. Defaults to `backend/chroma_db`, resolved relative to the source file rather than the working directory |
| `MAX_UPLOAD_MB` | Optional | Upload size cap. Default `25` |
| `CHAT_TIMEOUT_SECONDS` | Optional | Per-request ceiling on `/chat`. Default `180`; expiry returns 504 |
| `LLM_TIMEOUT_SECONDS` | Optional | How long to wait for one model provider before trying the next. Default `45` |
| `GROQ_MAX_REQUEST_CHARS` | Optional | Retrieved text is shortened to keep a Groq request under this size, because Groq's free plan rejects more than 8,000 tokens. Default `18000`; raise it on a paid plan |
| `CHAT_PER_MINUTE` / `UPLOADS_PER_HOUR` | Optional | Limits per user. Defaults `15` / `30` |
| `AGENT_MAX_HISTORY_TURNS` | Optional | Earlier turns sent to the model with each question. Default `6` |
| `LOG_LEVEL` | Optional | Default `INFO` |


## Troubleshooting

**Start here: `curl http://localhost:8000/health`.** It reports MongoDB, ChromaDB and whether every model role has a working provider, without loading a model or calling a hosted API. `/health/providers` says which provider each role uses and why any others were skipped; it needs a login.

| Symptom | Cause |
|---|---|
| Every document question answers "I don't know" | The vector store is empty. Check `GET /documents`. Note the store is anchored to `backend/chroma_db` regardless of where you launch `uvicorn` from |
| `ImportError` on startup mentioning a LangChain module | A dependency resolved to an incompatible major version. Install the known-good set: `pip install -r requirements.lock.txt` |
| `npm run dev` fails with "Cannot find native binding" or `Permission denied` | `node_modules` was copied between operating systems. Delete it and run `npm install` on this machine |
| Requests take ~40s and logs show `RESOURCE_EXHAUSTED` / `429` | Free-tier quota exhausted; the chain is falling through to a slower provider. This is working as designed — add another provider or wait for the quota window |
| Answers stop citing sources, or a provider "isn't being used" | Open `/health/providers` with a signed-in user's token |
| "I couldn't reach any AI provider" | Every provider failed three rounds in a row. Usually the internet connection is dropping; the log says which error each provider gave |
| Uploads fail but chat works | MongoDB is unreachable. Ingestion still succeeds (chunks are searchable) but the PDF archive and metadata row are skipped, and the response says so |


## How retrieval works

When you upload a financial document (a 10-K, an earnings call transcript, a PDF filing), it goes through a 5-stage ingestion and retrieval pipeline before any question can be answered from it.

### Stage 1 — Structural Chunking (Parent Split)
Raw text is first split at a **semantic level** using `MarkdownHeaderTextSplitter`. It scans for document headers (`#`, `##`, `###`) to identify natural section boundaries like `Company`, `Fiscal_Quarter`, and `Section`. This is a two-phase design borrowed from the "Parent-Child" chunking pattern:
- **Why not just split by character count?** Blind character splits sever mid-sentence or mid-table, producing chunks that are individually meaningless. Splitting at section headers means every chunk inherits structural context — the retriever knows a chunk came from *"Apple → Q1 2024 → Financial Results"*, not just from somewhere in a 50-page document.
- **PDF handling:** PDFs have no Markdown headers, so they are pre-processed into pseudo-Markdown first (`### Page N`), giving the splitter an honest page-level boundary to work with.

### Stage 2 — Fine-Grained Chunking (Child Split)
The structural blocks from Stage 1 are often too large for the embedding model's strict **512-token context window**. A second pass using `RecursiveCharacterTextSplitter` with a **1200-character limit and 120-character overlap** further subdivides them. The hierarchical separator order (`\n\n` → `\n` → `.` → ` `) ensures sentence boundaries are always preferred over mid-word breaks. Each final chunk inherits the section header metadata from Stage 1.
- **Titles in every passage:** each chunk starts with the headings it sits under (`NVIDIA Q1 2026 Earnings Report > Guidance`), so a passage that never names its company can still be found by a question that does.

### Stage 3 — Embedding & Storage
Each chunk is converted into a vector (a 384-dimensional numerical representation of its meaning) using **`bge-small-en-v1.5`** (8-bit ONNX, see `search_models.py`) — a compact but highly accurate bi-encoder from Beijing Academy of AI, specifically designed and fine-tuned for retrieval tasks. The vectors, text, and metadata are written into a persistent **ChromaDB** collection.
- **Re-ingestion is idempotent:** uploading the same file twice replaces your earlier version once the new one is stored, so the vector store never drifts out of sync with the MongoDB metadata layer.
- **One singleton, no SQLite locks:** ingestion reuses the same live `retriever.py` instance the API uses for queries, preventing the double-connection SQLite locking bug that would otherwise occur.

### Stage 4 — Search by meaning and by words
When a question arrives, two searches run side by side:

1. **By meaning.** The question is embedded with the same `bge-small-en-v1.5` model and ChromaDB returns the 10 closest passages. **`ms-marco-MiniLM-L-6-v2`**, a cross-encoder that reads the question and a passage together, then ranks those 10 and keeps the best 6. It is more accurate than comparing vectors but too slow to run over every passage.
2. **By words.** BM25 (`word_search.py`) scores every passage the user can read, with rare words counting most. Its 2 best matches are added without reranking, because the reranker marks down a long passage that answers in one sentence.

### Stage 5 — Answering, and searching again
The passages go to the answering model, which is told to answer only from them and to cite each one. That is not enough for a full annual report. Asked for the largest liability in American Express's 2022 10-K, an earlier version named long-term debt, because the balance sheet was not among its passages. So the model also has a `search_documents` tool:

- It writes a new query in the words a report would use, such as "consolidated balance sheets total liabilities".
- It gets up to 3 whole pages back instead of fragments, so tables arrive complete.
- If an answer says something is missing after only one search, the graph discards it and searches again with a query reworded by the cheaper model.

The reply is then checked: a citation to a file that was never retrieved is shown as unverified.

> **Why both kinds of search?** Meaning finds *"net sales increased 11%"* for the question *"did revenue grow?"*, although they share no words. Words find the one passage that names a plant, a person or an amount when hundreds of others mean nearly the same thing.


## Architecture notes

This project has evolved from its original single-provider, local-disk design into a more resilient, production-oriented, multi-model architecture. A few notable engineering decisions along the way:

- **Task-based model routing over one-size-fits-all**: the grader (simple binary classification, runs on every query) and the synthesizer (the actual advisory answer, where reasoning quality matters) are routed to independently configurable provider chains, rather than sharing one model and one quota pool.
- **Automatic fallback over manual intervention**: each role's provider chain is tried in order on any error -- rate limit, quota, auth, overload -- so a single provider's quota exhaustion degrades gracefully to the next provider instead of crashing the request or hanging through that provider's own retry backoff.
- **Provider abstraction over hardcoding**: rather than swap Groq for Gemini directly in the agent graph, `llm_config.py` exposes `get_llm_for_role(role)` and `invoke_vision_with_fallback(...)`, so the LangGraph nodes never reference a specific provider's client directly.
- **MongoDB consolidation**: file storage (GridFS) and structured metadata/feedback (collections) were unified onto a single database technology and a single shared connection (`mongo_client.py`), rather than running MongoDB alongside a separate SQL database for metadata.
- **Retry-with-backoff on the database connection**: since MongoDB Atlas is reached over the public internet, a transient DNS or TLS hiccup on a restrictive network could previously crash the entire app at startup. The connection layer now retries a few times with a short delay before giving up.
- **Never substitute web search for a scoped document**: if a user explicitly selects a document to ask about, the agent no longer falls back to a generic web search when the local-relevance grader is uncertain -- it answers from the document's own retrieved content (or honestly says it doesn't know), rather than risking an answer built from unrelated internet articles.
- **Everything chart/PDF-related lives in memory until it's in MongoDB**: no intermediate local file is ever written, which avoids both an ephemeral-filesystem data-loss risk in production and spurious dev-server reloads locally.
- **Thread safety**: All API endpoints run on background threadpools to avoid blocking the main event loop during long LangGraph/LLM inferences, and Matplotlib chart generation uses the object-oriented API (`Figure()`, not `pyplot`) to eliminate global state clashing.
- **API Rate Limit Protection**: `yfinance` is cached via Redis. If multiple users ask for the same stock's fundamentals within a short window, the data is served from Redis in milliseconds.
