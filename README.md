# 📈 Finvisor AI: Agentic Wealth Management Platform

![React](https://img.shields.io/badge/Frontend-React_Vite-61DAFB?style=flat&logo=react&logoColor=black)
![Python](https://img.shields.io/badge/Backend-Python_3.10+-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_Routing-1C3C3C?style=flat)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-blue?style=flat)
![Gemini](https://img.shields.io/badge/Gemini-Flash-8E75B2?style=flat&logo=googlegemini&logoColor=white)
![Claude](https://img.shields.io/badge/Claude-Vision_%26_Text-D97757?style=flat)
![MongoDB](https://img.shields.io/badge/MongoDB-GridFS_%2B_Collections-47A248?style=flat&logo=mongodb&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat&logo=docker&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-Live_Market_Data-green?style=flat)
![Tavily](https://img.shields.io/badge/Tavily-Live_Web_Search-blueviolet?style=flat)
![Redis](https://img.shields.io/badge/Redis-Caching-DC382D?style=flat&logo=redis&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local_Models-black?style=flat)

An enterprise-grade, dual-architecture AI system designed to streamline financial analysis and provide context-aware insights via **Retrieval-Augmented Generation (RAG)** and **Autonomous Tool Use**. Finvisor AI intelligently fuses quantitative live-market data pulling with a qualitative LLM brain, allowing investors and analysts to centralize their research workflow into a single, highly aesthetic interface.

The app integrates a fully dynamic **React/Vite** dashboard, a local **ChromaDB Vector Store** for parsing massive earnings reports, a **MongoDB**-backed persistence layer for files and metadata, and a central **LangGraph Orchestrator** that dynamically routes natural language queries between live data generation, semantic text retrieval, and direct visual document inspection.

---

## 🚀 Key Technical Highlights

### 1. The Quantitative Engine (Live Data & Charts)
*   **The Feature:** Autonomously executes Python scripts leveraging `yfinance` to fetch live historical stock data, combined with `matplotlib` for real-time visualization generation.
*   **The Impact:** Bypasses static LLM knowledge cutoffs. When queried about recent performance, the agent fetches true daily closing prices, plots an analytical chart **entirely in memory**, and streams it back into the chat as a base64-encoded image -- no chart file ever touches local disk.
*   **Storage:** Charts are persisted in **MongoDB GridFS** rather than the local filesystem, so they survive a redeploy and don't trigger spurious file-watcher reloads during development.

### 2. The Research Engine (Tavily Live Search)
*   **The Feature:** Integrated with the Tavily Search API, optimized specifically for LLMs and AI agents, to perform live web queries -- including Tavily's own AI-synthesized answer, prioritized over raw scraped snippets, with empty/junk results filtered out before reaching the model.
*   **The Impact:** Gives the agent the ability to look up breaking macroeconomic news, CEO statements, or sector trends that haven't been captured in historical data or the uploaded documents.
*   **Scoped-document safety:** Web search is **never** used as a fallback when a question is scoped to a specific uploaded document -- if the user has selected a PDF to ask about, the agent answers strictly from that document (or honestly says it doesn't know) rather than silently substituting unrelated internet content.

### 3. The Text Brain (Qualitative RAG)
*   **The Feature:** Ingests raw, unstructured financial data (like 10-K Markdown reports and PDF earnings calls), segments them via recursive semantic chunking, and compiles mathematical matrices.
*   **The Impact:** Stores vectorized chunks in a persistent local **ChromaDB** index with a two-stage retriever (semantic search + cross-encoder reranking), allowing the agent to instantly retrieve highly specific, proprietary facts regarding risk analysis, management sentiment, and forward-looking guidance without hallucination.

### 4. The Vision Engine (Multimodal Document Understanding) -- *New*
*   **The Feature:** A dedicated `analyze_document_visually` tool that renders a specific PDF page to an image (via PyMuPDF, no system dependencies) and sends it to a vision-capable model (Gemini or Claude).
*   **The Impact:** Text extraction alone mangles tables and charts embedded in financial PDFs -- a segment-revenue table or a bar chart of quarterly guidance often comes out as scrambled or missing text. This tool lets the agent *look at* the page the way a human analyst would, reading exact figures directly off tables and charts that the text-retrieval pathway can't represent faithfully.

### 5. The Orchestrator (LangGraph Semantic Router)
*   **The Feature:** Acts as the Central Nervous System of the application, now with four pathways instead of three.
*   **The Impact:** It classifies natural language intent and dynamically routes traffic:
    *   *"Plot the 6-month performance of Apple"* -> quantitative `yfinance` tool
    *   *"What were the key risks mentioned in the Q1 report?"* -> RAG vector search
    *   *"What does the table on page 12 show?"* -> vision tool, direct page inspection
    *   *"What's the latest Fed rate decision?"* (no document scoped) -> live web search
*   The orchestrator flawlessly decides *when* and *how* to use each tool, and never confuses a document-scoped question with a general one.

### 6. Multi-Model Task-Based Routing with Automatic Fallback -- *New*
*   **The Feature:** Each task in the pipeline is assigned to a *role* -- `grader` (simple relevance classification, runs on every query), `synthesis` (the actual financial-advisor answer generation), and `vision` (multimodal page analysis) -- and each role has its own ordered provider chain (`GRADER_PROVIDERS`, `SYNTHESIS_PROVIDERS`, `VISION_PROVIDERS`). If a provider errors for any reason (rate limit, quota exhaustion, auth failure, overload), the next provider in that role's chain is tried automatically -- no crash, no hanging through a provider's own retry backoff.
*   **The Impact:** Task-appropriate routing means a cheap, fast model (Groq by default) handles the high-frequency simple classification step, while a stronger model (Gemini, falling back to Claude) is reserved for the task where reasoning quality genuinely matters. Automatic fallback directly addresses a real failure mode this project hit: three vision calls in quick succession exhausted Gemini's free-tier per-minute quota mid-session; with the fallback chain, that third call now goes straight to Claude instead of retrying the same rate-limited provider for the better part of a minute.

### 7. Persistent, Zero-Disk-Dependency Storage (MongoDB) -- *New*
*   **The Feature:** Original uploaded PDFs and generated charts live in **MongoDB GridFS**; document metadata (filename, chunk count, upload time) and user feedback (thumbs up/down + comments) live in dedicated **MongoDB collections** -- one database, one connection, shared across the whole app via a single retry-with-backoff connection module.
*   **The Impact:** Nothing the app needs to function is written to local disk. This means uploads and charts survive a Render redeploy or running more than one backend instance -- problems the original local-filesystem-based version would have hit in any real production deployment.

### 8. Feedback Loop -- *New*
*   **The Feature:** A `POST /feedback` endpoint records a thumbs up/down (plus optional comment) on any answer, tied to the thread and source document.
*   **The Impact:** The first building block for systematically improving retrieval quality over time -- reviewing a stream of (question, answer, rating) rows surfaces which documents or query types consistently get poor ratings, rather than relying on anecdotal impressions.

### 9. Premium "Dark Obsidian" UI/UX
*   **The Feature:** A custom-built React frontend completely discarding generic styling in favor of state-of-the-art web aesthetics.
*   **The Impact:** Implements heavy CSS glassmorphism, dynamic ambient animated backgrounds, physics-based message staggering, and intelligent interactive prompt chips to provide an incredibly premium, wealthy user experience.

### 10. Containerized Deployment -- *New*
*   **The Feature:** `Dockerfile`s for both backend (Python slim image) and frontend (multi-stage Node build served via nginx), wired together with `docker-compose.yml` alongside a local MongoDB container for full dev/prod parity.
*   **The Impact:** `docker compose up --build` brings up the entire stack -- frontend, backend, and database -- with zero manual setup, in addition to the existing Render deployment path.

### 11. User Authentication & Profiles -- *New*
*   **The Feature:** JWT-based multi-user authentication (register/login), per-user investment portfolios (ticker watchlists persisted in MongoDB), and persistent chat histories that survive page refreshes and browser restarts.
*   **The Impact:** Transforms Finvisor from a single-user tool into a multi-user platform where each user has isolated data -- their own portfolio, their own chat histories, their own feedback trail. The auth system uses bcrypt password hashing and HS256 JWT tokens, with a premium glassmorphism login/register UI matching the existing Dark Obsidian aesthetic.

---

## 📊 System Benchmarks & Performance Metrics

These are small smoke tests, not a production benchmark. Every figure below comes from a log saved in `backend/`, measured on the original Groq/local-disk architecture. They have not been rerun since the provider and storage changes.

### 1. Vector Database at Test Time
* **Dataset**: 4 earnings reports (Apple, Tesla and two sample files), split into 20 chunks. The `data/` folder has since grown to 10 documents.
* **Vector Store**: Local ChromaDB instance with embeddings generated using the `BAAI/bge-small-en-v1.5` model.
* **Log**: `backend/db_stats.out`

### 2. Retrieval Smoke Test
* **Method**: 15 question/expected-source pairs covering 3 of the 4 documents.
* **Result**: The expected document ranked first for 15 of 15 questions.
* **Limits**: Most questions name the company or product, so this is an easy test. It checks that the right *document* came back, not the right passage, and it includes no unanswerable questions. It says nothing about answer quality.
* **Log**: `backend/evaluate_retrieval.out`

### 3. End-to-End Latency
Full round trip for one question: LangGraph routing, tool execution and LLM synthesis. Ten questions were sent to each pathway, and Groq's free-tier limits cut the run short.

| Pathway | Completed | Average | Median | P95 |
|---|---|---|---|---|
| RAG (vector search) | 10 of 10 | 6.0s | 5.6s | 12.2s |
| Market data (yfinance) | 3 of 10 | 37.9s | 28.2s | 57.7s |
| Web search (Tavily) | 0 of 10 | not measured | not measured | not measured |

With this few samples, treat the P95 values as rough. **Log**: `backend/benchmark_latency.out`

### 4. What a Proper Evaluation Needs
Passage-level labels, questions that do not name the company, unanswerable questions, and a fresh latency run on the current providers.

---

## 🛠️ System Architecture

```mermaid
graph TD
    A[React/Vite Frontend] -->|NL Query + Uploaded Doc| B[FastAPI Backend]
    B -->|Initialize| C[LangGraph Orchestrator]

    C -->|Classify Intent| D{Semantic Router}

    D -->|Quantitative Query| E[yfinance / Matplotlib Tool]
    D -->|Qualitative Query - Scoped Doc| F[ChromaDB Vector Search]
    D -->|Table / Chart on a Page| I[Vision Tool - Gemini/Claude]
    D -->|General Query - No Doc Scoped| H[Tavily Web Search Tool]

    E -->|Chart PNG - in memory| M[(MongoDB GridFS)]
    F -->|Proprietary Earnings Facts| G[Gemini / Claude / Groq Synthesis]
    I -->|Rendered Page Image| M
    I -->|Table/Chart Analysis| G
    H -->|Macroeconomic Sentiment| G

    M -->|Original PDFs + Charts| B
    N[(MongoDB Collections)] -.Document Metadata + Feedback.- B

    G -->|Stream Final Response| A
```

---

## 🔍 How the RAG Pipeline Works

When you upload a financial document (a 10-K, an earnings call transcript, a PDF filing), it goes through a 5-stage ingestion and retrieval pipeline before any question can be answered from it.

### Stage 1 — Structural Chunking (Parent Split)
Raw text is first split at a **semantic level** using `MarkdownHeaderTextSplitter`. It scans for document headers (`#`, `##`, `###`) to identify natural section boundaries like `Company`, `Fiscal_Quarter`, and `Section`. This is a two-phase design borrowed from the "Parent-Child" chunking pattern:
- **Why not just split by character count?** Blind character splits sever mid-sentence or mid-table, producing chunks that are individually meaningless. Splitting at section headers means every chunk inherits structural context — the retriever knows a chunk came from *"Apple → Q1 2024 → Financial Results"*, not just from somewhere in a 50-page document.
- **PDF handling:** PDFs have no Markdown headers, so they are pre-processed into pseudo-Markdown first (`### Page N`), giving the splitter an honest page-level boundary to work with.

### Stage 2 — Fine-Grained Chunking (Child Split)
The structural blocks from Stage 1 are often too large for the embedding model's strict **512-token context window**. A second pass using `RecursiveCharacterTextSplitter` with a **1200-character limit and 120-character overlap** further subdivides them. The hierarchical separator order (`\n\n` → `\n` → `.` → ` `) ensures sentence boundaries are always preferred over mid-word breaks. Each final chunk inherits the section header metadata from Stage 1.

### Stage 3 — Embedding & Storage
Each chunk is converted into a vector (a 384-dimensional numerical representation of its meaning) using **`BAAI/bge-small-en-v1.5`** — a compact but highly accurate bi-encoder from Beijing Academy of AI, specifically designed and fine-tuned for retrieval tasks. The vectors, text, and metadata are written into a persistent **ChromaDB** collection.
- **Re-ingestion is idempotent:** uploading the same file twice deletes its previous chunks first, so the vector store never drifts out of sync with the MongoDB metadata layer.
- **One singleton, no SQLite locks:** ingestion reuses the same live `retriever.py` instance the API uses for queries, preventing the double-connection SQLite locking bug that would otherwise occur.

### Stage 4 — Two-Stage Retrieval (Semantic Search + Reranking)
When a question arrives, retrieval runs in two stages:

1. **Stage 1 — Bi-Encoder (fast, approximate):** The question is embedded with the same `bge-small-en-v1.5` model and ChromaDB returns the top candidates via cosine similarity. This is fast because it's a single matrix multiplication over pre-computed vectors.
2. **Stage 2 — Cross-Encoder Reranker (slow, precise):** The top candidates are re-scored by **`cross-encoder/ms-marco-MiniLM-L-6-v2`**, a model that jointly encodes the question *and each passage together* to produce a much more accurate relevance score. The results are re-sorted by this score. Cross-encoders are far more accurate than bi-encoders but too slow to run over the whole corpus — this two-stage design gets the precision of a cross-encoder with the speed of a vector search.

### Stage 5 — Grounded Answer Synthesis
The top re-ranked passages are handed to the LLM synthesis model with a strict prompt that instructs it to answer **only** from that context. No passage, no answer — the model is told to say it doesn't know rather than hallucinate. This is what makes answers factual and citation-worthy instead of confidently wrong.

> **Why this matches on meaning, not keywords:** because the query and the passages are encoded into the same vector space, a question phrased as *"did revenue grow?"* will match a passage that says *"net sales increased 11% year-over-year"* — even though none of those words appear in the question. Semantic similarity is computed over meaning, not surface text.

---

## 💻 Tech Stack

### **Backend & AI Engine**
*   **FastAPI**: High-performance asynchronous API server.
*   **LangChain & LangGraph**: Orchestrating autonomous agents, tool execution, and semantic routing.
*   **ChromaDB**: Local vector store for qualitative document context, with two-stage retrieval (semantic search + cross-encoder reranking).
*   **Gemini / Claude / Groq / Ollama**: Swappable primary LLM (`LLM_PROVIDER` env var) -- Gemini Flash by default (free tier), Claude, Groq, and local Ollama as drop-in alternatives.
*   **Gemini / Claude / LLaVA Vision**: Multimodal page-image analysis for tables and charts (`VISION_PROVIDER` env var), fully supporting local LLaVA via Ollama.
*   **MongoDB (GridFS + collections)**: Single persistence layer for original PDF/chart files, document metadata, and user feedback.
*   **Redis**: High-performance caching layer for `yfinance` API calls to prevent rate limiting during heavy quantitative analysis.
*   **yfinance & Matplotlib**: Live market data scraping and thread-safe, in-memory dynamic chart rendering.
*   **Tavily API**: Real-time web search capability for macro and company news, with synthesized-answer prioritization.
*   **pypdf / PyMuPDF**: Text extraction for RAG ingestion (`pypdf`) and high-DPI page-image rendering for the vision tool (`PyMuPDF`).
*   **Docker**: Containerized backend, frontend, MongoDB, and Redis via `docker-compose.yml`.

### **Frontend & UI**
*   **React (Vite)**: Lightning-fast frontend tooling and rendering.
*   **React Markdown**: Parsing and rendering complex LLM responses and tables.
*   **Vanilla CSS**: Custom-built, unopinionated stylesheet featuring advanced glassmorphism and keyframe animations.

---

## 📸 Application Screenshots

<div align="center">
  <img src="Screenshot%202026-07-16%20123236.png" width="48%" alt="Screenshot 1" />
  <img src="Screenshot%202026-07-16%20123249.png" width="48%" alt="Screenshot 2" />
  <img src="Screenshot%202026-07-16%20123306.png" width="48%" alt="Screenshot 3" />
  <img src="Screenshot%202026-07-16%20123353.png" width="48%" alt="Screenshot 4" />
  <img src="Screenshot%202026-07-16%20123422.png" width="48%" alt="Screenshot 5" />
  <img src="Screenshot%202026-07-16%20123442.png" width="48%" alt="Screenshot 6" />
  <img src="Screenshot%202026-07-16%20123455.png" width="48%" alt="Screenshot 7" />
</div>

---

## ⚙️ Configuration & Setup

### Prerequisites
*   Node.js (v18+)
*   Python (3.9+)
*   A free API key from **Google AI Studio** ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)) -- no card required
*   A free API key from **Tavily** ([tavily.com](https://tavily.com/))
*   A free **MongoDB Atlas** M0 cluster ([mongodb.com/cloud/atlas/register](https://www.mongodb.com/cloud/atlas/register)) -- or a local MongoDB via Docker (see below)
*   *(Optional)* An **Anthropic** or **Groq** API key, if you want to swap the LLM provider

### **Option A: Local Deployment**
```bash
# 1. Clone & Setup Environment
git clone https://github.com/VedMungra/finvisor-ai.git
cd finvisor-ai

# 2. Backend Setup
cd backend
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
# source venv/bin/activate
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Fill in GOOGLE_API_KEY, TAVILY_API_KEY, MONGODB_URI (see table below)

# 4. Start Backend Server
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload

# 5. Frontend Setup
# Open a new terminal
cd frontend
npm install
npm run dev
# -> App running at http://localhost:5173
```

### **Option B: Docker Compose (full stack, incl. local MongoDB)**
```bash
git clone https://github.com/VedMungra/finvisor-ai.git
cd finvisor-ai
cp backend/.env.example backend/.env
# Fill in GOOGLE_API_KEY and TAVILY_API_KEY in backend/.env
docker compose up --build
# -> Backend: http://localhost:8000  |  Frontend: http://localhost:5173
```

---

## 🔑 Environment Variables

Create a `.env` file in the `backend/` directory (or copy `.env.example`) and set:

See `backend/.env.example` for the full annotated list. The essentials:

| Variable | Required | Description |
|---|---|---|
| `GRADER_PROVIDERS` | Optional | Comma-separated provider chain for relevance grading. Default: `openai,groq` |
| `SYNTHESIS_PROVIDERS` | Optional | Comma-separated provider chain for final answer generation. Default: `openai,gemini` |
| `VISION_PROVIDERS` | Optional | Comma-separated provider chain for multimodal page analysis. Default: `openai,gemini` |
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
| `JWT_SECRET_KEY` | Optional | Secret for signing JWT auth tokens. Default: `finvisor-dev-secret-change-in-production`. **Must** be changed for production |
| `JWT_EXPIRY_MINUTES` | Optional | JWT token lifetime. Default: `1440` (24 hours) |
| `CORS_ORIGINS` | Optional | Comma-separated browser origins allowed to call the API. Default: `http://localhost:5173,http://127.0.0.1:5173`. Set this when deploying, or the browser blocks the deployed frontend |
| `CHROMA_DB_DIR` | Optional | Vector-store location. Defaults to `backend/chroma_db`, resolved relative to the source file rather than the working directory |
| `MAX_UPLOAD_MB` | Optional | Upload size cap. Default `25` |
| `CHAT_TIMEOUT_SECONDS` | Optional | Per-request ceiling on `/chat`. Default `180`; expiry returns 504 |
| `LOG_LEVEL` | Optional | Default `INFO` |

---

## 🩺 Troubleshooting

**Start here: `curl http://localhost:8000/health`.** It reports MongoDB, ChromaDB and — per role — which model provider is active and why any others were skipped, without loading a model or calling a hosted API. Most "it's broken" cases are a provider silently dropping out of a chain rather than a crash.

| Symptom | Cause |
|---|---|
| Every document question answers "I don't know" | The vector store is empty. Check `GET /documents`. Note the store is anchored to `backend/chroma_db` regardless of where you launch `uvicorn` from |
| `ImportError` on startup mentioning a LangChain module | A dependency resolved to an incompatible major version. Install the known-good set: `pip install -r requirements.lock.txt` |
| `npm run dev` fails with "Cannot find native binding" or `Permission denied` | `node_modules` was copied between operating systems. Delete it and run `npm install` on this machine |
| Requests take ~40s and logs show `RESOURCE_EXHAUSTED` / `429` | Free-tier quota exhausted; the chain is falling through to a slower provider. This is working as designed — add another provider or wait for the quota window |
| Answers stop citing sources, or a provider "isn't being used" | Check the `providers` block in `/health` |
| Uploads fail but chat works | MongoDB is unreachable. Ingestion still succeeds (chunks are searchable) but the PDF archive and metadata row are skipped, and the response says so |

---

## 🧠 Architecture Notes: What Changed and Why

This project has evolved from its original single-provider, local-disk design into a more resilient, production-oriented, multi-model architecture. A few notable engineering decisions along the way:

- **Task-based model routing over one-size-fits-all**: the grader (simple binary classification, runs on every query) and the synthesizer (the actual advisory answer, where reasoning quality matters) are routed to independently configurable provider chains, rather than sharing one model and one quota pool.
- **Automatic fallback over manual intervention**: each role's provider chain is tried in order on any error -- rate limit, quota, auth, overload -- so a single provider's quota exhaustion degrades gracefully to the next provider instead of crashing the request or hanging through that provider's own retry backoff.
- **Provider abstraction over hardcoding**: rather than swap Groq for Gemini directly in the agent graph, `llm_config.py` exposes `get_llm_for_role(role)` and `invoke_vision_with_fallback(...)`, so the LangGraph nodes never reference a specific provider's client directly.
- **MongoDB consolidation**: file storage (GridFS) and structured metadata/feedback (collections) were unified onto a single database technology and a single shared connection (`mongo_client.py`), rather than running MongoDB alongside a separate SQL database for metadata.
- **Retry-with-backoff on the database connection**: since MongoDB Atlas is reached over the public internet, a transient DNS or TLS hiccup on a restrictive network could previously crash the entire app at startup. The connection layer now retries a few times with a short delay before giving up.
- **Never substitute web search for a scoped document**: if a user explicitly selects a document to ask about, the agent no longer falls back to a generic web search when the local-relevance grader is uncertain -- it answers from the document's own retrieved content (or honestly says it doesn't know), rather than risking an answer built from unrelated internet articles.
- **Everything chart/PDF-related lives in memory until it's in MongoDB**: no intermediate local file is ever written, which avoids both an ephemeral-filesystem data-loss risk in production and spurious dev-server reloads locally.
- **True Concurrency & Thread Safety**: All API endpoints run on background threadpools to avoid blocking the main event loop during long LangGraph/LLM inferences, and Matplotlib chart generation uses the object-oriented API (`fig, ax = plt.subplots`) to eliminate global state clashing.
- **API Rate Limit Protection**: `yfinance` is aggressively cached via Redis. If multiple users ask for the same stock's fundamentals within a short window, the data is served from Redis in milliseconds, completely bypassing Yahoo Finance's strict request limits.

---

## 🔮 Future Improvements

*   ~~**User Authentication & Profiles:** Support for multi-user login, saving customized investment portfolios, and persisting individual chat histories.~~ ✅ **Done** — JWT auth, per-user portfolios, persistent chat histories.
*   ~~**Frontend Feedback UI:** Wire up thumbs up/down buttons in the React frontend to the existing `POST /feedback` endpoint.~~ ✅ **Done** — Integrated thumbs up/down buttons to record user feedback.
*   **Feedback Analytics Endpoint:** A `GET /feedback/summary` endpoint aggregating ratings by document/ticker to make the feedback loop visible and actionable, not just recorded.
*   **Automated Testing & CI:** `pytest` coverage for the vision tool's rendering logic and the MongoDB CRUD helpers, plus a GitHub Actions workflow running them on every push.
*   **Extended Data Providers:** Add tools for AlphaVantage or Bloomberg APIs to pull even deeper fundamental financial metrics and options chain data.

---

<sub>Note: the screenshots above and the benchmark figures reflect the project's original Groq/local-storage architecture. Functionality shown remains accurate; the underlying LLM provider and storage layer have since been upgraded as described in this README.</sub>
