# Finvisor AI

A financial research assistant that picks the right source for each question: your uploaded
report, live market data, a table or chart on a PDF page, or the web.

![Finvisor home screen with the upload panel, chat contexts and starter questions](docs/screenshots/home.png)

## What it does

- **Answers questions about uploaded reports** (PDF, Markdown or text). Each answer lists the passages
  it cites, with page numbers for PDFs, and flags any source it was never given.
- **Reads tables and charts** by sending the page image to a vision model, because text extraction
  often scrambles them.
- **Uses live market data** for prices, fundamentals, stock comparisons, charts and a discounted
  cash flow range, each in its own currency.
- **Searches the web** for recent news, but never when you have selected a document. It says it
  does not know rather than mixing in unrelated pages.
- **Keeps accounts separate:** each user has their own login, documents, watchlist and chat history.
  The sample reports are shared and read-only.

It is a research tool and does not give investment advice.

| Summary of an uploaded report | Six-month stock chart |
| --- | --- |
| ![Summary of a Tesla report with sources in the text](docs/screenshots/document-summary.png) | ![Line chart of Tesla's closing price over six months](docs/screenshots/stock-chart.png) |

Screenshots are from an earlier version, before accounts were added.

## How it works

```mermaid
graph TD
    Q[Question] --> P{Clearly about<br/>market data?}
    P -- yes --> G[Generate]
    P -- no --> R[Search documents<br/>and rerank]
    R --> C{Relevant?}
    C -- "yes, or a document<br/>is selected" --> G
    C -- no --> W[Web search] --> G
    G -- needs a tool --> T[Market data, charts,<br/>page vision, calculator]
    T --> G
    G --> A[Answer with sources]
```

- **LangGraph** runs the steps. Tool calls can loop at most five times, then the agent must answer
  from what it has.
- **Retrieval has two stages.** `bge-small-en-v1.5` embeddings in ChromaDB make a shortlist, then a
  cross-encoder ranks it.
- **Each job has its own list of model providers.** Grading, answering and vision each try the next
  provider when one fails.
- **Files live in the database.** Original PDFs and charts are stored in MongoDB GridFS, and Redis
  caches market data.

More in [docs/details.md](docs/details.md).

## Run it

You need Docker, an [OpenAI API key](https://platform.openai.com/api-keys) and a
[Tavily API key](https://tavily.com/).

```bash
git clone https://github.com/VedMungra/finvisor-ai.git
cd finvisor-ai
cp backend/.env.example backend/.env   # add OPENAI_API_KEY and TAVILY_API_KEY
docker compose up --build
```

Open the app at http://localhost:5173 and the API docs at http://localhost:8000/docs.

To use Gemini, Claude, Groq or a local Ollama model instead, change `GRADER_PROVIDERS`,
`SYNTHESIS_PROVIDERS` and `VISION_PROVIDERS` in `backend/.env` and add that provider's key.

<details>
<summary>Run without Docker</summary>

You need Python 3.11, Node.js 18 or later, and MongoDB. Redis is optional.

```bash
cd backend
python -m venv venv
source venv/bin/activate               # Windows: venv\Scripts\activate
pip install -r requirements.lock.txt
cp .env.example .env                   # add your keys
python ingest.py                       # load the sample reports in data/
python -m uvicorn api:app --port 8000 --reload
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev                            # http://localhost:5173
```

</details>

If something is wrong, open http://localhost:8000/health first. It shows which database and model
provider is failing. See also [Troubleshooting](docs/details.md#troubleshooting).

## Measurements

These are small smoke tests, not a production benchmark. Every figure below comes from a log saved in `backend/`, measured on the original Groq/local-disk architecture. They have not been rerun since the provider and storage changes.

### Test data
* **Dataset**: 4 earnings reports (Apple, Tesla and two sample files), split into 20 chunks. The `data/` folder has since grown to 10 documents.
* **Vector Store**: Local ChromaDB instance with embeddings generated using the `BAAI/bge-small-en-v1.5` model.
* **Log**: `backend/db_stats.out`

### Retrieval
* **Method**: 15 question/expected-source pairs covering 3 of the 4 documents.
* **Result**: The expected document ranked first for 15 of 15 questions.
* **Limits**: Most questions name the company or product, so this is an easy test. It checks that the right *document* came back, not the right passage, and it includes no unanswerable questions. It says nothing about answer quality. The script has since been replaced by a stricter one (see [Tests](#tests)), which has not been run yet.
* **Log**: `backend/evaluate_retrieval.out`

### Latency
Full round trip for one question: LangGraph routing, tool execution and LLM synthesis. Ten questions were sent to each pathway, and Groq's free-tier limits cut the run short.

| Pathway | Completed | Average | Median | P95 |
|

## Tests

```bash
cd backend && pip install -r requirements.lock.txt -r requirements-dev.txt && python -m pytest tests
cd frontend && npm ci && npm test
```

The backend tests run the real API, agent and vector store with fake models and an in-memory
database, so they need no keys.

Two evaluations use the real models and the sample reports:

```bash
python evaluate_retrieval.py   # 24 questions: is the passage with the answer retrieved?
python evaluate_answers.py     # 10 questions: right numbers, admits gaps, gives no advice (needs API keys)
```

The sample reports in `data/` use illustrative figures, not the companies' reported results.

## Built with

FastAPI, LangGraph, LangChain, ChromaDB, sentence-transformers, MongoDB, Redis, yfinance, Tavily,
PyMuPDF, React, Vite and Docker.

## Next steps

- Run the two evaluations above on the current version and publish the results.
- Stream answers as they are written.
- Replace PyTorch with ONNX models so the backend fits in a small server.
- A summary view of user feedback by document.
