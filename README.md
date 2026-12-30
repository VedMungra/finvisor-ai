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
  Files uploaded before documents had owners are hidden from everyone; upload them again to use them.
- **Answers live:** you see each step and the text as it is written, and Cancel stops the work.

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
    P -- no --> R[Search by meaning and by words,<br/>then rerank]
    R --> C{Relevant?}
    C -- "yes, or a document<br/>is selected" --> G
    C -- no --> W[Web search] --> G
    G -- needs a tool --> T[Search again, market data,<br/>charts, page vision, calculator]
    T --> G
    G --> A[Answer with sources]
```

- **LangGraph** runs the steps. Tool calls can loop at most five times, then the agent must answer
  from what it has.
- **Search works by meaning and by words.** `bge-small-en-v1.5` embeddings in ChromaDB make a
  shortlist that a cross-encoder ranks, and the closest word matches (BM25) are added to it.
- **It doesn't give up after one search.** The model can search again and read whole pages. An answer
  that says something is missing after a single search is replaced by another search.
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

On Windows with Python, Node.js and MongoDB installed, `run-windows.bat` does everything below and
uses port 8002 for the backend.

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

These are small tests, not a production benchmark.

### Search
24 questions over the 10 sample reports. A question passes only if the retrieved text contains the
fact that answers it; finding the right document but the wrong passage is a miss.

| | Right passage in top 3 | Right passage first |
|---|---|---|
| Plain passages | 19 of 24 | 14 of 24 |
| With each passage's document and section titles added | **24 of 24** | **20 of 24** |

Most misses came from passages that never named their company: a paragraph under "NVIDIA >
Guidance" doesn't say NVIDIA. The reports are short; full annual reports are covered below.
Log: `backend/evaluate_retrieval.out`.

**Long PDFs.** Full annual reports are much harder than the samples: on 51 questions from
[FinanceBench](https://github.com/patronus-ai/financebench) over 12 real 10-Ks, the first search finds
the exact evidence page for fewer than half. Three things make up for it. A word search (BM25,
`backend/word_search.py`) runs beside the vector search. The assistant can search again in a report's
own terms and read whole pages, so tables arrive complete. And if an answer says something is missing
after a single search, it is replaced by another search.

On American Express's 260-page 2022 10-K, 12 of 13 questions checked by hand were answered correctly
on 31 December 2026, up from 6 of the first 10 before these changes. The same questions were used to
find the problems, so this shows that they are fixed, not how often other answers are right.

Summaries of long reports are read in at most 12 parts, and say so if a part couldn't be read in time.
Scanned PDFs without text are refused.

### Answers
10 questions run through the whole agent with `gpt-4.1` on 31 December 2026: 10 passed. Six need the
right number and a citation, three ask for something the report doesn't say, and one asks for
investment advice. This is a smoke test: ten passes show that nothing is obviously broken, not how
often answers are right. It was run just before the changes for long PDFs. Log:
`backend/evaluate_answers.out`.

### Memory
Running the two search models with ONNX Runtime at 8 bits instead of PyTorch finds the same
passages. The whole server peaks at about 455 MB while indexing a 1,200-passage report and
answering questions, which fits a 512 MB host.

### Latency
Measured on an early version that used Groq models since retired, and not repeated since.
Each figure is the full round trip for one question. Ten questions were sent to each pathway, and
Groq's free-tier limits cut the run short.

| Pathway | Completed | Average | Median | P95 |
| --- | --- | --- | --- | --- |
| Document questions | 10 of 10 | 6.0 s | 5.6 s | 12.2 s |
| Market data | 3 of 10 | 37.9 s | 28.2 s | 57.7 s |

Web search has no figures, because every run hit the limit. Log: `backend/benchmark_latency.out`.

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

FastAPI, LangGraph, LangChain, ChromaDB, ONNX Runtime, MongoDB, Redis, yfinance, Tavily,
PyMuPDF, React, Vite and Docker.

## Next steps

- Add full-length annual reports and many more questions to both evaluations, with questions kept
  aside that are never used for tuning.
- Measure latency again.
- A summary view of user feedback by document.
