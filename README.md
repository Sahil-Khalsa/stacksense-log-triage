# StackSense – AI Log & Error Triage Service 🔍

StackSense is an AI-powered log assistant that helps you debug recurring errors using your **own application logs**.

You can:

- Ingest error logs, stack traces, and console output from different services.
- Tag logs by service / environment / feature.
- Paste a new error and optional context into a clean web UI.
- Get an AI-generated triage:
  - Summary
  - Probable cause
  - Suggested debugging steps
  - Suggested fix
- See which log snippets were used as evidence.

It works as a **FastAPI backend** with a **minimal HTML UI** served from the same app.

---

## ✨ Features

- **Log ingestion API & UI**
  - Send raw logs + metadata (`source_name`, `tags`).
- **Error triage API & UI**
  - Paste failing stack traces / error messages and get a structured debug summary.
- **Vector search over logs**
  - Uses **Chroma** + **OpenAI embeddings** to find similar log chunks.
- **LLM-based reasoning**
  - Uses `ChatOpenAI` from LangChain to reason about likely causes and fixes.
- **Evidence-aware**
  - Returns the matched log snippets and their metadata.

---

## 🧱 Tech Stack

- **Backend:** FastAPI
- **UI:** Static HTML/CSS/JS served via FastAPI (`/` and `/static`)
- **Vector DB:** Chroma
- **LLM orchestration:** LangChain (`langchain-openai`, `langchain-community`, `langchain-core`)
- **Embeddings + chat model:** OpenAI (e.g. `gpt-4o-mini`)
- **Config:** `.env` + `python-dotenv`
- **Server:** Uvicorn (for local dev)

---

## 📁 Project Structure

```text
stacksense/
├── app.py             # Main FastAPI app + RAG + UI mount
├── requirements.txt   # Python dependencies
├── .env               # environment config 
├── .gitignore
├── static/
│   └── index.html     # Web UI for ingesting logs & triaging errors
└── data/
    └── chroma_db/     # Vector store files (created at runtime)
```

You will create your own `.env` from `.env.example` and **never commit it**.

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/stacksense.git
cd stacksense
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```bash
python -m venv .venv
.\.venv\Scripts\Activate
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If you are setting this up manually, `requirements.txt` should include something like:

```text
fastapi
uvicorn
python-dotenv
openai
langchain
langchain-openai
langchain-community
langchain-core
langchain-text-splitters
chromadb
```

---

## 🔐 Environment Variables

Create your local `.env` file from the example:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI key:

```text
OPENAI_API_KEY=sk-xxxxxx_your_real_openai_key_here
```

> Keep `.env` out of git. Your `.gitignore` should already ignore it.

---

## ▶️ Run the App

From the project root, with the virtualenv activated:

```bash
uvicorn app:app --reload
```

By default, the app exposes:

- UI: `http://127.0.0.1:8000/`
- API docs (Swagger): `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

---

## 💻 Using the Web UI

Open:

```text
http://127.0.0.1:8000/
```

### 1. Ingest logs

Left card:

- **Source name** – a logical identifier, e.g.:
  - `payments-service`
  - `auth-api`
  - `etl-pipeline`
- **Tags (optional)** – comma-separated labels, e.g.:
  - `prod, stripe, timeout`
- **Log text** – paste several related log lines / stack traces.

Click **Ingest logs**:
- Logs are cleaned and chunked.
- Chunks are embedded and written to the Chroma DB in `data/chroma_db/`.

### 2. Triage a new error

Right card:

- **Error message / stack trace** – paste the error you are debugging.
- **Extra context (optional)** – environment, recent changes, etc.
- **k** – number of similar log chunks to retrieve (3–10).

Click **Run triage 🔎**:
- The backend runs semantic search over previously ingested logs.
- A prompt is built with the retrieved snippets + your error/context.
- The LLM returns:
  - Summary
  - Probable cause
  - Suggested debugging steps
  - Suggested fix
- The UI also shows **matched log snippets** with:
  - `source`
  - `tags`
  - `chunk_id`
  - truncated `snippet`

---

## 🔌 API Endpoints

You can also use StackSense programmatically, via JSON.

### `GET /health`

Basic sanity check.

**Response:**

```json
{
  "status": "ok",
  "message": "StackSense is running"
}
```

---

### `POST /ingest-log`

Ingest raw logs into the vector store.

**Request body:**

```json
{
  "source_name": "payments-service",
  "log_text": "ERROR: Timeout while calling Stripe API at /v1/charges ...",
  "tags": ["prod", "timeout", "stripe"]
}
```

**Response:**

```json
{
  "status": "ok",
  "source": "payments-service",
  "chunks_added": 5,
  "tags": ["prod", "timeout", "stripe"]
}
```

---

### `POST /query-error`

Ask StackSense to triage an error using your historical logs.

**Request body:**

```json
{
  "error_message": "TimeoutError: Stripe API request exceeded 30s",
  "context": "Happens only on large batch payouts in prod",
  "k": 5,
  "include_sources": true
}
```

**Response (shape):**

```json
{
  "summary": "...",
  "probable_cause": "...",
  "suggested_steps": "...",
  "suggested_fix": "...",
  "sources": [
    {
      "source": "payments-service",
      "chunk_id": 12,
      "tags": ["prod", "timeout", "stripe"],
      "snippet": "ERROR: Timeout while calling Stripe API ..."
    }
  ]
}
```

---

## 🧠 How It Works (High Level)

1. **Ingestion**
   - Logs are normalized (newlines, whitespace, blank lines).
   - Text is split into overlapping chunks (e.g. 800 characters with overlap).
   - Each chunk is stored as a LangChain `Document` with metadata:
     - `source`
     - `chunk_id`
     - `tags`
   - Documents are embedded via OpenAI and stored in **Chroma**.

2. **Query / triage**
   - A new error and optional context are embedded and used to query similar chunks.
   - The top-k retrieved chunks are combined into a **triage prompt**.
   - `ChatOpenAI` generates:
     - Summary
     - Probable cause
     - Debugging steps
     - Fix suggestions
   - The backend returns both the LLM output and the retrieved snippets.

---

## ⚠️ Notes & Limitations

- StackSense only knows what you ingest into it.
- If your logs are noisy or missing key details, the triage quality will degrade.
- Do not send sensitive production logs to third-party APIs without verifying your org’s security and compliance requirements.

---

## 📄 License

```text
MIT License

Copyright (c) 2025 Sahilsingh Khalsa

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
