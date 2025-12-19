import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# ---------- Paths & config ----------

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set in .env")


def get_embeddings():
    return OpenAIEmbeddings(api_key=OPENAI_API_KEY)


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name="stacksense_logs",
        embedding_function=get_embeddings(),
        persist_directory=str(DATA_DIR / "chroma_db"),
    )


llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.2,
    api_key=OPENAI_API_KEY,
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    length_function=len,
)

app = FastAPI(
    title="StackSense – AI Log & Error Triage Service",
    version="0.1.0",
)

# Serve static UI assets
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# CORS so you can wire other frontends later if you want
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Request / response models ----------


class IngestLogRequest(BaseModel):
    source_name: str = Field(
        ..., description="Logical source of the logs, e.g., 'payments-service'"
    )
    log_text: str = Field(..., description="Raw logs or stack traces")
    tags: Optional[List[str]] = Field(
        default=None,
        description="Optional list of tags, e.g., ['prod', 'etl', 'timeout']",
    )


class QueryErrorRequest(BaseModel):
    error_message: str = Field(..., description="The main error or stack trace snippet")
    context: Optional[str] = Field(
        default=None,
        description="Optional extra context (what you were doing, env, etc.)",
    )
    k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of similar log chunks to retrieve",
    )
    include_sources: bool = True


class QueryErrorResponse(BaseModel):
    summary: str
    probable_cause: str
    suggested_steps: str
    suggested_fix: str
    sources: Optional[List[dict]] = None


# ---------- Helper functions ----------


def _normalize_log(log: str) -> str:
    """
    Light cleanup on logs:
    - normalize newlines
    - trim whitespace
    - collapse repeated blank lines
    """
    log = (log or "").replace("\r\n", "\n")
    lines = [ln.rstrip() for ln in log.split("\n")]
    cleaned = []
    empty_streak = 0
    for ln in lines:
        if ln.strip() == "":
            empty_streak += 1
            if empty_streak <= 1:
                cleaned.append("")
        else:
            empty_streak = 0
            cleaned.append(ln)
    return "\n".join(cleaned).strip()


def _split_logs(
    log_text: str, source_name: str, tags: Optional[List[str]] = None
) -> List[Document]:
    normalized = _normalize_log(log_text)
    chunks = text_splitter.split_text(normalized)

    docs: List[Document] = []
    for i, chunk in enumerate(chunks):
        docs.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": source_name,
                    "chunk_id": i,
                    "tags": tags or [],
                },
            )
        )
    return docs


def _ingest_documents(docs: List[Document]) -> int:
    if not docs:
        return 0
    vs = get_vectorstore()
    vs.add_documents(docs)
    vs.persist()
    return len(docs)


def _build_triage_prompt(
    error_message: str, context: Optional[str], retrieved_chunks: List[Document]
) -> str:
    context_blocks = []
    for doc in retrieved_chunks:
        meta = doc.metadata or {}
        src = meta.get("source", "unknown")
        tags = meta.get("tags", [])
        header = f"[source: {src}, tags: {tags}, chunk_id: {meta.get('chunk_id')}]"  # noqa: E501
        context_blocks.append(f"{header}\n{doc.page_content}")

    context_text = "\n\n---\n\n".join(context_blocks)

    return f"""
You are a senior backend engineer helping to debug an issue.

You are given:
- An error message (maybe including a stack trace).
- Optional free-text context from the developer (what they were doing).
- Retrieved historical logs from similar situations.

Your job:
1. Identify the most probable root cause based strictly on the context + logs.
2. Propose concrete debugging steps the developer should try first.
3. Suggest a likely fix or set of fixes.
4. If there is real ambiguity, say so and list the main possibilities.

Prefer precise, technical, no-fluff explanations. Don't hallucinate stack frames
or libraries that aren't clearly implied.

Error message:

```text
{error_message}
```

Extra context from developer (may be empty):

```text
{context or "N/A"}
```

Relevant log chunks:

```text
{context_text}
```

Respond in the following Markdown structure:

### Summary

<2–4 sentence high-level summary>

### Probable cause

<Bullet points or a short paragraph>

### Suggested debugging steps

- Step 1 ...
- Step 2 ...
- ...

### Suggested fix

<Concrete ideas for code/config changes>
""".strip()


def _run_triage(
    error_message: str, context: Optional[str], k: int
) -> QueryErrorResponse:
    vs = get_vectorstore()
    try:
        docs = vs.similarity_search(error_message, k=k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vector search failed: {e}")

    if not docs:
        if context:
            try:
                docs = vs.similarity_search(context, k=k)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Vector search failed: {e}")
        if not docs:
            return QueryErrorResponse(
                summary="No relevant logs found in the index.",
                probable_cause="Unknown – no matching log context in the knowledge base.",
                suggested_steps="- Add more logs to StackSense and try again.\n- Check standard debugging steps for this error.",
                suggested_fix="No fix suggested due to lack of relevant data.",
                sources=[],
            )

    prompt = _build_triage_prompt(error_message, context, docs)

    try:
        resp = llm.invoke(prompt)
        content = resp.content.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM call failed: {e}")

    sources_meta = []
    for doc in docs:
        meta = doc.metadata or {}
        sources_meta.append(
            {
                "source": meta.get("source", "unknown"),
                "chunk_id": meta.get("chunk_id"),
                "tags": meta.get("tags", []),
                "snippet": doc.page_content[:400]
                + ("..." if len(doc.page_content) > 400 else ""),
            }
        )

    summary = ""
    probable_cause = ""
    suggested_steps = ""
    suggested_fix = ""

    sections = content.split("### ")
    for sec in sections:
        sec = sec.strip()
        lower = sec.lower()
        if lower.startswith("summary"):
            summary = sec[len("Summary") :].strip()
        elif lower.startswith("probable cause"):
            probable_cause = sec[len("Probable cause") :].strip()
        elif lower.startswith("suggested debugging steps"):
            suggested_steps = sec[len("Suggested debugging steps") :].strip()
        elif lower.startswith("suggested fix"):
            suggested_fix = sec[len("Suggested fix") :].strip()

    if not summary:
        summary = content[:400] + ("..." if len(content) > 400 else "")

    return QueryErrorResponse(
        summary=summary.strip(),
        probable_cause=probable_cause.strip()
        or "Not clearly parsed from model response.",
        suggested_steps=suggested_steps.strip()
        or "Not clearly parsed from model response.",
        suggested_fix=suggested_fix.strip()
        or "Not clearly parsed from model response.",
        sources=sources_meta,
    )


# ---------- Routes ----------


@app.get("/health")
def health():
    return {"status": "ok", "message": "StackSense is running"}


# Simple HTML UI at root
@app.get("/", response_class=HTMLResponse)
def root():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse(
            "<h1>StackSense</h1><p>UI not found. Create <code>static/index.html</code>.</p>",
            status_code=200,
        )
    return index_path.read_text(encoding="utf-8")


@app.post("/ingest-log")
def ingest_log(payload: IngestLogRequest):
    log_text = (payload.log_text or "").strip()
    if not log_text:
        raise HTTPException(status_code=400, detail="log_text cannot be empty.")

    docs = _split_logs(log_text, payload.source_name, payload.tags)
    added = _ingest_documents(docs)

    return {
        "status": "ok",
        "source": payload.source_name,
        "chunks_added": added,
        "tags": payload.tags or [],
    }


@app.post("/query-error", response_model=QueryErrorResponse)
def query_error(payload: QueryErrorRequest):
    if not payload.error_message.strip():
        raise HTTPException(status_code=400, detail="error_message cannot be empty.")

    response = _run_triage(
        error_message=payload.error_message,
        context=payload.context,
        k=payload.k,
    )

    if not payload.include_sources:
        response.sources = None

    return response
