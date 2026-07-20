import os
import shutil
import uuid
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

from rag.ingest import ingest_pdf
from rag.retriever import get_retriever
from graph.build_graph import build_graph

app = FastAPI(title="DocChat", description="Multi-agent RAG document Q&A")

# Allow a local frontend (Streamlit/React on a different port) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your actual frontend URL before deploying publicly
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple in-memory session store: session_id -> retriever
# Fine for a demo; swap for Postgres/Redis if you want persistence across restarts.
SESSIONS: dict = {}

_graph = build_graph()

UPLOAD_DIR = "./uploaded_docs"
VECTORSTORE_DIR = "./vector_stores"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTORSTORE_DIR, exist_ok=True)


class ChatRequest(BaseModel):
    session_id: str
    question: str


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Save the uploaded PDF, build its vector store, return a session_id to use in /chat."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported right now.")

    session_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{session_id}.pdf")

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    persist_dir = os.path.join(VECTORSTORE_DIR, session_id)
    vectorstore = ingest_pdf(save_path, persist_dir=persist_dir)
    retriever = get_retriever(vectorstore)

    SESSIONS[session_id] = retriever

    return {"session_id": session_id, "filename": file.filename, "status": "indexed"}


@app.post("/chat")
async def chat(request: ChatRequest):
    """Run the DocChat graph against the uploaded document for this session."""
    retriever = SESSIONS.get(request.session_id)
    if retriever is None:
        raise HTTPException(
            status_code=404,
            detail="No document found for this session_id. Upload a document first via /upload.",
        )

    initial_state = {
        "messages": [],
        "question": request.question,
        "retrieved_chunks": [],
        "retrieved_metadata": [],
        "retrieval_ok": False,
        "retry_count": 0,
        "final_answer": "",
        "sources": [],
        "_retriever_ref": retriever,
    }

    result = _graph.invoke(initial_state)

    return {
        "answer": result["final_answer"],
        "sources": result.get("sources", []),
    }


@app.get("/health")
async def health():
    return {"status": "ok"}
