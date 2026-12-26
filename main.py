"""
main.py
--------
FastAPI application exposing the RAG pipeline as a web service:

  GET  /              -> serves the chat UI (templates/index.html)
  POST /api/ingest     -> upload PDF(s), ingest into Pinecone
  POST /api/ask         -> ask a question, get a generated answer + sources
  GET  /api/health      -> simple health check (useful for Azure)

Run locally:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Run in Docker (see Dockerfile):
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from config import config
from pipeline import RAGPipeline

BASE_DIR = Path(__file__).resolve().parent
_data_path = Path(config.DATA_DIR)
UPLOAD_DIR = _data_path if _data_path.is_absolute() else (BASE_DIR / _data_path)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# The pipeline connects to Pinecone + loads the embedding model on startup.
# Keeping this as a module-level singleton avoids reloading the model
# on every request.
rag_pipeline: RAGPipeline | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global rag_pipeline
    rag_pipeline = RAGPipeline()
    yield


app = FastAPI(title="RAG Pipeline with Pinecone", lifespan=lifespan)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def _get_pipeline() -> RAGPipeline:
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized")
    return rag_pipeline


class AskRequest(BaseModel):
    question: str
    top_k: int | None = Field(default=None, ge=1, le=50)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "pipeline_ready": rag_pipeline is not None}


@app.post("/api/ingest")
def ingest(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    pipeline = _get_pipeline()
    upload_root = UPLOAD_DIR.resolve()
    saved_paths: list[Path] = []

    try:
        for upload in files:
            safe_name = Path(upload.filename or "").name
            if not safe_name or not safe_name.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Only PDF files are supported: {upload.filename}",
                )

            dest = (UPLOAD_DIR / safe_name).resolve()
            if not dest.is_relative_to(upload_root):
                raise HTTPException(status_code=400, detail="Invalid filename")

            try:
                with dest.open("wb") as f:
                    shutil.copyfileobj(upload.file, f)
            finally:
                upload.file.close()

            saved_paths.append(dest)

        total_chunks = 0
        for path in saved_paths:
            total_chunks += pipeline.ingest(str(path))

        if total_chunks == 0:
            raise HTTPException(
                status_code=422,
                detail="No extractable text found in the uploaded PDF(s).",
            )

        return {
            "message": f"Ingested {len(saved_paths)} file(s) successfully",
            "files": [p.name for p in saved_paths],
            "chunks_indexed": total_chunks,
        }
    finally:
        for path in saved_paths:
            path.unlink(missing_ok=True)


@app.post("/api/ask")
def ask(payload: AskRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    pipeline = _get_pipeline()
    result = pipeline.ask(payload.question, top_k=payload.top_k)
    return result
