from pathlib import Path

from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.routes.chat import router as chat_router
from app.routes.train import router as train_router
from app.routes.workflow import router as workflow_router
from app.utils.config import settings


app = FastAPI(
    title="Pars IT Local AI Chatbot",
    version="1.0.0",
    description="Pars IT local-first chatbot with Ollama, FAISS-based RAG, and workflow automation.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/chat", tags=["chat"])
app.include_router(train_router, prefix="/train", tags=["train"])
app.include_router(workflow_router, prefix="/workflow", tags=["workflow"])

frontend_dir = Path(settings.frontend_dir)
if frontend_dir.exists():
    app.mount("/frontend", StaticFiles(directory=frontend_dir), name="frontend")


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_model=None)
async def root() -> Any:
    index_file = frontend_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Pars IT Local AI Chatbot is running."}
