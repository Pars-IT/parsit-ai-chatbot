from fastapi import APIRouter, Depends, Form, HTTPException

from app.models.schemas import ErrorResponse, ResetResponse, TrainResponse
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService


router = APIRouter()


def get_rag_service() -> RAGService:
    return RAGService(llm_service=LLMService())


@router.post("", response_model=TrainResponse, responses={500: {"model": ErrorResponse}})
async def train_knowledge_base(
    text: str | None = Form(default=None),
    source: str | None = Form(default=None),
    rag_service: RAGService = Depends(get_rag_service),
) -> TrainResponse:
    if not text:
        raise HTTPException(status_code=400, detail="Provide training text.")

    try:
        content = text
        detected_source = source or "team_knowledge_base"

        if not content or not content.strip():
            raise HTTPException(status_code=400, detail="Training content is empty.")

        result = await rag_service.ingest_text(content=content, source=detected_source)
        return TrainResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/reset", response_model=ResetResponse, responses={500: {"model": ErrorResponse}})
async def reset_knowledge_base(
    rag_service: RAGService = Depends(get_rag_service),
) -> ResetResponse:
    try:
        result = rag_service.reset_knowledge_base()
        return ResetResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
