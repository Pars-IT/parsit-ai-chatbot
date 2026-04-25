from collections.abc import AsyncGenerator
from time import perf_counter

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    ModelListResponse,
    StreamChunk,
)
from app.services.llm_service import LLMService
from app.services.memory_service import MemoryService
from app.services.rag_service import RAGService


router = APIRouter()


def get_chat_dependencies() -> tuple[LLMService, RAGService, MemoryService]:
    llm_service = LLMService()
    rag_service = RAGService(llm_service=llm_service)
    memory_service = MemoryService()
    return llm_service, rag_service, memory_service


@router.post("", response_model=ChatResponse, responses={500: {"model": ErrorResponse}})
async def chat(
    payload: ChatRequest,
    deps: tuple[LLMService, RAGService, MemoryService] = Depends(get_chat_dependencies),
) -> ChatResponse:
    llm_service, rag_service, memory_service = deps

    try:
        started_at = perf_counter()
        context = await rag_service.retrieve_context(payload.message, limit=payload.top_k)
        history = memory_service.get_history(payload.session_id, limit=payload.history_limit)
        response_text = await llm_service.generate_response(
            user_message=payload.message,
            model=payload.model,
            system_prompt=payload.system_prompt,
            history=history,
            context_chunks=context,
            temperature=payload.temperature,
        )

        memory_service.store_message(payload.session_id, "user", payload.message, payload.model)
        memory_service.store_message(payload.session_id, "assistant", response_text, payload.model)
        elapsed_ms = int((perf_counter() - started_at) * 1000)

        return ChatResponse(
            response=response_text,
            model=payload.model or llm_service.default_chat_model,
            sources=[chunk.to_source() for chunk in context],
            session_id=payload.session_id,
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/models", response_model=ModelListResponse, responses={500: {"model": ErrorResponse}})
async def list_models(
    deps: tuple[LLMService, RAGService, MemoryService] = Depends(get_chat_dependencies),
) -> ModelListResponse:
    llm_service, _, _ = deps
    try:
        models = await llm_service.list_models()
        return ModelListResponse(models=models, default_model=llm_service.default_chat_model)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/stream")
async def stream_chat(
    payload: ChatRequest,
    deps: tuple[LLMService, RAGService, MemoryService] = Depends(get_chat_dependencies),
) -> StreamingResponse:
    llm_service, rag_service, memory_service = deps
    context = await rag_service.retrieve_context(payload.message, limit=payload.top_k)
    history = memory_service.get_history(payload.session_id, limit=payload.history_limit)

    async def event_stream() -> AsyncGenerator[str, None]:
        full_response = []
        try:
            async for token in llm_service.stream_response(
                user_message=payload.message,
                model=payload.model,
                system_prompt=payload.system_prompt,
                history=history,
                context_chunks=context,
                temperature=payload.temperature,
            ):
                full_response.append(token)
                chunk = StreamChunk(
                    type="token",
                    content=token,
                    model=payload.model or llm_service.default_chat_model,
                )
                yield f"data: {chunk.model_dump_json()}\n\n"

            memory_service.store_message(payload.session_id, "user", payload.message, payload.model)
            memory_service.store_message(
                payload.session_id,
                "assistant",
                "".join(full_response),
                payload.model,
            )
            completion = StreamChunk(
                type="done",
                content="",
                model=payload.model or llm_service.default_chat_model,
            )
            yield f"data: {completion.model_dump_json()}\n\n"
        except Exception as exc:
            error = StreamChunk(type="error", content=str(exc), model=payload.model or "")
            yield f"data: {error.model_dump_json()}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.websocket("/ws/{session_id}")
async def websocket_chat(
    websocket: WebSocket,
    session_id: str,
    deps: tuple[LLMService, RAGService, MemoryService] = Depends(get_chat_dependencies),
) -> None:
    llm_service, rag_service, memory_service = deps
    await websocket.accept()

    try:
        while True:
            payload = ChatRequest.model_validate_json(await websocket.receive_text())
            payload.session_id = session_id or payload.session_id
            context = await rag_service.retrieve_context(payload.message, limit=payload.top_k)
            history = memory_service.get_history(payload.session_id, limit=payload.history_limit)
            full_response = []

            async for token in llm_service.stream_response(
                user_message=payload.message,
                model=payload.model,
                system_prompt=payload.system_prompt,
                history=history,
                context_chunks=context,
                temperature=payload.temperature,
            ):
                full_response.append(token)
                await websocket.send_json(
                    StreamChunk(
                        type="token",
                        content=token,
                        model=payload.model or llm_service.default_chat_model,
                    ).model_dump()
                )

            memory_service.store_message(payload.session_id, "user", payload.message, payload.model)
            memory_service.store_message(
                payload.session_id,
                "assistant",
                "".join(full_response),
                payload.model,
            )
            await websocket.send_json(
                StreamChunk(
                    type="done",
                    content="",
                    model=payload.model or llm_service.default_chat_model,
                ).model_dump()
            )
    except WebSocketDisconnect:
        return
