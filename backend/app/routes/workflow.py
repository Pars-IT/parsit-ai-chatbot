from fastapi import APIRouter, HTTPException

from app.models.schemas import ErrorResponse, WorkflowRequest, WorkflowResponse
from app.services.workflow_engine import WorkflowEngine


router = APIRouter()
workflow_engine = WorkflowEngine()


@router.post("", response_model=WorkflowResponse, responses={500: {"model": ErrorResponse}})
async def run_workflow(payload: WorkflowRequest) -> WorkflowResponse:
    try:
        return workflow_engine.handle(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
