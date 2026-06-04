from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_storage
from app.schemas import AssignRequest, AssignResponse
from app.services.assignment_service import AssignmentService
from app.storage import Storage

router = APIRouter()


@router.post("/assign", response_model=AssignResponse)
def assign(request: AssignRequest, storage: Storage = Depends(get_storage)) -> AssignResponse:
    service = AssignmentService(storage)
    try:
        assignment = service.assign(request.experiment_id, request.user_id, request.context)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AssignResponse(
        assignment_id=assignment.assignment_id,
        experiment_id=assignment.experiment_id,
        user_id=assignment.user_id,
        variant=assignment.variant,
        enabled=assignment.enabled,
    )
