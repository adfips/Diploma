from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_storage
from app.schemas import RewardRequest, RewardResponse
from app.services.reward_service import RewardService
from app.storage import Storage

router = APIRouter()


@router.post("/reward", response_model=RewardResponse)
def reward(request: RewardRequest, storage: Storage = Depends(get_storage)) -> RewardResponse:
    service = RewardService(storage)
    try:
        reward_model, mean_reward, ucb_value, variant = service.apply_reward(request.assignment_id, request.reward)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RewardResponse(
        assignment_id=reward_model.assignment_id,
        reward=reward_model.reward,
        variant=variant,
        mean_reward=mean_reward,
        ucb_value=ucb_value,
    )
