from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_storage
from app.models import Experiment, HistoryEvent, VariantStats
from app.schemas import (
    ExperimentCreate,
    ExperimentResponse,
    ExperimentStatsResponse,
    HistoryEventResponse,
    VariantStatsResponse,
)
from app.services.experiment_service import ExperimentService
from app.storage import Storage

router = APIRouter()


@router.post("/experiments", response_model=ExperimentResponse)
def create_experiment(request: ExperimentCreate, storage: Storage = Depends(get_storage)) -> ExperimentResponse:
    service = ExperimentService(storage)
    try:
        experiment = service.create_experiment(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _experiment_response(experiment)


@router.post("/experiments/{experiment_id}/stop", response_model=ExperimentResponse)
def stop_experiment(experiment_id: str, storage: Storage = Depends(get_storage)) -> ExperimentResponse:
    service = ExperimentService(storage)
    try:
        experiment = service.stop_experiment(experiment_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _experiment_response(experiment)


@router.get("/experiments/{experiment_id}/stats", response_model=ExperimentStatsResponse)
def get_stats(experiment_id: str, storage: Storage = Depends(get_storage)) -> ExperimentStatsResponse:
    service = ExperimentService(storage)
    try:
        stats = service.get_stats(experiment_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ExperimentStatsResponse(
        experiment_id=experiment_id,
        variants=[_stats_response(item) for item in stats],
    )


@router.get("/experiments/{experiment_id}/history", response_model=list[HistoryEventResponse])
def get_history(experiment_id: str, storage: Storage = Depends(get_storage)) -> list[HistoryEventResponse]:
    service = ExperimentService(storage)
    try:
        history = service.get_history(experiment_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [_history_response(item) for item in history]


def _experiment_response(experiment: Experiment) -> ExperimentResponse:
    return ExperimentResponse(
        experiment_id=experiment.experiment_id,
        variants=experiment.variants,
        policy=experiment.policy,
        metric=experiment.metric,
        created_at=experiment.created_at,
        status=experiment.status,
        policy_config=experiment.policy_config,
    )


def _stats_response(stats: VariantStats) -> VariantStatsResponse:
    return VariantStatsResponse(
        variant=stats.variant,
        shows=stats.shows,
        rewards=stats.rewards,
        mean_reward=stats.mean_reward,
        ucb=stats.ucb_value,
    )


def _history_response(event: HistoryEvent) -> HistoryEventResponse:
    return HistoryEventResponse(
        timestamp=event.timestamp,
        experiment_id=event.experiment_id,
        user_id=event.user_id,
        assignment_id=event.assignment_id,
        variant=event.variant,
        reward=event.reward,
        policy=event.policy,
        context=event.context,
        mean_reward=event.mean_reward,
        ucb_value=event.ucb_value,
    )
