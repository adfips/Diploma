from __future__ import annotations

from fastapi import FastAPI

from app.api.assign import router as assign_router
from app.api.experiments import router as experiments_router
from app.api.reward import router as reward_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="Bandit Rollout API",
        description="REST API for adaptive feature rollout with Fixed A/B, UCB, and LinUCB.",
        version="0.1.0",
    )
    app.include_router(experiments_router)
    app.include_router(assign_router)
    app.include_router(reward_router)
    return app


app = create_app()
