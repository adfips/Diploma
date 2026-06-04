from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Experiment:
    experiment_id: str
    variants: list[str]
    policy: str
    metric: str
    created_at: datetime = field(default_factory=utc_now)
    status: str = "active"
    policy_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class Assignment:
    assignment_id: str
    experiment_id: str
    user_id: str
    variant: str
    enabled: bool
    context: dict[str, float] | None
    timestamp: datetime = field(default_factory=utc_now)


@dataclass
class Reward:
    assignment_id: str
    reward: int
    timestamp: datetime = field(default_factory=utc_now)


@dataclass
class VariantStats:
    experiment_id: str
    variant: str
    shows: int = 0
    rewards: float = 0.0
    mean_reward: float = 0.0
    ucb_value: float = 0.0


@dataclass
class HistoryEvent:
    timestamp: datetime
    experiment_id: str
    user_id: str
    assignment_id: str
    variant: str
    reward: int
    policy: str
    context: dict[str, float] | None
    mean_reward: float
    ucb_value: float


@dataclass
class LinUCBState:
    experiment_id: str
    variant: str
    feature_names: list[str]
    a_matrix: list[list[float]]
    b_vector: list[float]
