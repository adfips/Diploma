from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


PolicyName = Literal["fixed_ab", "ucb", "linucb"]


class ExperimentCreate(BaseModel):
    experiment_id: str = Field(min_length=1)
    variants: list[str] = Field(min_length=2)
    policy: PolicyName
    metric: str = Field(min_length=1)
    policy_config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("variants")
    @classmethod
    def validate_variants(cls, variants: list[str]) -> list[str]:
        if len(set(variants)) != len(variants):
            raise ValueError("variants must be unique")
        return variants

    @model_validator(mode="after")
    def validate_policy_config(self) -> "ExperimentCreate":
        allowed_keys = {
            "fixed_ab": set(),
            "ucb": {"c", "min_pulls"},
            "linucb": {"alpha"},
        }[self.policy]
        unknown_keys = set(self.policy_config) - allowed_keys
        if unknown_keys:
            names = ", ".join(sorted(unknown_keys))
            raise ValueError(f"unknown policy_config keys for {self.policy}: {names}")

        if self.policy == "ucb":
            if "c" in self.policy_config:
                c = self.policy_config["c"]
                if isinstance(c, bool) or not isinstance(c, int | float) or c <= 0:
                    raise ValueError("policy_config.c must be a number greater than 0")
            if "min_pulls" in self.policy_config:
                min_pulls = self.policy_config["min_pulls"]
                if isinstance(min_pulls, bool) or not isinstance(min_pulls, int) or min_pulls < 0:
                    raise ValueError("policy_config.min_pulls must be an integer greater than or equal to 0")

        if self.policy == "linucb" and "alpha" in self.policy_config:
            alpha = self.policy_config["alpha"]
            if isinstance(alpha, bool) or not isinstance(alpha, int | float) or alpha < 0:
                raise ValueError("policy_config.alpha must be a number greater than or equal to 0")

        return self


class ExperimentResponse(BaseModel):
    experiment_id: str
    variants: list[str]
    policy: str
    metric: str
    created_at: datetime
    status: str
    policy_config: dict[str, Any]


class AssignRequest(BaseModel):
    experiment_id: str
    user_id: str
    context: dict[str, float] | None = None


class AssignResponse(BaseModel):
    assignment_id: str
    experiment_id: str
    user_id: str
    variant: str
    enabled: bool


class RewardRequest(BaseModel):
    assignment_id: str
    reward: Literal[0, 1]


class RewardResponse(BaseModel):
    assignment_id: str
    reward: int
    variant: str
    mean_reward: float
    ucb_value: float


class VariantStatsResponse(BaseModel):
    variant: str
    shows: int
    rewards: float
    mean_reward: float
    ucb: float


class ExperimentStatsResponse(BaseModel):
    experiment_id: str
    variants: list[VariantStatsResponse]


class HistoryEventResponse(BaseModel):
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
