from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Outcome:
    reward: int
    optimal_reward_probability: float
    chosen_reward_probability: float
    optimal_variant: str
    reward_probabilities: dict[str, float]


class SimpleEnvironment:
    def __init__(self, probabilities: dict[str, float]) -> None:
        self.probabilities = probabilities

    def context(self, user_index: int) -> dict[str, float] | None:
        return None

    def step(self, variant: str, user_index: int, context: dict[str, float] | None = None) -> Outcome:
        chosen_probability = self.probabilities[variant]
        optimal_variant = max(self.probabilities, key=self.probabilities.get)
        optimal_probability = self.probabilities[optimal_variant]
        reward = 1 if random.random() < chosen_probability else 0
        return Outcome(reward, optimal_probability, chosen_probability, optimal_variant, self.probabilities)


class DynamicRewardEnvironment:
    def __init__(self, change_point: int = 2500) -> None:
        self.change_point = change_point

    def context(self, user_index: int) -> dict[str, float] | None:
        return None

    def probabilities(self, user_index: int) -> dict[str, float]:
        if user_index < self.change_point:
            return {"control": 0.13, "new_feature": 0.08}
        return {"control": 0.08, "new_feature": 0.15}

    def step(self, variant: str, user_index: int, context: dict[str, float] | None = None) -> Outcome:
        probabilities = self.probabilities(user_index)
        chosen_probability = probabilities[variant]
        optimal_variant = max(probabilities, key=probabilities.get)
        optimal_probability = probabilities[optimal_variant]
        reward = 1 if random.random() < chosen_probability else 0
        return Outcome(reward, optimal_probability, chosen_probability, optimal_variant, probabilities)


class ContextualEnvironment:
    def context(self, user_index: int) -> dict[str, float]:
        is_new_user = 1.0 if random.random() < 0.5 else 0.0
        return {
            "bias": 1.0,
            "is_new_user": is_new_user,
            "is_premium": 1.0 if random.random() < 0.3 else 0.0,
            "platform_ios": 1.0 if random.random() < 0.5 else 0.0,
        }

    def probabilities(self, context: dict[str, float]) -> dict[str, float]:
        if context["is_new_user"] == 1.0:
            return {"control": 0.08, "new_feature": 0.14}
        return {"control": 0.13, "new_feature": 0.09}

    def step(self, variant: str, user_index: int, context: dict[str, float] | None = None) -> Outcome:
        if context is None:
            raise ValueError("context is required")
        probabilities = self.probabilities(context)
        chosen_probability = probabilities[variant]
        optimal_variant = max(probabilities, key=probabilities.get)
        optimal_probability = probabilities[optimal_variant]
        reward = 1 if random.random() < chosen_probability else 0
        return Outcome(reward, optimal_probability, chosen_probability, optimal_variant, probabilities)


def make_environment(name: str):
    if name == "simple_good":
        return SimpleEnvironment({"control": 0.10, "new_feature": 0.12})
    if name == "simple_bad":
        return SimpleEnvironment({"control": 0.10, "new_feature": 0.07})
    if name == "dynamic_rewards":
        return DynamicRewardEnvironment()
    if name == "contextual":
        return ContextualEnvironment()
    raise ValueError(f"unknown environment: {name}")
