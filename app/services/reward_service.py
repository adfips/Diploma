from __future__ import annotations

from app.models import HistoryEvent, Reward, utc_now
from app.policies.ucb import recompute_ucb_values
from app.services.policy_registry import get_policy
from app.storage import Storage


class RewardService:
    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    def apply_reward(self, assignment_id: str, reward_value: int) -> tuple[Reward, float, float, str]:
        assignment = self.storage.get_assignment(assignment_id)
        if assignment is None:
            raise LookupError("assignment not found")

        experiment = self.storage.get_experiment(assignment.experiment_id)
        if experiment is None:
            raise LookupError("experiment not found")

        reward = Reward(assignment_id=assignment_id, reward=reward_value)
        stats = self.storage.record_reward(reward, assignment.experiment_id, assignment.variant)

        policy = get_policy(experiment.policy)
        policy.after_reward(experiment, assignment.variant, reward_value, self.storage, assignment.context)
        if experiment.policy == "ucb":
            recompute_ucb_values(experiment, self.storage)
            stats = self.storage.get_stats(assignment.experiment_id, assignment.variant) or stats

        event = HistoryEvent(
            timestamp=utc_now(),
            experiment_id=assignment.experiment_id,
            user_id=assignment.user_id,
            assignment_id=assignment.assignment_id,
            variant=assignment.variant,
            reward=reward_value,
            policy=experiment.policy,
            context=assignment.context,
            mean_reward=stats.mean_reward,
            ucb_value=stats.ucb_value,
        )
        self.storage.append_history(event)
        return reward, stats.mean_reward, stats.ucb_value, assignment.variant
