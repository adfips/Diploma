from __future__ import annotations

from uuid import uuid4

from app.models import Assignment
from app.policies.ucb import recompute_ucb_values
from app.services.policy_registry import get_policy
from app.storage import Storage


class AssignmentService:
    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    def assign(
        self,
        experiment_id: str,
        user_id: str,
        context: dict[str, float] | None = None,
    ) -> Assignment:
        experiment = self.storage.get_experiment(experiment_id)
        if experiment is None:
            raise LookupError("experiment not found")
        if experiment.status != "active":
            raise ValueError("experiment is not active")

        sticky_assignment = self.storage.get_assignment_for_user(experiment_id, user_id)
        if sticky_assignment is not None:
            return sticky_assignment

        policy = get_policy(experiment.policy)
        stats = self.storage.list_stats(experiment_id)
        variant = policy.select_variant(experiment, stats, self.storage, context)
        assignment = Assignment(
            assignment_id=uuid4().hex,
            experiment_id=experiment_id,
            user_id=user_id,
            variant=variant,
            enabled=variant != "control",
            context=context,
        )
        assignment, created = self.storage.get_or_create_assignment(assignment)

        if created:
            self.storage.record_show(experiment_id, assignment.variant)
        if created and experiment.policy == "ucb":
            recompute_ucb_values(experiment, self.storage)
        return assignment
