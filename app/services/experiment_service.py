from __future__ import annotations

from app.models import Experiment
from app.schemas import ExperimentCreate
from app.storage import Storage


class ExperimentService:
    def __init__(self, storage: Storage) -> None:
        self.storage = storage

    def create_experiment(self, request: ExperimentCreate) -> Experiment:
        experiment = Experiment(
            experiment_id=request.experiment_id,
            variants=request.variants,
            policy=request.policy,
            metric=request.metric,
            policy_config=request.policy_config,
        )
        self.storage.create_experiment(experiment)
        return experiment

    def get_experiment(self, experiment_id: str) -> Experiment:
        experiment = self.storage.get_experiment(experiment_id)
        if experiment is None:
            raise LookupError("experiment not found")
        return experiment

    def stop_experiment(self, experiment_id: str) -> Experiment:
        return self.storage.update_experiment_status(experiment_id, "stopped")

    def get_stats(self, experiment_id: str):
        self.get_experiment(experiment_id)
        return self.storage.list_stats(experiment_id)

    def get_history(self, experiment_id: str):
        self.get_experiment(experiment_id)
        return self.storage.list_history(experiment_id)
