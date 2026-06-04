from __future__ import annotations

import math

from app.models import Experiment, VariantStats
from app.policies.base import BanditPolicy
from app.storage import Storage


class UCBPolicy(BanditPolicy):
    def select_variant(
        self,
        experiment: Experiment,
        stats: list[VariantStats],
        storage: Storage,
        context: dict[str, float] | None = None,
    ) -> str:
        min_pulls = int(experiment.policy_config.get("min_pulls", 1))
        by_variant = {item.variant: item for item in stats}

        for variant in experiment.variants:
            variant_stats = by_variant[variant]
            if variant_stats.shows < min_pulls:
                return variant

        total_shows = max(sum(item.shows for item in stats), 1)
        scored = [
            (self.ucb_value(item, total_shows, experiment), item.variant)
            for item in stats
        ]
        return max(scored, key=lambda item: item[0])[1]

    @staticmethod
    def ucb_value(stats: VariantStats, total_shows: int, experiment: Experiment) -> float:
        if stats.shows <= 0:
            return float("inf")
        c = float(experiment.policy_config.get("c", 2.0))
        return stats.mean_reward + c * math.sqrt(math.log(max(total_shows, 2)) / stats.shows)


def recompute_ucb_values(experiment: Experiment, storage: Storage) -> None:
    stats = storage.list_stats(experiment.experiment_id)
    total_shows = max(sum(item.shows for item in stats), 1)
    for item in stats:
        item.ucb_value = 0.0 if item.shows == 0 else UCBPolicy.ucb_value(item, total_shows, experiment)
        storage.upsert_stats(item)
