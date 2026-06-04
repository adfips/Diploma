from __future__ import annotations

import random

from app.models import Experiment, VariantStats
from app.policies.base import BanditPolicy
from app.storage import Storage


class FixedABPolicy(BanditPolicy):
    def select_variant(
        self,
        experiment: Experiment,
        stats: list[VariantStats],
        storage: Storage,
        context: dict[str, float] | None = None,
    ) -> str:
        return random.choice(experiment.variants)
