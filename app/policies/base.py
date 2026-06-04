from __future__ import annotations

from abc import ABC, abstractmethod

from app.models import Experiment, VariantStats
from app.storage import Storage


class BanditPolicy(ABC):
    @abstractmethod
    def select_variant(
        self,
        experiment: Experiment,
        stats: list[VariantStats],
        storage: Storage,
        context: dict[str, float] | None = None,
    ) -> str: ...

    def after_reward(
        self,
        experiment: Experiment,
        variant: str,
        reward: int,
        storage: Storage,
        context: dict[str, float] | None = None,
    ) -> None:
        return None
