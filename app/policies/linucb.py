from __future__ import annotations

import numpy as np

from app.models import Experiment, LinUCBState, VariantStats
from app.policies.base import BanditPolicy
from app.storage import Storage


class LinUCBPolicy(BanditPolicy):
    def select_variant(
        self,
        experiment: Experiment,
        stats: list[VariantStats],
        storage: Storage,
        context: dict[str, float] | None = None,
    ) -> str:
        if not context:
            raise ValueError("non-empty context is required for linucb policy")

        feature_names = self._feature_names(experiment, storage, context)
        x = self._context_vector(context, feature_names)
        alpha = float(experiment.policy_config.get("alpha", 1.0))

        scores: list[tuple[float, str]] = []
        for variant in experiment.variants:
            state = self._ensure_state(experiment, variant, storage, feature_names)
            a_matrix = np.array(state.a_matrix, dtype=float)
            b_vector = np.array(state.b_vector, dtype=float)
            theta = np.linalg.solve(a_matrix, b_vector)
            uncertainty = np.linalg.solve(a_matrix, x)
            exploration = max(float(x @ uncertainty), 0.0)
            score = float(x @ theta + alpha * np.sqrt(exploration))
            scores.append((score, variant))
        return max(scores, key=lambda item: item[0])[1]

    def after_reward(
        self,
        experiment: Experiment,
        variant: str,
        reward: int,
        storage: Storage,
        context: dict[str, float] | None = None,
    ) -> None:
        if not context:
            raise ValueError("non-empty context is required for linucb policy")

        feature_names = self._feature_names(experiment, storage, context)
        state = self._ensure_state(experiment, variant, storage, feature_names)
        x = self._context_vector(context, feature_names)
        a_matrix = np.array(state.a_matrix, dtype=float)
        b_vector = np.array(state.b_vector, dtype=float)
        a_matrix = a_matrix + np.outer(x, x)
        b_vector = b_vector + reward * x
        storage.upsert_linucb_state(
            LinUCBState(
                experiment_id=experiment.experiment_id,
                variant=variant,
                feature_names=feature_names,
                a_matrix=a_matrix.tolist(),
                b_vector=b_vector.tolist(),
            )
        )

    def _feature_names(self, experiment: Experiment, storage: Storage, context: dict[str, float]) -> list[str]:
        existing = [
            storage.get_linucb_state(experiment.experiment_id, variant)
            for variant in experiment.variants
        ]
        existing_names = next((state.feature_names for state in existing if state is not None), None)
        context_names = sorted(context.keys())
        if existing_names is None:
            return context_names
        merged = list(existing_names)
        for name in context_names:
            if name not in merged:
                merged.append(name)
        if len(merged) != len(existing_names):
            self._expand_all_states(experiment, storage, merged)
        return merged

    def _ensure_state(
        self,
        experiment: Experiment,
        variant: str,
        storage: Storage,
        feature_names: list[str],
    ) -> LinUCBState:
        state = storage.get_linucb_state(experiment.experiment_id, variant)
        if state is None:
            size = len(feature_names)
            state = LinUCBState(
                experiment_id=experiment.experiment_id,
                variant=variant,
                feature_names=feature_names,
                a_matrix=np.identity(size).tolist(),
                b_vector=np.zeros(size).tolist(),
            )
            storage.upsert_linucb_state(state)
        elif state.feature_names != feature_names:
            state = self._expand_state(state, feature_names)
            storage.upsert_linucb_state(state)
        return state

    def _expand_all_states(self, experiment: Experiment, storage: Storage, feature_names: list[str]) -> None:
        for variant in experiment.variants:
            state = storage.get_linucb_state(experiment.experiment_id, variant)
            if state is not None and state.feature_names != feature_names:
                storage.upsert_linucb_state(self._expand_state(state, feature_names))

    @staticmethod
    def _expand_state(state: LinUCBState, feature_names: list[str]) -> LinUCBState:
        old_size = len(state.feature_names)
        new_size = len(feature_names)
        a_matrix = np.identity(new_size)
        b_vector = np.zeros(new_size)
        old_a = np.array(state.a_matrix, dtype=float)
        old_b = np.array(state.b_vector, dtype=float)
        a_matrix[:old_size, :old_size] = old_a
        b_vector[:old_size] = old_b
        return LinUCBState(state.experiment_id, state.variant, feature_names, a_matrix.tolist(), b_vector.tolist())

    @staticmethod
    def _context_vector(context: dict[str, float], feature_names: list[str]) -> np.ndarray:
        return np.array([float(context.get(name, 0.0)) for name in feature_names], dtype=float)
