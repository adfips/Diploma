from __future__ import annotations

import numpy as np

from app.models import Experiment
from app.policies.linucb import LinUCBPolicy
from app.services.assignment_service import AssignmentService
from app.services.reward_service import RewardService
from app.storage import InMemoryStorage


def test_linucb_accepts_context_and_updates_state():
    storage = InMemoryStorage()
    experiment = Experiment("ctx", ["control", "new_feature"], "linucb", "conversion")
    storage.create_experiment(experiment)
    assignment = AssignmentService(storage).assign("ctx", "u1", {"bias": 1, "is_new_user": 1})

    RewardService(storage).apply_reward(assignment.assignment_id, 1)

    state = storage.get_linucb_state("ctx", assignment.variant)
    assert state is not None
    assert state.feature_names == ["bias", "is_new_user"]
    assert np.array(state.b_vector).sum() == 2


def test_linucb_choice_depends_on_context_after_learning():
    storage = InMemoryStorage()
    experiment = Experiment("ctx", ["control", "new_feature"], "linucb", "conversion", policy_config={"alpha": 0.0})
    storage.create_experiment(experiment)
    policy = LinUCBPolicy()

    for _ in range(20):
        policy.after_reward(experiment, "new_feature", 1, storage, {"bias": 1, "is_new_user": 1})
        policy.after_reward(experiment, "control", 1, storage, {"bias": 1, "is_new_user": 0})

    new_user_variant = policy.select_variant(
        experiment,
        storage.list_stats("ctx"),
        storage,
        {"bias": 1, "is_new_user": 1},
    )
    old_user_variant = policy.select_variant(
        experiment,
        storage.list_stats("ctx"),
        storage,
        {"bias": 1, "is_new_user": 0},
    )

    assert new_user_variant == "new_feature"
    assert old_user_variant == "control"


def test_linucb_history_keeps_context(client):
    client.post(
        "/experiments",
        json={
            "experiment_id": "ctx_history",
            "variants": ["control", "new_feature"],
            "policy": "linucb",
            "metric": "conversion",
        },
    )
    assignment = client.post(
        "/assign",
        json={
            "experiment_id": "ctx_history",
            "user_id": "u1",
            "context": {"bias": 1, "is_new_user": 1},
        },
    ).json()
    client.post("/reward", json={"assignment_id": assignment["assignment_id"], "reward": 1})

    history = client.get("/experiments/ctx_history/history").json()
    assert history[0]["context"] == {"bias": 1.0, "is_new_user": 1.0}
