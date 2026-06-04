from __future__ import annotations

from app.models import Experiment, VariantStats
from app.policies.ucb import UCBPolicy, recompute_ucb_values
from app.services.assignment_service import AssignmentService
from app.storage import InMemoryStorage


def test_ucb_pulls_each_variant_at_start():
    storage = InMemoryStorage()
    experiment = Experiment("exp", ["control", "new_feature"], "ucb", "conversion")
    storage.create_experiment(experiment)
    service = AssignmentService(storage)

    first = service.assign("exp", "u1")
    second = service.assign("exp", "u2")

    assert {first.variant, second.variant} == {"control", "new_feature"}


def test_ucb_selects_max_ucb_after_initial_pulls():
    experiment = Experiment("exp", ["control", "new_feature"], "ucb", "conversion", policy_config={"c": 2.0})
    stats = [
        VariantStats("exp", "control", shows=100, rewards=10, mean_reward=0.10),
        VariantStats("exp", "new_feature", shows=100, rewards=20, mean_reward=0.20),
    ]
    selected = UCBPolicy().select_variant(experiment, stats, InMemoryStorage())
    assert selected == "new_feature"


def test_ucb_recomputes_mean_and_ucb_value():
    storage = InMemoryStorage()
    experiment = Experiment("exp", ["control", "new_feature"], "ucb", "conversion")
    storage.create_experiment(experiment)
    control = VariantStats("exp", "control", shows=10, rewards=2, mean_reward=0.2)
    new_feature = VariantStats("exp", "new_feature", shows=10, rewards=3, mean_reward=0.3)
    storage.upsert_stats(control)
    storage.upsert_stats(new_feature)

    recompute_ucb_values(experiment, storage)

    updated = storage.get_stats("exp", "new_feature")
    assert updated is not None
    assert updated.mean_reward == 0.3
    assert updated.ucb_value > updated.mean_reward
