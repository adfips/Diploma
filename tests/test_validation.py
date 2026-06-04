from __future__ import annotations


def test_rejects_invalid_ucb_config(client):
    response = client.post(
        "/experiments",
        json={
            "experiment_id": "bad_ucb",
            "variants": ["control", "new_feature"],
            "policy": "ucb",
            "metric": "conversion",
            "policy_config": {"c": 0, "min_pulls": -1},
        },
    )

    assert response.status_code == 422


def test_rejects_invalid_linucb_config(client):
    response = client.post(
        "/experiments",
        json={
            "experiment_id": "bad_linucb",
            "variants": ["control", "new_feature"],
            "policy": "linucb",
            "metric": "conversion",
            "policy_config": {"alpha": -0.1},
        },
    )

    assert response.status_code == 422


def test_rejects_unknown_policy_config_key(client):
    response = client.post(
        "/experiments",
        json={
            "experiment_id": "bad_key",
            "variants": ["control", "new_feature"],
            "policy": "fixed_ab",
            "metric": "conversion",
            "policy_config": {"alpha": 1.0},
        },
    )

    assert response.status_code == 422
