from __future__ import annotations


def test_experiment_assign_reward_stats_and_history(client):
    create_response = client.post(
        "/experiments",
        json={
            "experiment_id": "new_checkout",
            "variants": ["control", "new_feature"],
            "policy": "ucb",
            "metric": "conversion",
        },
    )
    assert create_response.status_code == 200
    assert create_response.json()["status"] == "active"

    assign_response = client.post(
        "/assign",
        json={"experiment_id": "new_checkout", "user_id": "user_123"},
    )
    assert assign_response.status_code == 200
    assignment = assign_response.json()
    assert assignment["variant"] in {"control", "new_feature"}
    assert assignment["enabled"] is (assignment["variant"] != "control")

    sticky_response = client.post(
        "/assign",
        json={"experiment_id": "new_checkout", "user_id": "user_123"},
    )
    assert sticky_response.status_code == 200
    assert sticky_response.json()["variant"] == assignment["variant"]
    assert sticky_response.json()["assignment_id"] == assignment["assignment_id"]

    reward_response = client.post(
        "/reward",
        json={"assignment_id": assignment["assignment_id"], "reward": 1},
    )
    assert reward_response.status_code == 200
    assert reward_response.json()["mean_reward"] == 1.0

    stats_response = client.get("/experiments/new_checkout/stats")
    assert stats_response.status_code == 200
    stats = stats_response.json()
    assert stats["experiment_id"] == "new_checkout"
    assert sum(item["shows"] for item in stats["variants"]) == 1
    assert sum(item["rewards"] for item in stats["variants"]) == 1

    history_response = client.get("/experiments/new_checkout/history")
    assert history_response.status_code == 200
    history = history_response.json()
    assert len(history) == 1
    assert history[0]["assignment_id"] == assignment["assignment_id"]
    assert history[0]["reward"] == 1


def test_linucb_requires_context(client):
    client.post(
        "/experiments",
        json={
            "experiment_id": "ctx_exp",
            "variants": ["control", "new_feature"],
            "policy": "linucb",
            "metric": "conversion",
        },
    )
    response = client.post("/assign", json={"experiment_id": "ctx_exp", "user_id": "u1"})
    assert response.status_code == 400
