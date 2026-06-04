from __future__ import annotations


def create_experiment(client, experiment_id: str = "exp") -> None:
    response = client.post(
        "/experiments",
        json={
            "experiment_id": experiment_id,
            "variants": ["control", "new_feature"],
            "policy": "ucb",
            "metric": "conversion",
        },
    )
    assert response.status_code == 200


def test_stop_existing_experiment_returns_stopped_status(client):
    create_experiment(client)

    response = client.post("/experiments/exp/stop")

    assert response.status_code == 200
    assert response.json()["status"] == "stopped"


def test_stop_unknown_experiment_returns_404(client):
    response = client.post("/experiments/missing/stop")

    assert response.status_code == 404


def test_assign_after_stop_returns_400(client):
    create_experiment(client)
    stop_response = client.post("/experiments/exp/stop")
    assert stop_response.status_code == 200

    response = client.post("/assign", json={"experiment_id": "exp", "user_id": "u1"})

    assert response.status_code == 400
    assert response.json()["detail"] == "experiment is not active"


def test_reward_for_existing_assignment_is_accepted_after_stop(client):
    create_experiment(client)
    assignment = client.post("/assign", json={"experiment_id": "exp", "user_id": "u1"}).json()
    stop_response = client.post("/experiments/exp/stop")
    assert stop_response.status_code == 200

    reward = client.post("/reward", json={"assignment_id": assignment["assignment_id"], "reward": 1})

    assert reward.status_code == 200
    stats = client.get("/experiments/exp/stats").json()
    assert sum(item["rewards"] for item in stats["variants"]) == 1


def test_stop_is_idempotent(client):
    create_experiment(client)

    first = client.post("/experiments/exp/stop")
    second = client.post("/experiments/exp/stop")

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["status"] == "stopped"
