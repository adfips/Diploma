from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.dependencies import get_storage
from app.main import create_app
from app.storage import InMemoryStorage, SQLiteStorage, Storage


def make_client(storage: Storage) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    return TestClient(app)


def create_ucb_experiment(client: TestClient, experiment_id: str = "exp") -> None:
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


def test_sqlite_sticky_assignment_does_not_double_count_show(tmp_path):
    client = make_client(SQLiteStorage(tmp_path / "bandit.sqlite3"))
    create_ucb_experiment(client)

    first = client.post("/assign", json={"experiment_id": "exp", "user_id": "u1"})
    second = client.post("/assign", json={"experiment_id": "exp", "user_id": "u1"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["assignment_id"] == first.json()["assignment_id"]
    stats = client.get("/experiments/exp/stats").json()
    assert sum(item["shows"] for item in stats["variants"]) == 1


def test_sqlite_duplicate_reward_does_not_double_count_or_append_history(tmp_path):
    client = make_client(SQLiteStorage(tmp_path / "bandit.sqlite3"))
    create_ucb_experiment(client)
    assignment = client.post("/assign", json={"experiment_id": "exp", "user_id": "u1"}).json()

    first = client.post("/reward", json={"assignment_id": assignment["assignment_id"], "reward": 1})
    second = client.post("/reward", json={"assignment_id": assignment["assignment_id"], "reward": 1})

    assert first.status_code == 200
    assert second.status_code == 400
    stats = client.get("/experiments/exp/stats").json()
    assert sum(item["rewards"] for item in stats["variants"]) == 1
    history = client.get("/experiments/exp/history").json()
    assert len(history) == 1


def test_sqlite_and_in_memory_basic_stats_match(tmp_path):
    clients = [
        make_client(InMemoryStorage()),
        make_client(SQLiteStorage(tmp_path / "bandit.sqlite3")),
    ]

    results = []
    for client in clients:
        create_ucb_experiment(client)
        assignment = client.post("/assign", json={"experiment_id": "exp", "user_id": "u1"}).json()
        reward = client.post("/reward", json={"assignment_id": assignment["assignment_id"], "reward": 1})
        assert reward.status_code == 200
        results.append(client.get("/experiments/exp/stats").json()["variants"])

    assert results[0] == results[1]
