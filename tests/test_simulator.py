from __future__ import annotations

from dataclasses import dataclass

import pytest

from simulator import run_simulation as module


@dataclass
class FakeResponse:
    payload: dict

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self.payload


class FakeClient:
    def __init__(self, base_url: str, timeout: float) -> None:
        self.assignment_index = 0

    def __enter__(self) -> "FakeClient":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None

    def post(self, path: str, json: dict) -> FakeResponse:
        if path == "/experiments":
            return FakeResponse({})
        if path == "/assign":
            self.assignment_index += 1
            return FakeResponse(
                {
                    "assignment_id": f"a{self.assignment_index}",
                    "variant": "new_feature",
                    "enabled": True,
                }
            )
        if path == "/reward":
            return FakeResponse({})
        raise AssertionError(f"unexpected path: {path}")


class FakeUUID:
    hex = "abcd1234abcd1234"


def test_run_simulation_rejects_zero_steps(tmp_path):
    with pytest.raises(ValueError, match="steps"):
        module.run_simulation("http://test", "ucb", "simple_good", 0, tmp_path)


def test_run_simulation_seed_reproduces_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(module.httpx, "Client", FakeClient)
    monkeypatch.setattr(module, "uuid4", lambda: FakeUUID())

    first = module.run_simulation("http://test", "ucb", "simple_good", 5, tmp_path / "one", seed=123)
    second = module.run_simulation("http://test", "ucb", "simple_good", 5, tmp_path / "two", seed=123)

    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
