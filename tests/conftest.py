from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_storage
from app.main import create_app
from app.storage import InMemoryStorage


@pytest.fixture
def storage() -> InMemoryStorage:
    return InMemoryStorage()


@pytest.fixture
def client(storage: InMemoryStorage) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    return TestClient(app)
