from __future__ import annotations

from app.storage import SQLiteStorage, Storage


storage: Storage | None = None


def get_storage() -> Storage:
    global storage
    if storage is None:
        storage = SQLiteStorage()
    return storage
