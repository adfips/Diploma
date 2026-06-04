from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any

from app.models import Assignment, Experiment, HistoryEvent, LinUCBState, Reward, VariantStats


def _dt_to_str(value: datetime) -> str:
    return value.isoformat()


def _dt_from_str(value: str) -> datetime:
    return datetime.fromisoformat(value)


class Storage(ABC):
    @abstractmethod
    def create_experiment(self, experiment: Experiment) -> None: ...

    @abstractmethod
    def get_experiment(self, experiment_id: str) -> Experiment | None: ...

    @abstractmethod
    def update_experiment_status(self, experiment_id: str, status: str) -> Experiment: ...

    @abstractmethod
    def list_stats(self, experiment_id: str) -> list[VariantStats]: ...

    @abstractmethod
    def get_stats(self, experiment_id: str, variant: str) -> VariantStats | None: ...

    @abstractmethod
    def upsert_stats(self, stats: VariantStats) -> None: ...

    @abstractmethod
    def create_assignment(self, assignment: Assignment) -> None: ...

    @abstractmethod
    def get_or_create_assignment(self, assignment: Assignment) -> tuple[Assignment, bool]: ...

    @abstractmethod
    def get_assignment(self, assignment_id: str) -> Assignment | None: ...

    @abstractmethod
    def get_assignment_for_user(self, experiment_id: str, user_id: str) -> Assignment | None: ...

    @abstractmethod
    def create_reward(self, reward: Reward) -> None: ...

    @abstractmethod
    def has_reward(self, assignment_id: str) -> bool: ...

    @abstractmethod
    def record_show(self, experiment_id: str, variant: str) -> VariantStats: ...

    @abstractmethod
    def record_reward(self, reward: Reward, experiment_id: str, variant: str) -> VariantStats: ...

    @abstractmethod
    def append_history(self, event: HistoryEvent) -> None: ...

    @abstractmethod
    def list_history(self, experiment_id: str) -> list[HistoryEvent]: ...

    @abstractmethod
    def get_linucb_state(self, experiment_id: str, variant: str) -> LinUCBState | None: ...

    @abstractmethod
    def upsert_linucb_state(self, state: LinUCBState) -> None: ...


class InMemoryStorage(Storage):
    def __init__(self) -> None:
        self.experiments: dict[str, Experiment] = {}
        self.assignments: dict[str, Assignment] = {}
        self.rewards: dict[str, Reward] = {}
        self.stats: dict[tuple[str, str], VariantStats] = {}
        self.history: list[HistoryEvent] = []
        self.linucb_state: dict[tuple[str, str], LinUCBState] = {}
        self.lock = RLock()

    def create_experiment(self, experiment: Experiment) -> None:
        with self.lock:
            if experiment.experiment_id in self.experiments:
                raise ValueError("experiment already exists")
            self.experiments[experiment.experiment_id] = deepcopy(experiment)
            for variant in experiment.variants:
                self.stats[(experiment.experiment_id, variant)] = VariantStats(experiment.experiment_id, variant)

    def get_experiment(self, experiment_id: str) -> Experiment | None:
        with self.lock:
            experiment = self.experiments.get(experiment_id)
            return deepcopy(experiment) if experiment else None

    def update_experiment_status(self, experiment_id: str, status: str) -> Experiment:
        with self.lock:
            experiment = self.experiments.get(experiment_id)
            if experiment is None:
                raise LookupError("experiment not found")
            experiment.status = status
            return deepcopy(experiment)

    def list_stats(self, experiment_id: str) -> list[VariantStats]:
        with self.lock:
            experiment = self.experiments.get(experiment_id)
            if experiment is None:
                return []
            return [
                deepcopy(self.stats[(experiment_id, variant)])
                for variant in experiment.variants
                if (experiment_id, variant) in self.stats
            ]

    def get_stats(self, experiment_id: str, variant: str) -> VariantStats | None:
        with self.lock:
            stats = self.stats.get((experiment_id, variant))
            return deepcopy(stats) if stats else None

    def upsert_stats(self, stats: VariantStats) -> None:
        with self.lock:
            self.stats[(stats.experiment_id, stats.variant)] = deepcopy(stats)

    def create_assignment(self, assignment: Assignment) -> None:
        with self.lock:
            self.assignments[assignment.assignment_id] = deepcopy(assignment)

    def get_or_create_assignment(self, assignment: Assignment) -> tuple[Assignment, bool]:
        with self.lock:
            existing = self.get_assignment_for_user(assignment.experiment_id, assignment.user_id)
            if existing is not None:
                return existing, False
            self.assignments[assignment.assignment_id] = deepcopy(assignment)
            return deepcopy(assignment), True

    def get_assignment(self, assignment_id: str) -> Assignment | None:
        with self.lock:
            assignment = self.assignments.get(assignment_id)
            return deepcopy(assignment) if assignment else None

    def get_assignment_for_user(self, experiment_id: str, user_id: str) -> Assignment | None:
        with self.lock:
            matches = [
                assignment
                for assignment in self.assignments.values()
                if assignment.experiment_id == experiment_id and assignment.user_id == user_id
            ]
            if not matches:
                return None
            return deepcopy(sorted(matches, key=lambda item: item.timestamp)[0])

    def create_reward(self, reward: Reward) -> None:
        with self.lock:
            if reward.assignment_id in self.rewards:
                raise ValueError("reward already exists for assignment")
            self.rewards[reward.assignment_id] = deepcopy(reward)

    def has_reward(self, assignment_id: str) -> bool:
        with self.lock:
            return assignment_id in self.rewards

    def record_show(self, experiment_id: str, variant: str) -> VariantStats:
        with self.lock:
            stats = self.stats.get((experiment_id, variant))
            if stats is None:
                raise LookupError("variant stats not found")
            stats.shows += 1
            stats.mean_reward = stats.rewards / stats.shows if stats.shows else 0.0
            return deepcopy(stats)

    def record_reward(self, reward: Reward, experiment_id: str, variant: str) -> VariantStats:
        with self.lock:
            if reward.assignment_id in self.rewards:
                raise ValueError("reward already exists for assignment")
            stats = self.stats.get((experiment_id, variant))
            if stats is None:
                raise LookupError("variant stats not found")
            self.rewards[reward.assignment_id] = deepcopy(reward)
            stats.rewards += reward.reward
            stats.mean_reward = stats.rewards / stats.shows if stats.shows else 0.0
            return deepcopy(stats)

    def append_history(self, event: HistoryEvent) -> None:
        with self.lock:
            self.history.append(deepcopy(event))

    def list_history(self, experiment_id: str) -> list[HistoryEvent]:
        with self.lock:
            return [deepcopy(event) for event in self.history if event.experiment_id == experiment_id]

    def get_linucb_state(self, experiment_id: str, variant: str) -> LinUCBState | None:
        with self.lock:
            state = self.linucb_state.get((experiment_id, variant))
            return deepcopy(state) if state else None

    def upsert_linucb_state(self, state: LinUCBState) -> None:
        with self.lock:
            self.linucb_state[(state.experiment_id, state.variant)] = deepcopy(state)


class SQLiteStorage(Storage):
    def __init__(self, db_path: str | Path = "bandit_rollout.sqlite3") -> None:
        self.db_path = str(db_path)
        self.lock = RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self.lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    variants TEXT NOT NULL,
                    policy TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    policy_config TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assignments (
                    assignment_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    variant TEXT NOT NULL,
                    enabled INTEGER NOT NULL,
                    context TEXT,
                    timestamp TEXT NOT NULL,
                    UNIQUE(experiment_id, user_id)
                );
                CREATE TABLE IF NOT EXISTS rewards (
                    assignment_id TEXT PRIMARY KEY,
                    reward INTEGER NOT NULL,
                    timestamp TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS variant_stats (
                    experiment_id TEXT NOT NULL,
                    variant TEXT NOT NULL,
                    shows INTEGER NOT NULL,
                    rewards REAL NOT NULL,
                    mean_reward REAL NOT NULL,
                    ucb_value REAL NOT NULL,
                    PRIMARY KEY (experiment_id, variant)
                );
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    assignment_id TEXT NOT NULL,
                    variant TEXT NOT NULL,
                    reward INTEGER NOT NULL,
                    policy TEXT NOT NULL,
                    context TEXT,
                    mean_reward REAL NOT NULL,
                    ucb_value REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS linucb_state (
                    experiment_id TEXT NOT NULL,
                    variant TEXT NOT NULL,
                    feature_names TEXT NOT NULL,
                    a_matrix TEXT NOT NULL,
                    b_vector TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, variant)
                );
                """
            )

    def create_experiment(self, experiment: Experiment) -> None:
        with self.lock, self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO experiments
                    (experiment_id, variants, policy, metric, status, created_at, policy_config)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        experiment.experiment_id,
                        json.dumps(experiment.variants),
                        experiment.policy,
                        experiment.metric,
                        experiment.status,
                        _dt_to_str(experiment.created_at),
                        json.dumps(experiment.policy_config),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("experiment already exists") from exc
            for variant in experiment.variants:
                conn.execute(
                    """
                    INSERT INTO variant_stats
                    (experiment_id, variant, shows, rewards, mean_reward, ucb_value)
                    VALUES (?, ?, 0, 0, 0, 0)
                    """,
                    (experiment.experiment_id, variant),
                )

    def get_experiment(self, experiment_id: str) -> Experiment | None:
        with self.lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
        if row is None:
            return None
        return Experiment(
            experiment_id=row["experiment_id"],
            variants=json.loads(row["variants"]),
            policy=row["policy"],
            metric=row["metric"],
            created_at=_dt_from_str(row["created_at"]),
            status=row["status"],
            policy_config=json.loads(row["policy_config"]),
        )

    def update_experiment_status(self, experiment_id: str, status: str) -> Experiment:
        with self.lock, self._connect() as conn:
            with conn:
                cursor = conn.execute(
                    "UPDATE experiments SET status = ? WHERE experiment_id = ?",
                    (status, experiment_id),
                )
                if cursor.rowcount == 0:
                    raise LookupError("experiment not found")
                row = conn.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
        return Experiment(
            experiment_id=row["experiment_id"],
            variants=json.loads(row["variants"]),
            policy=row["policy"],
            metric=row["metric"],
            created_at=_dt_from_str(row["created_at"]),
            status=row["status"],
            policy_config=json.loads(row["policy_config"]),
        )

    def list_stats(self, experiment_id: str) -> list[VariantStats]:
        with self.lock, self._connect() as conn:
            experiment = self.get_experiment(experiment_id)
            if experiment is None:
                return []
            rows = conn.execute(
                "SELECT * FROM variant_stats WHERE experiment_id = ?", (experiment_id,)
            ).fetchall()
        by_variant = {row["variant"]: self._row_to_stats(row) for row in rows}
        return [by_variant[variant] for variant in experiment.variants if variant in by_variant]

    def get_stats(self, experiment_id: str, variant: str) -> VariantStats | None:
        with self.lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM variant_stats WHERE experiment_id = ? AND variant = ?", (experiment_id, variant)
            ).fetchone()
        return self._row_to_stats(row) if row else None

    def upsert_stats(self, stats: VariantStats) -> None:
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO variant_stats
                (experiment_id, variant, shows, rewards, mean_reward, ucb_value)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id, variant) DO UPDATE SET
                    shows = excluded.shows,
                    rewards = excluded.rewards,
                    mean_reward = excluded.mean_reward,
                    ucb_value = excluded.ucb_value
                """,
                (stats.experiment_id, stats.variant, stats.shows, stats.rewards, stats.mean_reward, stats.ucb_value),
            )

    def create_assignment(self, assignment: Assignment) -> None:
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO assignments
                (assignment_id, experiment_id, user_id, variant, enabled, context, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    assignment.assignment_id,
                    assignment.experiment_id,
                    assignment.user_id,
                    assignment.variant,
                    int(assignment.enabled),
                    json.dumps(assignment.context) if assignment.context is not None else None,
                    _dt_to_str(assignment.timestamp),
                ),
            )

    def get_or_create_assignment(self, assignment: Assignment) -> tuple[Assignment, bool]:
        with self.lock, self._connect() as conn:
            with conn:
                row = conn.execute(
                    """
                    SELECT * FROM assignments
                    WHERE experiment_id = ? AND user_id = ?
                    ORDER BY timestamp ASC LIMIT 1
                    """,
                    (assignment.experiment_id, assignment.user_id),
                ).fetchone()
                if row is not None:
                    return self._row_to_assignment(row), False

                try:
                    conn.execute(
                        """
                        INSERT INTO assignments
                        (assignment_id, experiment_id, user_id, variant, enabled, context, timestamp)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            assignment.assignment_id,
                            assignment.experiment_id,
                            assignment.user_id,
                            assignment.variant,
                            int(assignment.enabled),
                            json.dumps(assignment.context) if assignment.context is not None else None,
                            _dt_to_str(assignment.timestamp),
                        ),
                    )
                except sqlite3.IntegrityError:
                    row = conn.execute(
                        """
                        SELECT * FROM assignments
                        WHERE experiment_id = ? AND user_id = ?
                        ORDER BY timestamp ASC LIMIT 1
                        """,
                        (assignment.experiment_id, assignment.user_id),
                    ).fetchone()
                    if row is None:
                        raise
                    return self._row_to_assignment(row), False
                return assignment, True

    def get_assignment(self, assignment_id: str) -> Assignment | None:
        with self.lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM assignments WHERE assignment_id = ?", (assignment_id,)).fetchone()
        return self._row_to_assignment(row) if row else None

    def get_assignment_for_user(self, experiment_id: str, user_id: str) -> Assignment | None:
        with self.lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM assignments
                WHERE experiment_id = ? AND user_id = ?
                ORDER BY timestamp ASC LIMIT 1
                """,
                (experiment_id, user_id),
            ).fetchone()
        return self._row_to_assignment(row) if row else None

    def create_reward(self, reward: Reward) -> None:
        with self.lock, self._connect() as conn:
            try:
                conn.execute(
                    "INSERT INTO rewards (assignment_id, reward, timestamp) VALUES (?, ?, ?)",
                    (reward.assignment_id, reward.reward, _dt_to_str(reward.timestamp)),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("reward already exists for assignment") from exc

    def has_reward(self, assignment_id: str) -> bool:
        with self.lock, self._connect() as conn:
            row = conn.execute("SELECT 1 FROM rewards WHERE assignment_id = ?", (assignment_id,)).fetchone()
        return row is not None

    def record_show(self, experiment_id: str, variant: str) -> VariantStats:
        with self.lock, self._connect() as conn:
            with conn:
                cursor = conn.execute(
                    """
                    UPDATE variant_stats
                    SET shows = shows + 1,
                        mean_reward = CASE
                            WHEN shows + 1 > 0 THEN rewards / (shows + 1)
                            ELSE 0
                        END
                    WHERE experiment_id = ? AND variant = ?
                    """,
                    (experiment_id, variant),
                )
                if cursor.rowcount == 0:
                    raise LookupError("variant stats not found")
                row = conn.execute(
                    "SELECT * FROM variant_stats WHERE experiment_id = ? AND variant = ?",
                    (experiment_id, variant),
                ).fetchone()
        return self._row_to_stats(row)

    def record_reward(self, reward: Reward, experiment_id: str, variant: str) -> VariantStats:
        with self.lock, self._connect() as conn:
            with conn:
                try:
                    conn.execute(
                        "INSERT INTO rewards (assignment_id, reward, timestamp) VALUES (?, ?, ?)",
                        (reward.assignment_id, reward.reward, _dt_to_str(reward.timestamp)),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValueError("reward already exists for assignment") from exc

                cursor = conn.execute(
                    """
                    UPDATE variant_stats
                    SET rewards = rewards + ?,
                        mean_reward = CASE
                            WHEN shows > 0 THEN (rewards + ?) / shows
                            ELSE 0
                        END
                    WHERE experiment_id = ? AND variant = ?
                    """,
                    (reward.reward, reward.reward, experiment_id, variant),
                )
                if cursor.rowcount == 0:
                    raise LookupError("variant stats not found")
                row = conn.execute(
                    "SELECT * FROM variant_stats WHERE experiment_id = ? AND variant = ?",
                    (experiment_id, variant),
                ).fetchone()
        return self._row_to_stats(row)

    def append_history(self, event: HistoryEvent) -> None:
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO history
                (timestamp, experiment_id, user_id, assignment_id, variant, reward, policy, context, mean_reward, ucb_value)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _dt_to_str(event.timestamp),
                    event.experiment_id,
                    event.user_id,
                    event.assignment_id,
                    event.variant,
                    event.reward,
                    event.policy,
                    json.dumps(event.context) if event.context is not None else None,
                    event.mean_reward,
                    event.ucb_value,
                ),
            )

    def list_history(self, experiment_id: str) -> list[HistoryEvent]:
        with self.lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM history WHERE experiment_id = ? ORDER BY timestamp ASC, id ASC", (experiment_id,)
            ).fetchall()
        return [self._row_to_history(row) for row in rows]

    def get_linucb_state(self, experiment_id: str, variant: str) -> LinUCBState | None:
        with self.lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM linucb_state WHERE experiment_id = ? AND variant = ?", (experiment_id, variant)
            ).fetchone()
        if row is None:
            return None
        return LinUCBState(
            experiment_id=row["experiment_id"],
            variant=row["variant"],
            feature_names=json.loads(row["feature_names"]),
            a_matrix=json.loads(row["a_matrix"]),
            b_vector=json.loads(row["b_vector"]),
        )

    def upsert_linucb_state(self, state: LinUCBState) -> None:
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO linucb_state
                (experiment_id, variant, feature_names, a_matrix, b_vector)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id, variant) DO UPDATE SET
                    feature_names = excluded.feature_names,
                    a_matrix = excluded.a_matrix,
                    b_vector = excluded.b_vector
                """,
                (
                    state.experiment_id,
                    state.variant,
                    json.dumps(state.feature_names),
                    json.dumps(state.a_matrix),
                    json.dumps(state.b_vector),
                ),
            )

    @staticmethod
    def _row_to_stats(row: sqlite3.Row) -> VariantStats:
        return VariantStats(
            experiment_id=row["experiment_id"],
            variant=row["variant"],
            shows=row["shows"],
            rewards=row["rewards"],
            mean_reward=row["mean_reward"],
            ucb_value=row["ucb_value"],
        )

    @staticmethod
    def _row_to_assignment(row: sqlite3.Row) -> Assignment:
        return Assignment(
            assignment_id=row["assignment_id"],
            experiment_id=row["experiment_id"],
            user_id=row["user_id"],
            variant=row["variant"],
            enabled=bool(row["enabled"]),
            context=json.loads(row["context"]) if row["context"] else None,
            timestamp=_dt_from_str(row["timestamp"]),
        )

    @staticmethod
    def _row_to_history(row: sqlite3.Row) -> HistoryEvent:
        return HistoryEvent(
            timestamp=_dt_from_str(row["timestamp"]),
            experiment_id=row["experiment_id"],
            user_id=row["user_id"],
            assignment_id=row["assignment_id"],
            variant=row["variant"],
            reward=row["reward"],
            policy=row["policy"],
            context=json.loads(row["context"]) if row["context"] else None,
            mean_reward=row["mean_reward"],
            ucb_value=row["ucb_value"],
        )
