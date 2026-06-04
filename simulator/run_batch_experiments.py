from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from app.schemas import ExperimentCreate
from app.services.assignment_service import AssignmentService
from app.services.experiment_service import ExperimentService
from app.services.reward_service import RewardService
from app.storage import InMemoryStorage
from simulator.env import make_environment


POLICIES_BY_ENVIRONMENT: dict[str, list[str]] = {
    "simple_good": ["fixed_ab", "ucb"],
    "simple_bad": ["fixed_ab", "ucb"],
    "dynamic_rewards": ["fixed_ab", "ucb"],
    "contextual": ["fixed_ab", "ucb", "linucb"],
}


def run_batch(output_dir: Path, steps: int = 5000, seeds: int = 20, seed_start: int = 0) -> list[Path]:
    if steps < 1:
        raise ValueError("steps must be greater than or equal to 1")
    if seeds < 2:
        raise ValueError("seeds must be greater than or equal to 2")

    output_dir.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict[str, str | int | float]] = []
    dynamic_rows: list[dict[str, str | int | float]] = []

    for seed in range(seed_start, seed_start + seeds):
        for environment_name, policies in POLICIES_BY_ENVIRONMENT.items():
            for policy in policies:
                run_row, period_rows = _run_one(seed, environment_name, policy, steps)
                run_rows.append(run_row)
                dynamic_rows.extend(period_rows)

    run_summary_path = output_dir / "multiseed_runs.csv"
    multiseed_summary_path = output_dir / "multiseed_summary.csv"
    dynamic_runs_path = output_dir / "dynamic_rewards_period_runs.csv"
    dynamic_summary_path = output_dir / "dynamic_rewards_period_summary.csv"

    _write_rows(run_summary_path, run_rows)
    _write_rows(multiseed_summary_path, _aggregate(run_rows, ["environment", "policy"]))
    _write_rows(dynamic_runs_path, dynamic_rows)
    _write_rows(dynamic_summary_path, _aggregate(dynamic_rows, ["policy", "period"]))
    return [run_summary_path, multiseed_summary_path, dynamic_runs_path, dynamic_summary_path]


def _run_one(seed: int, environment_name: str, policy: str, steps: int) -> tuple[dict[str, str | int | float], list[dict[str, str | int | float]]]:
    random.seed(seed)
    storage = InMemoryStorage()
    experiment_service = ExperimentService(storage)
    assignment_service = AssignmentService(storage)
    reward_service = RewardService(storage)
    env = make_environment(environment_name)
    experiment_id = f"{environment_name}_{policy}_seed_{seed}"
    variants = ["control", "new_feature"]

    cumulative_reward = 0
    cumulative_regret = 0.0
    optimal_choices = 0
    new_feature_choices = 0
    period_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "steps": 0.0,
            "cumulative_reward": 0.0,
            "cumulative_regret": 0.0,
            "optimal_choices": 0.0,
            "new_feature_choices": 0.0,
        }
    )

    experiment_service.create_experiment(
        ExperimentCreate(
            experiment_id=experiment_id,
            variants=variants,
            policy=policy,
            metric="conversion",
        )
    )

    for i in range(steps):
        user_id = f"user_{i}"
        context = env.context(i)
        assignment = assignment_service.assign(experiment_id, user_id, context)

        outcome = env.step(assignment.variant, i, context)
        reward_service.apply_reward(assignment.assignment_id, outcome.reward)

        regret = outcome.optimal_reward_probability - outcome.chosen_reward_probability
        is_optimal = int(assignment.variant == outcome.optimal_variant)
        is_new_feature = int(assignment.variant == "new_feature")
        cumulative_reward += outcome.reward
        cumulative_regret += regret
        optimal_choices += is_optimal
        new_feature_choices += is_new_feature

        if environment_name == "dynamic_rewards":
            period = "before_2500" if i < 2500 else "after_2500"
            stats = period_stats[period]
            stats["steps"] += 1
            stats["cumulative_reward"] += outcome.reward
            stats["cumulative_regret"] += regret
            stats["optimal_choices"] += is_optimal
            stats["new_feature_choices"] += is_new_feature

    run_row: dict[str, str | int | float] = {
        "seed": seed,
        "environment": environment_name,
        "policy": policy,
        "steps": steps,
        "cumulative_reward": cumulative_reward,
        "cumulative_regret": cumulative_regret,
        "optimal_action_share": optimal_choices / steps,
        "new_feature_share": new_feature_choices / steps,
    }

    period_rows: list[dict[str, str | int | float]] = []
    for period, stats in sorted(period_stats.items()):
        period_steps = int(stats["steps"])
        period_rows.append(
            {
                "seed": seed,
                "environment": environment_name,
                "policy": policy,
                "period": period,
                "steps": period_steps,
                "cumulative_reward": int(stats["cumulative_reward"]),
                "cumulative_regret": stats["cumulative_regret"],
                "optimal_action_share": stats["optimal_choices"] / period_steps,
                "new_feature_share": stats["new_feature_choices"] / period_steps,
            }
        )
    return run_row, period_rows


def _aggregate(rows: list[dict[str, str | int | float]], group_keys: list[str]) -> list[dict[str, str | int | float]]:
    grouped: dict[tuple[str, ...], list[dict[str, str | int | float]]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row[item]) for item in group_keys)
        grouped[key].append(row)

    metric_names = [
        "cumulative_reward",
        "cumulative_regret",
        "optimal_action_share",
        "new_feature_share",
    ]
    result: list[dict[str, str | int | float]] = []
    for key, group_rows in sorted(grouped.items()):
        summary: dict[str, str | int | float] = dict(zip(group_keys, key, strict=True))
        summary["runs"] = len(group_rows)
        for metric in metric_names:
            values = [float(row[metric]) for row in group_rows]
            avg = mean(values)
            ci95 = 1.96 * stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
            summary[f"{metric}_mean"] = round(avg, 4)
            summary[f"{metric}_ci95"] = round(ci95, 4)
        result.append(summary)
    return result


def _write_rows(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("simulator/output/batch"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    args = parser.parse_args()
    for path in run_batch(args.output_dir, args.steps, args.seeds, args.seed_start):
        print(path)


if __name__ == "__main__":
    main()
