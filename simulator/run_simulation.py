from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from uuid import uuid4

import httpx

from simulator.env import make_environment


def run_simulation(
    base_url: str,
    policy: str,
    environment_name: str,
    steps: int,
    output_dir: Path,
    seed: int | None = None,
) -> Path:
    if steps < 1:
        raise ValueError("steps must be greater than or equal to 1")
    if seed is not None:
        random.seed(seed)

    env = make_environment(environment_name)
    experiment_id = f"{environment_name}_{policy}_{uuid4().hex[:8]}"
    variants = ["control", "new_feature"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{experiment_id}.csv"

    with httpx.Client(base_url=base_url, timeout=10.0) as client:
        client.post(
            "/experiments",
            json={
                "experiment_id": experiment_id,
                "variants": variants,
                "policy": policy,
                "metric": "conversion",
            },
        ).raise_for_status()

        cumulative_reward = 0
        cumulative_regret = 0.0
        optimal_choices = 0
        rows = []

        for i in range(steps):
            user_id = f"user_{i}"
            context = env.context(i)
            assign_payload = {"experiment_id": experiment_id, "user_id": user_id}
            if context is not None:
                assign_payload["context"] = context
            assigned = client.post("/assign", json=assign_payload)
            assigned.raise_for_status()
            assignment = assigned.json()

            outcome = env.step(assignment["variant"], i, context)
            reward_response = client.post(
                "/reward",
                json={"assignment_id": assignment["assignment_id"], "reward": outcome.reward},
            )
            reward_response.raise_for_status()

            cumulative_reward += outcome.reward
            cumulative_regret += outcome.optimal_reward_probability - outcome.chosen_reward_probability
            optimal_choices += int(assignment["variant"] == outcome.optimal_variant)
            rows.append(
                {
                    "step": i + 1,
                    "experiment_id": experiment_id,
                    "policy": policy,
                    "environment": environment_name,
                    "user_id": user_id,
                    "variant": assignment["variant"],
                    "reward": outcome.reward,
                    "control_reward_probability": outcome.reward_probabilities["control"],
                    "new_feature_reward_probability": outcome.reward_probabilities["new_feature"],
                    "chosen_reward_probability": outcome.chosen_reward_probability,
                    "optimal_reward_probability": outcome.optimal_reward_probability,
                    "cumulative_reward": cumulative_reward,
                    "cumulative_regret": cumulative_regret,
                    "optimal_action_share": optimal_choices / (i + 1),
                }
            )

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--policy", choices=["fixed_ab", "ucb", "linucb"], default="ucb")
    parser.add_argument(
        "--environment",
        choices=["simple_good", "simple_bad", "dynamic_rewards", "contextual"],
        default="simple_good",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path("simulator/output"))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    path = run_simulation(args.base_url, args.policy, args.environment, args.steps, args.output_dir, args.seed)
    print(path)


if __name__ == "__main__":
    main()
