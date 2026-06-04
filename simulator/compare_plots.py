from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CHANGE_POINT = 2500


def build_comparison_plots(input_dir: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = _load_runs(input_dir)
    paths: list[Path] = []

    for environment, group in data.groupby("environment", sort=True):
        paths.append(_traffic_share_plot(group, output_dir / f"{environment}_traffic_share.png", environment))
        paths.append(_reward_regret_plot(group, output_dir / f"{environment}_reward_regret.png", environment))
        if environment == "dynamic_rewards":
            paths.append(_reward_probability_plot(group, output_dir / f"{environment}_reward_probabilities.png"))

    summary = _summary(data)
    summary.to_csv(output_dir / "summary.csv", index=False)
    return paths


def _load_runs(input_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(input_dir.glob("*.csv")):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frames.append(frame)
    if not frames:
        raise ValueError(f"no csv files found in {input_dir}")
    return pd.concat(frames, ignore_index=True)


def _traffic_share_plot(data: pd.DataFrame, path: Path, environment: str) -> Path:
    plt.figure(figsize=(10, 5))
    for policy, policy_group in data.groupby("policy", sort=True):
        shares = pd.get_dummies(policy_group["variant"]).expanding().mean()
        shares["step"] = policy_group["step"].to_numpy()
        if "new_feature" in shares:
            plt.plot(shares["step"], shares["new_feature"], label=f"{policy}: new_feature")
    if environment == "dynamic_rewards":
        plt.axvline(CHANGE_POINT, color="black", linestyle="--", linewidth=1, label="change point")
    plt.title(f"Traffic share in {environment}")
    plt.xlabel("Step")
    plt.ylabel("New feature share")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def _reward_regret_plot(data: pd.DataFrame, path: Path, environment: str) -> Path:
    _, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for policy, policy_group in data.groupby("policy", sort=True):
        axes[0].plot(policy_group["step"], policy_group["cumulative_reward"], label=policy)
        axes[1].plot(policy_group["step"], policy_group["cumulative_regret"], label=policy)
    if environment == "dynamic_rewards":
        axes[0].axvline(CHANGE_POINT, color="black", linestyle="--", linewidth=1, label="change point")
        axes[1].axvline(CHANGE_POINT, color="black", linestyle="--", linewidth=1, label="change point")
    axes[0].set_title("Cumulative reward")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Reward")
    axes[1].set_title("Cumulative regret")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Regret")
    axes[0].legend()
    axes[1].legend()
    plt.suptitle(environment)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def _reward_probability_plot(data: pd.DataFrame, path: Path) -> Path:
    first_policy = sorted(data["policy"].unique())[0]
    group = data[data["policy"] == first_policy].sort_values("step")
    plt.figure(figsize=(10, 5))
    plt.plot(group["step"], group["control_reward_probability"], label="control")
    plt.plot(group["step"], group["new_feature_reward_probability"], label="new_feature")
    plt.axvline(CHANGE_POINT, color="black", linestyle="--", linewidth=1, label="change point")
    plt.title("True reward probabilities in dynamic_rewards")
    plt.xlabel("Step")
    plt.ylabel("Reward probability")
    plt.ylim(0, 0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def _summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (environment, policy), group in data.groupby(["environment", "policy"], sort=True):
        last = group.sort_values("step").iloc[-1]
        rows.append(
            {
                "environment": environment,
                "policy": policy,
                "cumulative_reward": int(last["cumulative_reward"]),
                "cumulative_regret": round(float(last["cumulative_regret"]), 4),
                "optimal_action_share": round(float(last["optimal_action_share"]), 4),
                "new_feature_share": round(float((group["variant"] == "new_feature").mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("simulator/output/comparison_plots"))
    args = parser.parse_args()
    for path in build_comparison_plots(args.input_dir, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
