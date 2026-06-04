from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def build_plots(input_csv: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(input_csv)
    paths: list[Path] = []

    paths.append(_line_plot(data, "step", "cumulative_reward", "Cumulative reward", output_dir / "cumulative_reward.png"))
    paths.append(_line_plot(data, "step", "cumulative_regret", "Cumulative regret", output_dir / "cumulative_regret.png"))
    paths.append(_traffic_share_plot(data, output_dir / "traffic_share.png"))
    paths.append(_mean_reward_plot(data, output_dir / "mean_reward_by_variant.png"))
    return paths


def _line_plot(data: pd.DataFrame, x_col: str, y_col: str, title: str, path: Path) -> Path:
    plt.figure(figsize=(10, 5))
    plt.plot(data[x_col], data[y_col])
    plt.title(title)
    plt.xlabel("Step")
    plt.ylabel(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def _traffic_share_plot(data: pd.DataFrame, path: Path) -> Path:
    shares = (
        pd.get_dummies(data["variant"])
        .expanding()
        .mean()
    )
    shares["step"] = data["step"]
    plt.figure(figsize=(10, 5))
    for variant in [column for column in shares.columns if column != "step"]:
        plt.plot(shares["step"], shares[variant], label=variant)
    plt.title("Traffic share")
    plt.xlabel("Step")
    plt.ylabel("Share")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def _mean_reward_plot(data: pd.DataFrame, path: Path) -> Path:
    plt.figure(figsize=(10, 5))
    for variant, group in data.groupby("variant"):
        cumulative_mean = group["reward"].expanding().mean()
        plt.plot(group["step"], cumulative_mean, label=variant)
    plt.title("Mean reward by variant")
    plt.xlabel("Step")
    plt.ylabel("Mean reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("simulator/output/plots"))
    args = parser.parse_args()
    for path in build_plots(args.input_csv, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
