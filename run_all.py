#!/usr/bin/env python3
"""One-command reproduction entry point for the capstone project.

The script reruns the controlled CIFAR-10 and BloodMNIST experiments, refreshes
the canonical analysis artifacts, and regenerates the paper figures from the
saved result snapshots. Waterbirds is rerun only when the local raw dataset is
present. Optional legacy illustrative figures are only generated when explicitly
requested.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
WATERBIRDS_ROOT = PROJECT_ROOT / "dataset/raw_data/waterbirds"


def command_label(command: list[str]) -> str:
    return " ".join(command)


def run_step(command: list[str], *, dry_run: bool) -> None:
    print(f"\n[run_all] {command_label(command)}", flush=True)
    if dry_run:
        return
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def run_optional_step(command: list[str], *, dry_run: bool) -> None:
    print(f"\n[run_all] {command_label(command)}", flush=True)
    if dry_run:
        return
    try:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    except subprocess.CalledProcessError as exc:
        print(
            f"[run_all] warning: optional step failed with exit code {exc.returncode}; "
            "continuing with the remaining pipeline.",
            flush=True,
        )


def waterbirds_available() -> bool:
    return WATERBIRDS_ROOT.exists() and (WATERBIRDS_ROOT / "metadata.csv").exists()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full capstone reproduction pipeline.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing them.")
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Regenerate analyses and figures from existing saved result snapshots only.",
    )
    parser.add_argument(
        "--include-illustrative",
        action="store_true",
        help="Also run the optional legacy illustrative figure script.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    py = sys.executable

    print("[run_all] Starting capstone reproduction pipeline.", flush=True)
    if waterbirds_available():
        print(f"[run_all] Waterbirds data found at {WATERBIRDS_ROOT.relative_to(PROJECT_ROOT)}.")
    else:
        print(
            "[run_all] Waterbirds raw data was not found at "
            "dataset/raw_data/waterbirds/metadata.csv. Full Waterbirds reruns will be skipped; "
            "the pipeline will use the included pre-computed Waterbirds summaries for analysis and figures.",
            flush=True,
        )

    if not args.skip_experiments:
        run_step(
            [
                py,
                "code/main_codes/experiment_runner.py",
                "--datasets",
                "cifar10",
                "--train-size",
                "300",
                "--test-size",
                "150",
                "--probe-epochs",
                "8",
                "--trials",
                "2",
                "--max-feature-dims",
                "128",
                "--output-dir",
                "outputs/results/controlled/results_cifar10",
            ],
            dry_run=args.dry_run,
        )
        run_step(
            [
                py,
                "code/main_codes/experiment_runner.py",
                "--datasets",
                "bloodmnist",
                "--train-size",
                "300",
                "--test-size",
                "150",
                "--probe-epochs",
                "8",
                "--trials",
                "2",
                "--max-feature-dims",
                "128",
                "--bloodmnist-root",
                "dataset/raw_data/bloodmnist",
                "--output-dir",
                "outputs/results/controlled/results_bloodmnist",
            ],
            dry_run=args.dry_run,
        )
        if waterbirds_available():
            run_step(
                [
                    py,
                    "code/main_codes/experiment_runner.py",
                    "--datasets",
                    "waterbirds",
                    "--waterbirds-root",
                    "dataset/raw_data/waterbirds",
                    "--train-size",
                    "300",
                    "--test-size",
                    "150",
                    "--probe-epochs",
                    "8",
                    "--trials",
                    "2",
                    "--max-feature-dims",
                    "128",
                    "--output-dir",
                    "outputs/results/waterbirds/results_waterbirds",
                ],
                dry_run=args.dry_run,
            )

    run_step([py, "code/visualizations/code/analysis_visualizations.py"], dry_run=args.dry_run)
    run_step([py, "code/visualizations/code/waterbirds_detailed_analysis.py"], dry_run=args.dry_run)
    if args.include_illustrative:
        run_optional_step([py, "code/visualizations/code/illustrative_figures.py"], dry_run=args.dry_run)

    print("\n[run_all] Pipeline completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
