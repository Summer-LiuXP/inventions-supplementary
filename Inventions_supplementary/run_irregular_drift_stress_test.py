"""adaptation Round-2 irregular-drift stress test.

The original synthetic trace alternates regimes every 504 h, exactly matching
the periodic-refresh guard. This script adds a prespecified stress test with
five fixed, heavy-tailed onset schedules. The schedules are generated before
the model runs, the same baseline noise seed is used in every schedule, and
all controls receive the same gradient-example budget as combined AE-RPA for a
given schedule/model-seed pair.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path
from temporal_protocol import trigger_records

import numpy as np
import pandas as pd

from run_adaptation_controls import (
    HORIZON,
    LOOKBACK,
    SEEDS,
    add_time_features,
    choose_gate,
    prepare_split,
    rpa_features,
)
from run_component_sensitivity_analysis import (
    dataframe_to_windows,
    paired_statistics,
    simulate_general,
    static_predictions,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
RESDIR = ROOT / "results"
RESDIR.mkdir(parents=True, exist_ok=True)

DATASET = "IrregularDrift"
SCHEDULE_SEEDS = [20261117, 20261118, 20261119, 20261120, 20261121]
BASELINE_SEED = 7
N_ROWS = 12000
TEST_START_ROW = 9600
MEDIAN_INTERVAL_HOURS = 420.0
LOGNORMAL_SIGMA = 0.65
MIN_INTERVAL_HOURS = 168
MAX_INTERVAL_HOURS = 1008
FIRST_ONSET_MIN_PHASE_HOURS = 96
FIRST_ONSET_MAX_PHASE_HOURS = 408
DETECTION_WINDOW_HOURS = 168
MODELS = [
    "Static RPA (gated)",
    "Local-update-only",
    "Periodic-refresh-only",
    "Drift-refresh-only",
    "AE-RPA combined",
]
MODE_BY_MODEL = {
    "Local-update-only": "local",
    "Periodic-refresh-only": "periodic",
    "Drift-refresh-only": "drift",
    "AE-RPA combined": "combined",
}


def generate_irregular_onsets(
    schedule_seed: int,
    n_rows: int = N_ROWS,
    test_start_row: int = TEST_START_ROW,
) -> list[int]:
    """Return prespecified regime onsets for one heavy-tailed schedule."""
    rng = np.random.default_rng(schedule_seed)
    phase = int(
        rng.integers(FIRST_ONSET_MIN_PHASE_HOURS, FIRST_ONSET_MAX_PHASE_HOURS + 1)
    )
    onset = test_start_row + phase
    onsets: list[int] = []
    while onset < n_rows:
        onsets.append(int(onset))
        interval = int(
            np.clip(
                round(rng.lognormal(math.log(MEDIAN_INTERVAL_HOURS), LOGNORMAL_SIGMA)),
                MIN_INTERVAL_HOURS,
                MAX_INTERVAL_HOURS,
            )
        )
        onset += interval
    return onsets


def make_irregular_drift(
    schedule_seed: int,
    n_rows: int = N_ROWS,
    baseline_seed: int = BASELINE_SEED,
) -> tuple[pd.DataFrame, list[int]]:
    """Generate the original equations with only the regime schedule changed."""
    rng = np.random.default_rng(baseline_seed)
    t = np.arange(n_rows)
    date = pd.date_range("2016-01-01", periods=n_rows, freq="h")
    daily = np.sin(2 * np.pi * t / 24)
    weekly = np.cos(2 * np.pi * t / (24 * 7))
    slow = np.sin(2 * np.pi * t / (24 * 60))
    signal = daily + 0.6 * weekly + 0.25 * rng.normal(size=n_rows)

    onsets = generate_irregular_onsets(schedule_seed, n_rows=n_rows)
    regime = np.ones(n_rows, dtype="float32")
    previous = 0
    polarity = 1.0
    for onset in onsets:
        regime[previous:onset] = polarity
        previous = onset
        polarity *= -1.0
    regime[previous:] = polarity

    hu = signal + 0.15 * rng.normal(size=n_rows)
    mu = 0.7 * signal + 0.4 * slow + 0.15 * rng.normal(size=n_rows)
    lu = -0.5 * signal + 0.3 * weekly + 0.15 * rng.normal(size=n_rows)
    base = 12 + 1.3 * slow + 0.2 * weekly
    ot = (
        base
        + 0.35 * np.roll(base, 24)
        + 1.9 * regime * np.roll(signal, 24)
        + 0.22 * rng.normal(size=n_rows)
    )
    ot[:24] = base[:24] + 1.9 * signal[:24] + 0.22 * rng.normal(size=24)

    frame = pd.DataFrame(
        {
            "date": date,
            "HUFL": hu,
            "HULL": hu * 0.45 + 0.1 * rng.normal(size=n_rows),
            "MUFL": mu,
            "MULL": mu * 0.45 + 0.1 * rng.normal(size=n_rows),
            "LUFL": lu,
            "LULL": lu * 0.45 + 0.1 * rng.normal(size=n_rows),
            "OT": ot.astype("float32"),
        }
    )
    frame = add_time_features(frame)
    return frame, onsets


def schedule_audit_rows() -> tuple[pd.DataFrame, dict[int, list[int]]]:
    rows: list[dict] = []
    onsets_by_schedule: dict[int, list[int]] = {}
    for schedule_seed in SCHEDULE_SEEDS:
        onsets = generate_irregular_onsets(schedule_seed)
        onsets_by_schedule[schedule_seed] = onsets
        previous = TEST_START_ROW
        for event_index, onset in enumerate(onsets, start=1):
            interval = onset - previous
            rows.append(
                {
                    "schedule_seed": schedule_seed,
                    "event_index": event_index,
                    "onset_row": onset,
                    "hours_since_previous": interval,
                    "hours_since_test_start": onset - TEST_START_ROW,
                    "interval_minus_504_h": interval - 504,
                    "interval_within_24_h_of_504": bool(abs(interval - 504) <= 24),
                    "baseline_noise_seed": BASELINE_SEED,
                }
            )
            previous = onset
    return pd.DataFrame(rows), onsets_by_schedule


def detection_rows(
    schedule_seed: int,
    model_seed: int,
    model: str,
    drift_steps: list[int],
    periodic_steps: list[int],
    absolute_rows: np.ndarray,
    switch_rows: list[int],
) -> tuple[list[dict], dict]:
    detected_rows = [
        int(absolute_rows[step])
        for step in drift_steps
        if step < len(absolute_rows)
    ]
    used_monitor_events: set[int] = set()
    event_rows: list[dict] = []

    for switch_index, switch_row in enumerate(switch_rows, start=1):
        candidates = [
            (event_index, detected_row - switch_row)
            for event_index, detected_row in enumerate(detected_rows)
            if event_index not in used_monitor_events
            and 0 <= detected_row - switch_row < DETECTION_WINDOW_HOURS
        ]
        if candidates:
            event_index, delay = min(candidates, key=lambda item: item[1])
            used_monitor_events.add(event_index)
            detected = True
        else:
            delay = None
            detected = False
        event_rows.append(
            {
                "schedule_seed": schedule_seed,
                "model_seed": model_seed,
                "model": model,
                "switch_index": switch_index,
                "switch_row": int(switch_row),
                "detected": detected,
                "detection_delay_hours": delay,
            }
        )

    false_monitor_events = len(set(range(len(detected_rows))) - used_monitor_events)
    delays = [
        row["detection_delay_hours"]
        for row in event_rows
        if row["detection_delay_hours"] is not None
    ]
    summary = {
        "schedule_seed": schedule_seed,
        "model_seed": model_seed,
        "model": model,
        "true_switches": len(switch_rows),
        "drift_events": len(detected_rows),
        "periodic_events": len(periodic_steps),
        "detected_switches": sum(bool(row["detected"]) for row in event_rows),
        "missed_switches": sum(not bool(row["detected"]) for row in event_rows),
        "false_monitor_events": false_monitor_events,
        "median_detection_delay_hours": (
            float(np.median(delays)) if delays else float("nan")
        ),
    }
    return event_rows, summary


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Holm step-down adjustment over the prespecified comparison family."""
    values = p_values.to_numpy(dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    m = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return pd.Series(adjusted, index=p_values.index)


def build_summary(
    metrics: pd.DataFrame,
    audit: pd.DataFrame,
    detection_by_run: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = (
        metrics.groupby(["dataset", "model"], as_index=False)
        .agg(
            n_runs=("pair_id", "nunique"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", lambda values: values.std(ddof=1)),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", lambda values: values.std(ddof=1)),
            MASE_mean=("MASE", "mean"),
            MASE_std=("MASE", lambda values: values.std(ddof=1)),
        )
        .sort_values("RMSE_mean")
    )
    audit_summary = (
        audit.groupby(["dataset", "model"], as_index=False)
        .agg(
            gradient_samples_mean=("gradient_samples", "mean"),
            gradient_samples_std=("gradient_samples", "std"),
            local_gradient_samples_mean=("local_gradient_samples", "mean"),
            cloud_gradient_samples_mean=("cloud_gradient_samples", "mean"),
            budget_equalizer_samples_mean=("budget_equalizer_samples", "mean"),
            drift_events_mean=("drift_events", "mean"),
            periodic_events_mean=("periodic_events", "mean"),
            parameter_updates_mean=("parameter_updates", "mean"),
        )
        .sort_values("model")
    )
    detection_summary = (
        detection_by_run.groupby(["dataset", "model"], as_index=False)
        .agg(
            n_runs=("pair_id", "nunique"),
            true_switches_mean=("true_switches", "mean"),
            detected_switches_mean=("detected_switches", "mean"),
            missed_switches_mean=("missed_switches", "mean"),
            false_monitor_events_mean=("false_monitor_events", "mean"),
            median_detection_delay_hours_mean=("median_detection_delay_hours", "mean"),
        )
    )
    detection_summary["detection_rate"] = (
        detection_summary["detected_switches_mean"]
        / detection_summary["true_switches_mean"]
    )
    audit_summary = audit_summary.merge(
        detection_summary,
        on=["dataset", "model"],
        how="left",
    )
    return summary, audit_summary


def build_comparisons(metrics: pd.DataFrame) -> pd.DataFrame:
    pivot = metrics.pivot(
        index="pair_id",
        columns="model",
        values="RMSE",
    )
    comparison_specs = [
        (
            "AE-RPA combined minus Periodic-refresh-only",
            "AE-RPA combined",
            "Periodic-refresh-only",
        ),
        (
            "Drift-refresh-only minus Periodic-refresh-only",
            "Drift-refresh-only",
            "Periodic-refresh-only",
        ),
        (
            "Periodic-refresh-only minus Local-update-only",
            "Periodic-refresh-only",
            "Local-update-only",
        ),
        (
            "AE-RPA combined minus Local-update-only",
            "AE-RPA combined",
            "Local-update-only",
        ),
        (
            "AE-RPA combined minus Drift-refresh-only",
            "AE-RPA combined",
            "Drift-refresh-only",
        ),
        (
            "AE-RPA combined minus Static RPA (gated)",
            "AE-RPA combined",
            "Static RPA (gated)",
        ),
    ]
    rows: list[dict] = []
    for label, left, right in comparison_specs:
        paired = pivot[[left, right]].dropna()
        rows.append(
            paired_statistics(
                DATASET,
                label,
                paired[left].to_numpy(),
                paired[right].to_numpy(),
                "reviewer2-round2-irregular-drift",
            )
        )
    comparisons = pd.DataFrame(rows)
    comparisons["paired_t_p_value_holm"] = holm_adjust(
        comparisons["paired_t_p_value"]
    )
    comparisons["wilcoxon_p_value_holm"] = holm_adjust(
        comparisons["wilcoxon_p_value"]
    )
    return comparisons


def make_figure(metrics: pd.DataFrame, comparisons: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_order = [
        "Static RPA (gated)",
        "Local-update-only",
        "Periodic-refresh-only",
        "Drift-refresh-only",
        "AE-RPA combined",
    ]
    short_labels = ["Static", "Local", "Periodic", "Drift", "Combined"]
    grouped = [
        metrics.loc[metrics["model"] == model, "RMSE"].to_numpy()
        for model in model_order
    ]
    pivot = metrics.pivot(
        index="pair_id",
        columns="model",
        values="RMSE",
    )
    difference = (
        pivot["AE-RPA combined"] - pivot["Periodic-refresh-only"]
    ).to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
    axes[0].boxplot(grouped, tick_labels=short_labels, widths=0.58)
    axes[0].set_ylabel("RMSE (degrees C)")
    axes[0].set_title("(a) Five irregular schedules x 20 seeds")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].hist(difference, bins=18, color="#6b7c93", edgecolor="white")
    axes[1].axvline(0, color="#b13a2f", linewidth=1.3)
    axes[1].set_xlabel("Combined minus periodic RMSE (degrees C)")
    axes[1].set_ylabel("Paired runs")
    axes[1].set_title("(b) Paired RMSE difference, n = 100")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        ROOT / "figures" / "irregular_drift_stress.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        ROOT / "figures" / "irregular_drift_stress.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def manifest(quick: bool) -> dict:
    code_path = Path(__file__).resolve()
    return {
        "dataset": DATASET,
        "purpose": "adaptation Round-2 irregular-drift stress test",
        "design": {
            "n_rows": N_ROWS,
            "test_start_row": TEST_START_ROW,
            "baseline_noise_seed": BASELINE_SEED,
            "schedule_seeds": SCHEDULE_SEEDS,
            "model_seeds": SEEDS,
            "schedule_count": len(SCHEDULE_SEEDS),
            "paired_runs_expected": len(SCHEDULE_SEEDS) * len(SEEDS),
            "interval_distribution": "lognormal",
            "median_interval_hours": MEDIAN_INTERVAL_HOURS,
            "lognormal_sigma": LOGNORMAL_SIGMA,
            "interval_clip_hours": [MIN_INTERVAL_HOURS, MAX_INTERVAL_HOURS],
            "first_onset_phase_hours": [
                FIRST_ONSET_MIN_PHASE_HOURS,
                FIRST_ONSET_MAX_PHASE_HOURS,
            ],
            "detection_window_hours": DETECTION_WINDOW_HOURS,
            "budget_matching": (
                "Each control receives the same total gradient-example budget "
                "as combined AE-RPA for the corresponding schedule/model seed."
            ),
        },
        "quick_run": quick,
        "script_sha256": hashlib.sha256(code_path.read_bytes()).hexdigest().upper(),
        "note": (
            "Schedule seeds are fixed before model evaluation. The baseline "
            "equations and noise seed are unchanged across schedules; only "
            "regime onset times differ."
        ),
    }


def run(quick: bool = False) -> None:
    schedule_seeds = SCHEDULE_SEEDS[:1] if quick else SCHEDULE_SEEDS
    model_seeds = SEEDS[:3] if quick else SEEDS
    schedule_rows, onsets_by_schedule = schedule_audit_rows()
    schedule_rows = schedule_rows[
        schedule_rows["schedule_seed"].isin(schedule_seeds)
    ].copy()
    schedule_rows.to_csv(
        RESDIR / "irregular_drift_schedules.csv",
        index=False,
    )

    metric_rows: list[dict] = []
    audit_rows: list[dict] = []
    detection_run_rows: list[dict] = []
    detection_event_rows: list[dict] = []
    triggers = []

    for schedule_seed in schedule_seeds:
        data_frame, onsets = make_irregular_drift(schedule_seed)
        data = dataframe_to_windows(data_frame, DATASET)
        base_split = prepare_split(data)
        switch_rows = onsets_by_schedule[schedule_seed]
        print(
            f"Running irregular schedule {schedule_seed}: onsets={onsets}",
            flush=True,
        )

        for model_seed in model_seeds:
            split = dict(base_split)
            split["embedding"] = rpa_features(split["xs"], seed=model_seed)
            split["gate"] = choose_gate(split)
            pair_id = schedule_seed * 10000 + model_seed

            y_true = split["target"][split["test_idx"]]
            static_prediction = static_predictions(split)
            static_error = static_prediction - y_true
            static_metrics = {
                "RMSE": math.sqrt(float(np.mean(static_error**2))),
                "MAE": float(np.mean(np.abs(static_error))),
                "MASE": float(np.mean(np.abs(static_error))) / split["mase_den"],
            }
            metric_rows.append(
                {
                    "dataset": DATASET,
                    "pair_id": pair_id,
                    "schedule_seed": schedule_seed,
                    "model_seed": model_seed,
                    "model": "Static RPA (gated)",
                    **static_metrics,
                }
            )

            combined_metrics, combined_audit, _, combined_drift, combined_periodic = (
                simulate_general(split, "combined")
            )
            target_budget = int(combined_audit["gradient_samples"])
            variants: dict[str, tuple[dict, dict, np.ndarray, list[int], list[int]]] = {
                "AE-RPA combined": (
                    combined_metrics,
                    combined_audit,
                    np.empty(0, dtype=float),
                    combined_drift,
                    combined_periodic,
                )
            }
            for label, mode in MODE_BY_MODEL.items():
                if label == "AE-RPA combined":
                    continue
                variants[label] = simulate_general(
                    split,
                    mode,
                    target_budget=target_budget,
                )

            issue_rows = split["test_idx"] + LOOKBACK - 1
            for label, (metrics, audit, _, drift_steps, periodic_steps) in variants.items():
                metric_rows.append(
                    {
                        "dataset": DATASET,
                        "pair_id": pair_id,
                        "schedule_seed": schedule_seed,
                        "model_seed": model_seed,
                        "model": label,
                        **metrics,
                    }
                )
                audit_rows.append(
                    {
                        "dataset": DATASET,
                        "pair_id": pair_id,
                        "schedule_seed": schedule_seed,
                        "model_seed": model_seed,
                        "model": label,
                        **audit,
                    }
                )
                triggers.extend(trigger_records(split["test_idx"], LOOKBACK, HORIZON, drift_steps, periodic_steps,
                                               schedule_seed=schedule_seed, model_seed=model_seed, model=label))
                if label in {"Drift-refresh-only", "AE-RPA combined"}:
                    events, summary = detection_rows(
                        schedule_seed,
                        model_seed,
                        label,
                        drift_steps,
                        periodic_steps,
                        issue_rows,
                        switch_rows,
                    )
                    detection_event_rows.extend(events)
                    detection_run_rows.append(
                        {
                            "dataset": DATASET,
                            "pair_id": pair_id,
                            "schedule_seed": schedule_seed,
                            "model_seed": model_seed,
                            **summary,
                        }
                    )
            print(
                f"  model seed {model_seed}: budget={target_budget} "
                f"combined_drift={len(combined_drift)} "
                f"combined_periodic={len(combined_periodic)}",
                flush=True,
            )

    metrics_df = pd.DataFrame(metric_rows)
    audit_df = pd.DataFrame(audit_rows)
    detection_by_run_df = pd.DataFrame(detection_run_rows)
    summary, audit_summary = build_summary(
        metrics_df,
        audit_df,
        detection_by_run_df,
    )
    comparisons = build_comparisons(metrics_df)
    schedule_level_summary = (
        metrics_df.groupby(
            ["dataset", "schedule_seed", "model"],
            as_index=False,
        )
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", lambda values: values.std(ddof=1)),
            MAE_mean=("MAE", "mean"),
            MASE_mean=("MASE", "mean"),
            n_model_seeds=("model_seed", "nunique"),
        )
        .sort_values(["schedule_seed", "RMSE_mean"])
    )

    metrics_df.to_csv(
        RESDIR / "irregular_drift_metrics.csv",
        index=False,
    )
    audit_df.to_csv(
        RESDIR / "irregular_drift_budget_audit.csv",
        index=False,
    )
    pd.DataFrame(triggers).to_csv(RESDIR / "irregular_drift_all_triggers.csv", index=False)
    detection_by_run_df.to_csv(
        RESDIR / "irregular_drift_detection_by_run.csv",
        index=False,
    )
    pd.DataFrame(detection_event_rows).to_csv(
        RESDIR / "irregular_drift_detection_events.csv",
        index=False,
    )
    summary.to_csv(
        RESDIR / "irregular_drift_summary.csv",
        index=False,
    )
    audit_summary.to_csv(
        RESDIR / "irregular_drift_audit_summary.csv",
        index=False,
    )
    schedule_level_summary.to_csv(
        RESDIR / "irregular_drift_schedule_summary.csv",
        index=False,
    )
    comparisons.to_csv(
        RESDIR / "irregular_drift_comparisons.csv",
        index=False,
    )
    with open(
        RESDIR / "irregular_drift_manifest.json",
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(manifest(quick), stream, indent=2)

    if not quick:
        make_figure(metrics_df, comparisons)

    print("\nSummary")
    print(summary.round(6).to_string(index=False))
    print("\nAudit summary")
    print(audit_summary.round(6).to_string(index=False))
    print("\nComparisons")
    print(comparisons.round(6).to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run one schedule and three model seeds for a smoke test.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(quick=parse_args().quick)
