"""The settings of each scheduling policy and the Batsched options they become.

A Config is one policy with its settings, independent of window and workload.
build_options turns it into the JSON that Batsched reads in one run, given the
files and the past intensities of the run's window (RunInputs).
"""

from dataclasses import dataclass

import numpy as np

from prepare_ccgrid27 import BUSY_WATTS

VARIANTS = {
    "EASY": "easy_bf",
    "EASY-CB": "greenfilling",
    "EASY-CC": "capacity_withholding",
    "EASY-CR": "green_window_scheduling",
    "CATS": "cats",
}


@dataclass(frozen=True)
class Config:
    """One policy with its settings. None means that the setting does not apply to the policy."""

    name: str
    policy: str
    forecast: str | None = None
    signal: str = "carbon"
    signal_alpha: float | None = None  # the weight of carbon in the joint signal, when signal is "joint"
    # EASY-CR and CATS
    delay_limit_s: int | None = None
    # EASY-CR
    score_idle_watts: int | None = None
    delay_price_lambda: float | None = None
    include_queue_delay: bool | None = None
    # EASY-CC
    withheld_nodes: int | None = None
    dirty_fraction: float | None = None
    plan_ahead: bool | None = None
    # EASY-CB
    backfill_reference: str | None = None
    smoothing_factor: float | None = None
    exempt_walltime_s: int | None = None

    @property
    def variant(self) -> str:
        return VARIANTS[self.policy]


@dataclass(frozen=True)
class RunInputs:
    """What the options take from the window. Paths are relative to experiments/."""

    trace: str  # the window alone, for known_future
    history: str  # the window with the day before it, for previous_day
    seven_day_history: str  # the means of the last seven days, for seven_day_mean
    past_means: dict[str, np.ndarray]  # by signal, the hourly means of the 28 days before the window


def build_options(config: Config, machine: str, inputs: RunInputs) -> dict | None:
    """The Batsched options of one run. EASY takes none."""
    if config.policy == "EASY":
        return None
    if config.policy == "EASY-CB":
        return build_easy_cb_options(config, inputs)
    if config.policy == "EASY-CC":
        return build_easy_cc_options(config, inputs)
    if config.policy == "EASY-CR":
        return build_easy_cr_options(config, machine, inputs)
    if config.policy == "CATS":
        return build_cats_options(config, inputs)
    raise ValueError(f"unknown policy {config.policy}")


def build_easy_cb_options(config: Config, inputs: RunInputs) -> dict:
    """The mean of the past day needs the day before the window. The moving average starts with the window."""
    if config.backfill_reference == "past_day_mean":
        reference = {"backfill_reference": "past_day_mean", "exempt_walltime_seconds": config.exempt_walltime_s}
        return build_trace_options(config, inputs.history, inputs) | reference | {"greenfilling_debug": False}
    smoothing = {"smoothing_factor": config.smoothing_factor}
    return build_trace_options(config, inputs.trace, inputs) | smoothing | {"greenfilling_debug": False}


def build_easy_cc_options(config: Config, inputs: RunInputs) -> dict:
    return build_trace_options(config, choose_forecast_trace(config, inputs), inputs) | {
        "forecast": name_batsched_forecast(config),
        "withheld_nodes": config.withheld_nodes,
        "dirty_fraction": config.dirty_fraction,
        "plan_ahead": config.plan_ahead,
    }


def build_easy_cr_options(config: Config, machine: str, inputs: RunInputs) -> dict:
    return (
        build_trace_options(config, choose_forecast_trace(config, inputs), inputs)
        | {
            "planning_horizon_seconds": config.delay_limit_s,
            "computing_watts": BUSY_WATTS[machine],
            "idle_watts": config.score_idle_watts,
            "green_window_scheduling_debug": True,
            "forecast": name_batsched_forecast(config),
            "heads_behind_displacement": "easy",
            "min_relative_gain": 0.0,
        }
        | build_delay_price_options(config, inputs)
    )


def build_delay_price_options(config: Config, inputs: RunInputs) -> dict:
    """The price is λ standard deviations of the signal that the policy schedules on, over the past 28 days."""
    if config.delay_price_lambda is None:
        return {}
    return {
        "delay_price": config.delay_price_lambda * float(read_past_decisions(config, inputs).std()),
        "include_queue_delay": config.include_queue_delay,
    }


def build_cats_options(config: Config, inputs: RunInputs) -> dict:
    """CATS reads a history file even when it knows the future."""
    return {
        "history_file": inputs.history if config.forecast == "known_future" else choose_forecast_trace(config, inputs),
        **build_signal_options(config, inputs),
        "max_delay_seconds": config.delay_limit_s,
        "forecast": name_batsched_forecast(config),
    }


def build_trace_options(config: Config, trace: str, inputs: RunInputs) -> dict:
    return {"intensity_trace": trace, "intensity_zone": "AS0", **build_signal_options(config, inputs)}


def build_signal_options(config: Config, inputs: RunInputs) -> dict:
    """The signal the policy schedules on. The joint one needs its weight and the deviations that make it unitless."""
    if config.signal != "joint":
        return {"signal": config.signal}
    return {
        "signal": "joint",
        "alpha": config.signal_alpha,
        "carbon_sigma": float(inputs.past_means["carbon"].std()),
        "water_sigma": float(inputs.past_means["water"].std()),
    }


def read_past_decisions(config: Config, inputs: RunInputs) -> np.ndarray:
    """The hourly means of the signal the policy schedules on, over the past 28 days."""
    if config.signal != "joint":
        return inputs.past_means[config.signal]
    return combine_signals(inputs.past_means["carbon"], inputs.past_means["water"], config.signal_alpha)


def combine_signals(carbon: np.ndarray, water: np.ndarray, alpha: float) -> np.ndarray:
    """The joint signal as Batsched builds it (joint_carbon_weight in decision_signal.hpp).

    It is alpha carbon / carbon_sigma + (1 - alpha) water / water_sigma, times the constant that makes the raw
    weights add up to one. A delay price must be in these units.
    """
    weight = alpha * water.std() / (alpha * water.std() + (1 - alpha) * carbon.std())
    return weight * carbon + (1 - weight) * water


def choose_forecast_trace(config: Config, inputs: RunInputs) -> str:
    traces = {
        "known_future": inputs.trace,
        "previous_day": inputs.history,
        "seven_day_mean": inputs.seven_day_history,
    }
    return traces[config.forecast]


def name_batsched_forecast(config: Config) -> str:
    """Batsched reads the seven-day means as if they were the previous day."""
    return "previous_day" if config.forecast == "seven_day_mean" else config.forecast
