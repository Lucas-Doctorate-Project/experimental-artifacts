"""Carbon/water decisions for the environmental scheduling policies.

Use prepare_native_decision with batsched's joint signal. The scheduler reads
both physical series. prepare_decision writes a separate, precomputed trace
for regression against a809cf3. Paths are relative to experiments/ or absolute.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prepare_victor_masters_final import (
    DAY, EXPERIMENTS, HOURS, IDLE_WATTS, MUSTANG, SCHEDULING_STEPS, SIGNALS, build_options,
    describe_delay_price, read_past_hourly_means, read_signals,
)

STEP = 900
HOURS_PAST = SCHEDULING_STEPS // 4


def past_means(window: dict) -> np.ndarray:
    """For the regional traces installed in intensities/. Keep factors paired."""
    return np.column_stack([read_past_hourly_means(window, s) for s in SIGNALS])


def checked_sigma(hourly: np.ndarray) -> float:
    sigma = float(hourly.std())
    if not np.isfinite(sigma) or sigma <= 1e-12 * max(1., float(np.max(np.abs(hourly)))):
        raise ValueError("constant or nearly constant decision signal")
    return sigma


@dataclass(frozen=True)
class Blend:
    alpha: float
    weight: float  # coefficient on raw carbon in the non-centred trace
    sigma: float   # past standard deviation in the very same units

    carbon_sigma: float | None = None
    water_sigma: float | None = None

    @classmethod
    def fit(cls, alpha: float, past: np.ndarray):
        """Only the preceding 28 days of hourly means enter the scale and price."""
        if not 0 <= alpha <= 1:
            raise ValueError("expected 0 <= alpha <= 1")
        if past.shape != (HOURS_PAST, 2) or not np.isfinite(past).all() or (past < 0).any():
            raise ValueError("expected 672 pairs of non-negative past hourly means")
        carbon, water = past.T
        if alpha in (0, 1):
            return cls(alpha, alpha, checked_sigma(carbon if alpha == 1 else water))
        c, w = checked_sigma(carbon), checked_sigma(water)
        weight = alpha * w / (alpha * w + (1 - alpha) * c)
        return cls(alpha, weight, checked_sigma(weight * carbon + (1 - weight) * water), c, w)

    @property
    def signal(self):
        return {0: "water", 1: "carbon"}.get(self.alpha, "mixed")

    def values(self, pairs: np.ndarray) -> np.ndarray:
        if self.alpha in (0, 1):
            return pairs[:, 0 if self.alpha == 1 else 1]
        return self.weight * pairs[:, 0] + (1 - self.weight) * pairs[:, 1]


def read_pairs(path: Path, first: int) -> np.ndarray:
    columns = read_signals(EXPERIMENTS / path)
    samples = len(columns["carbon"])
    expected = list(range(first, first + STEP * samples, STEP))
    if not samples or any(list(columns[s]) != expected for s in SIGNALS):
        raise ValueError(f"{path}: expected two aligned 15-minute series starting at {first}")
    pairs = np.array([list(columns[s].values()) for s in SIGNALS], dtype=float).T
    if not np.isfinite(pairs).all() or (pairs < 0).any():
        raise ValueError(f"{path}: invalid intensity")
    return pairs


def write_decision(path: Path, first: int, values: np.ndarray) -> None:
    """The carbon column transports an index. Only batsched reads this file."""
    with (EXPERIMENTS / path).open("x") as stream:
        stream.write("timestamp,zone,property,value\n")
        for i, value in enumerate(values):
            stream.write(f"{first + i * STEP},AS0,carbon_intensity,{float(value)!r}\n")


@dataclass(frozen=True)
class Decision:
    blend: Blend
    environmental_trace: Path
    trace: Path
    history: Path
    native: bool = False

    def policy(self, mechanism: str, forecast: str | None = None, *, smoothing: float = .5,
               withheld_nodes: int = 100, dirty_fraction: float = .25) -> tuple[dict, dict]:
        """Return describe_run settings and batsched options. EASY-CB observes the current signal."""
        if mechanism == "EASY-CB":
            if forecast is not None:
                raise ValueError("EASY-CB has no forecast")
        elif forecast not in ("known_future", "previous_day"):
            raise ValueError(f"unknown forecast {forecast}")

        if mechanism == "M1":
            settings = describe_delay_price(0.1, True, forecast, sigma="past")
        elif mechanism == "EASY-CR":
            settings = dict(policy=mechanism, variant="green_window_scheduling", forecast=forecast,
                            limit=HOURS[6], idle=IDLE_WATTS)
        elif mechanism == "CATS":
            settings = dict(policy=mechanism, variant="cats", forecast=forecast, limit=HOURS[6], idle=None)
        elif mechanism == "EASY-CC":
            settings = dict(policy=mechanism, variant="capacity_withholding", forecast=forecast,
                            limit=None, idle=None, nodes=withheld_nodes, fraction=dirty_fraction)
        elif mechanism == "EASY-CB":
            settings = dict(policy=mechanism, variant="greenfilling", forecast=None, limit=None, idle=None)
        else:
            raise ValueError(f"unknown mechanism {mechanism}")

        # The legacy 'alpha' setting is Greenfilling's EMA parameter. Only the
        # native JSON 'alpha' is the normalized carbon share of the joint signal.
        column = "water" if self.blend.alpha == 0 else "carbon"
        settings.update(workloads=MUSTANG, alpha=smoothing if mechanism == "EASY-CB" else None,
                        signal="joint" if self.native else column, score_signal=self.blend.signal,
                        signal_alpha=self.blend.alpha, signal_weight=self.blend.weight, signal_sigma=self.blend.sigma)
        options = build_options(settings, "mustang", str(self.trace), str(self.history), {})
        if self.native:
            options["alpha"] = self.blend.alpha
            if self.blend.signal == "mixed":
                options.update(carbon_sigma=self.blend.carbon_sigma, water_sigma=self.blend.water_sigma)
        return settings, options


def check_inputs(trace: Path, history: Path, past: np.ndarray) -> np.ndarray:
    physical = read_pairs(trace, 0)
    extended = read_pairs(history, -DAY)
    if not np.array_equal(physical, extended[DAY // STEP:]):
        raise ValueError(f"{history}: window differs from {trace}")
    if not np.array_equal(extended[:DAY // STEP].reshape(24, 4, 2).mean(1), past[-24:]):
        raise ValueError(f"{history}: yesterday differs from calibration history")
    return extended


def prepare_native_decision(trace: Path, history: Path, past: np.ndarray, alpha: float) -> Decision:
    """Calibrate on past hourly means. Batsched combines the two series at their original resolution."""
    blend = Blend.fit(alpha, past)
    check_inputs(trace, history, past)
    return Decision(blend, trace, trace, history, native=True)


def prepare_decision(trace: Path, history: Path, past: np.ndarray, alpha: float, folder: Path) -> Decision:
    """Use the physical trace's stem as window ID. History includes yesterday.

    Supply past means, physical trace and history from one factor set. The
    original trace remains the sole environmental_trace, even for a blend.
    """
    blend = Blend.fit(alpha, past)
    if blend.signal != "mixed":
        return Decision(blend, trace, trace, history)
    extended = check_inputs(trace, history, past)
    prefix = f"{trace.stem}_alpha{alpha}"
    future, previous = folder / f"{prefix}.csv", folder / f"{prefix}_history.csv"
    (EXPERIMENTS / folder).mkdir(parents=True, exist_ok=True)
    for path in (future, previous):
        if (EXPERIMENTS / path).exists():
            raise FileExistsError(path)
    values = blend.values(extended)
    write_decision(future, 0, values[DAY // STEP:])
    write_decision(previous, -DAY, values)
    return Decision(blend, trace, future, previous)
