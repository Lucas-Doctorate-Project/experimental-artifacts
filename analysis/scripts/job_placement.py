"""The cleanest moment for one job that is alone on the machine.

Time is counted in instants, the 15-minute steps of an intensity trace:

- arrival: the instant the job is submitted. Without shifting, it starts there;
- length: how many instants it runs;
- slack: how many instants it may wait after its arrival.

Power is constant while a job runs, so the footprint per kWh of a placement is
the mean intensity of the instants it runs in. Each finder takes many arrivals
at once and returns two arrays, with that mean for the job started at its
arrival and for its best placement.

The names of the two modes come from Sukprasert et al. (EuroSys 2024, Sec. 3.2):

- deferrable: the job starts later but runs without a pause, as under every
  policy except EASY-CP;
- interruptible: the job pauses and resumes at no cost before the same deadline,
  arrival + length + slack, as under EASY-CP.

Example: a job of 2 instants that may wait 2, under the intensities 10, 4, 10, 4.
Every deferrable start averages 7, so there is nothing to save. Interrupted, the
job runs in the two instants of 4.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def compute_mean_by_start(intensity: np.ndarray, length: int) -> np.ndarray:
    """Mean intensity of a job of this length, for every instant it could start in."""
    cumulative = np.concatenate(([0.0], np.cumsum(intensity)))
    return (cumulative[length:] - cumulative[:-length]) / length


def find_best_deferrable_placement(
    intensity: np.ndarray, arrivals: np.ndarray, length: int, slack: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean intensity at each arrival, and at the best start up to slack instants later."""
    mean_by_start = compute_mean_by_start(intensity, length)
    reachable = sliding_window_view(mean_by_start, slack + 1)[arrivals]
    return mean_by_start[arrivals], reachable.min(axis=1)


def find_best_interruptible_placement(
    intensity: np.ndarray, arrivals: np.ndarray, length: int, slack: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean intensity at each arrival, and over the cleanest instants before the deadline."""
    reachable = sliding_window_view(intensity, length + slack)[arrivals]
    cleanest = np.partition(reachable, length - 1, axis=1)[:, :length]
    return compute_mean_by_start(intensity, length)[arrivals], cleanest.mean(axis=1)


PLACEMENT_FINDERS = {
    "deferrable": find_best_deferrable_placement,
    "interruptible": find_best_interruptible_placement,
}
