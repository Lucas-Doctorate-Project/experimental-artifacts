"""Prepare victor-masters-final-m1-past-sigma: M1 priced on the σ of the past, with both forecasts.

M1 prices each hour of delay at λ σ, σ the standard deviation of the hourly carbon intensity. In
victor-masters-final, σ is that of the window's own 28 days, which only the known-future forecast may know.
Here σ is that of the 28 days before the window starts (read_past_hourly_means), with both forecasts, so the
two differ only in the forecast and λ means the same in both. The known-future runs with the window's σ stay
in victor-masters-final, as the regression against m1-sweep and the sensitivity to σ.

Mustang workloads, 36 windows, carbon, EASY-CR 6 h with the queue term at the λ of DELAY_PRICE_SETTINGS:
4 configurations, 288 runs. An increment of victor-masters-final: its runs read that campaign's history
files and are paired with its EASY runs, so it has no EASY of its own. Evaluate both together:

    python analysis/scripts/evaluation_metrics.py \\
      experiments/victor-masters-final.toml analysis/outputs/victor-masters-final /tmp/evaluation \\
      --increment experiments/victor-masters-final-m1-past-sigma.toml \\
        analysis/outputs/victor-masters-final-m1-past-sigma

Writes victor-masters-final-m1-past-sigma.toml, its pilot (one window) and
options/victor-masters-final-m1-past-sigma/, including runs.csv. Run from any directory.
"""

from prepare_victor_masters_final import DELAY_PRICE_SETTINGS, MUSTANG, NAME as BASE
from prepare_victor_masters_final import describe_delay_price, name_delay_price_config, write_campaign_files

NAME = f"{BASE}-m1-past-sigma"


def describe_configs() -> dict[str, dict]:
    common = dict(alpha=None, signal="carbon", workloads=MUSTANG)
    configs = {}
    for forecast in ("known_future", "previous_day"):
        for price, queue in DELAY_PRICE_SETTINGS:
            settings = describe_delay_price(price, queue, forecast, sigma="past")
            configs[name_delay_price_config(price, queue, forecast, sigma="past")] = common | settings
    return configs


if __name__ == "__main__":
    write_campaign_files(NAME, describe_configs(), base=BASE)
