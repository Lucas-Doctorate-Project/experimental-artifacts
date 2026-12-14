"""Prepare the m1-sweep campaign: the M1 delay price of EASY-CR over every window, to choose its settings.

The capacity-smoke runs (4 cases) tried λ up to 0.03 without the queue term, where EASY-CR still holds
0.3-0.6 h and its ΔWRT barely moves. This sweep widens λ and adds price_queue_delay, on the two Mustang
workloads of workloads/ccgrid27/ in the 36 windows, carbon, known future, 6 h, idle 10 W:

- EASY, the reference of every run;
- EASY-CR without delay price, the ccgrid27 configuration easy-cr_kf_h06;
- EASY-CR with delay_price = λ σ for λ in 0.01, 0.03, 0.1 and 0.3, without and with price_queue_delay.

Needs batsched with both options (a85c15e or later). The chosen settings go into DELAY_PRICE_SETTINGS of
prepare_victor_masters_final.py. Writes m1-sweep.toml (720 runs), m1-sweep-pilot.toml (one window) and
options/m1-sweep/, including runs.csv. Run from any directory.
"""

from prepare_ccgrid27 import IDLE_WATTS
from prepare_victor_masters_final import HOURS, MUSTANG, describe_delay_price, name_delay_price_config
from prepare_victor_masters_final import write_campaign_files

NAME = "m1-sweep"
LAMBDAS = (0.01, 0.03, 0.1, 0.3)


def describe_configs() -> dict[str, dict]:
    common = dict(alpha=None, idle=None, signal="carbon", workloads=MUSTANG)
    configs = {
        "easy": common | dict(policy="EASY", variant="easy_bf", forecast=None, limit=None),
        "easy-cr_kf_h06": common | dict(policy="EASY-CR", variant="green_window_scheduling", forecast="known_future",
                                        limit=HOURS[6], idle=IDLE_WATTS),
    }
    for queue in (False, True):
        for price in LAMBDAS:
            configs[name_delay_price_config(price, queue)] = common | describe_delay_price(price, queue)
    return configs


if __name__ == "__main__":
    write_campaign_files(NAME, describe_configs())
