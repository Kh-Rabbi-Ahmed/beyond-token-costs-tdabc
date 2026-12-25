import copy

import numpy as np
import pandas as pd

from . import config as cfg
from . import simulation
from .inputs import build_inputs, inputs_from_payload
from .logdata import build_activity_profile, credit_anchor_from_log, interval_diagnostics, load_log


def scenario_metrics(inputs, n, seed):
    by_activity, totals, _, _ = simulation.main_results(inputs, n, seed)
    credit = by_activity.iloc[0]
    half = by_activity.iloc[1]
    full = by_activity.iloc[2]
    return {
        "credit_share_paying": credit["p_pos"],
        "credit_breakeven_median": credit["be_cost_med"],
        "complete_half_share_paying": half["p_pos"],
        "complete_half_saving_median": half["saving_med"],
        "complete_half_hours_median": half["hours_med"],
        "complete_full_share_paying": full["p_pos"],
        "process_saving_median": totals.loc["sav_med", "share_0.5"],
        "process_hours_median": totals.loc["h_med", "share_0.5"],
        "process_cash_release0_median": totals.loc["cash0", "share_0.5"],
    }


def scaled_payload(payload, factor):
    scaled = copy.deepcopy(payload)
    for key in ("credit", "complete"):
        scaled[key]["minutes"] *= factor
    for key in scaled["allocated_monthly_cost"]:
        scaled["allocated_monthly_cost"][key] *= factor
    return scaled


def scaling_sensitivity(payload, factors=(0.8, 1.0, 1.2), n=cfg.DEFAULT_DRAWS, seed=cfg.DEFAULT_SEED):
    rows = []
    for factor in factors:
        metrics = scenario_metrics(inputs_from_payload(scaled_payload(payload, factor)), n, seed)
        rows.append({"minutes_factor": factor, **metrics})
    return pd.DataFrame(rows)


def cap_sensitivity(log_path, caps=(15.0, 30.0, 60.0), n=cfg.DEFAULT_DRAWS, seed=cfg.DEFAULT_SEED):
    rows = []
    anchor = None
    for cap in caps:
        clip = (cfg.CLIP_MINUTES[0], float(cap))
        log, months = load_log(log_path, clip)
        if anchor is None:
            anchor = credit_anchor_from_log(log)
        profile, lifecycle, _ = build_activity_profile(log, months)
        payload = build_inputs(profile, lifecycle, anchor, months)
        diagnostics = interval_diagnostics(log, clip)
        credit = profile.loc[cfg.CREDIT_ACTIVITY]
        complete = profile.loc[cfg.COMPLETE_ACTIVITY]
        rows.append(
            {
                **diagnostics,
                "human_hours_per_month": float(profile["hours_per_month"].sum()),
                "proxy_minutes_share": float(profile["min_proxy"].sum() / profile["human_min"].sum()),
                "credit_minutes_per_task": float(credit["task_min_mean"]),
                "credit_hours_per_month": float(credit["hours_per_month"]),
                "complete_minutes_per_task": float(complete["task_min_mean"]),
                "complete_hours_per_month": float(complete["hours_per_month"]),
                **scenario_metrics(inputs_from_payload(payload), n, seed),
            }
        )
    return pd.DataFrame(rows)
