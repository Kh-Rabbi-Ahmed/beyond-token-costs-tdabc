import numpy as np
import pandas as pd

from . import config as cfg

C = cfg.COLUMNS


def load_log(path, clip=cfg.CLIP_MINUTES):
    wanted = set(C.values())
    log = pd.read_csv(path, usecols=lambda name: name in wanted, low_memory=False)
    log["time"] = pd.to_datetime(log[C["timestamp"]], errors="coerce", utc=True)
    log = log.sort_values([C["case"], "time"]).reset_index(drop=True)
    log["is_human"] = log[C["resource"]] != cfg.AUTOMATED_RESOURCE
    log["is_system"] = ~log["is_human"]
    log["duration"] = (log.groupby(C["case"])["time"].shift(-1) - log["time"]).dt.total_seconds() / 60
    active = log[C["lifecycle"]].isin(["start", "resume"])
    low, high = clip
    measured_row = log["is_human"] & active & log["duration"].notna()
    log["human_minutes"] = np.where(
        log["is_human"] & active,
        log["duration"].clip(low, high).fillna(2.0),
        np.where(log["is_human"], cfg.PROXY_MINUTES, 0.0),
    )
    log["measured_minutes"] = np.where(measured_row, log["duration"].clip(low, high), 0.0)
    log["proxy_minutes"] = log["human_minutes"] - log["measured_minutes"]
    months = max((log["time"].max() - log["time"].min()).days / 30.44, 1e-9)
    return log, months


def build_activity_profile(log, months):
    cases = log[C["case"]].nunique()
    accepted = log.groupby(C["case"])[C["activity"]].agg(lambda s: (s == cfg.SUCCESS_ACTIVITY).any())
    successes = int(accepted.sum())
    minute_cost = cfg.WAGE_PER_HOUR / 60
    total_minutes = log["human_minutes"].sum()
    grouped = log.groupby(C["activity"])
    profile = pd.DataFrame(
        {
            "events": grouped.size(),
            "cases": grouped[C["case"]].nunique(),
            "human_events": grouped["is_human"].sum(),
            "system_events": grouped["is_system"].sum(),
            "human_min": grouped["human_minutes"].sum(),
        }
    )
    profile["occurrences_per_case_touching"] = profile["events"] / profile["cases"]
    profile["share_cases_touched"] = profile["cases"] / cases
    profile["human_share_of_events"] = profile["human_events"] / profile["events"]
    profile["share_of_all_human_min"] = profile["human_min"] / total_minutes
    human_rows = log[log["is_human"] & (log["human_minutes"] > 0)]
    per_event = human_rows.groupby(C["activity"])["human_minutes"]
    profile["min_per_human_event_mean"] = profile["human_min"] / profile["human_events"].replace(0, np.nan)
    profile["min_p50"] = per_event.median()
    profile["min_p90"] = per_event.quantile(0.9)
    resources = human_rows.groupby(C["activity"])[C["resource"]]
    profile["n_human_resources"] = resources.nunique()
    profile["top_resource_share"] = resources.agg(lambda s: s.value_counts(normalize=True).iloc[0])
    profile["min_measured"] = grouped["measured_minutes"].sum()
    profile["min_proxy"] = grouped["proxy_minutes"].sum()
    profile["share_minutes_proxy"] = profile["min_proxy"] / profile["human_min"].replace(0, np.nan)
    per_task = log.groupby([C["case"], C["activity"]])["human_minutes"].sum().reset_index().groupby(C["activity"])["human_minutes"]
    profile["task_min_mean"] = per_task.mean()
    profile["task_min_p50"] = per_task.median()
    profile["task_min_p90"] = per_task.quantile(0.9)
    profile["task_min_p95"] = per_task.quantile(0.95)
    profile["hours_per_month"] = profile["human_min"] / 60 / months
    profile["labor_cost_eur"] = profile["human_min"] * minute_cost
    profile["alloc_cost_eur"] = (
        profile["labor_cost_eur"]
        + profile["events"] * cfg.EVENT_RATES["orchestration"]
        + profile["system_events"] * cfg.EVENT_RATES["inference"]
    )
    profile["cost_per_application"] = profile["alloc_cost_eur"] / cases
    profile["CPST_alloc"] = profile["alloc_cost_eur"] / successes
    profile["class"] = [cfg.ACTIVITY_CLASS.get(a, "unclassified") for a in profile.index]
    profile = profile.sort_values("human_min", ascending=False)
    profile.index.name = "activity"
    lifecycle = log.pivot_table(index=C["activity"], columns=C["lifecycle"], values=C["case"], aggfunc="size", fill_value=0)
    reconciliation = {
        "cases": int(cases),
        "events": int(len(log)),
        "human_minutes_per_case": float(total_minutes / cases),
        "months": float(months),
        "successful_cases": successes,
    }
    return profile, lifecycle, reconciliation


def credit_anchor_from_log(log):
    activities = log.groupby(C["case"])[C["activity"]].agg(set)
    validated = activities[activities.apply(lambda s: cfg.CREDIT_ACTIVITY in s)]
    approved = validated.apply(lambda s: "A_Pending" in s and "A_Denied" not in s)
    denied = validated.apply(lambda s: "A_Denied" in s and "A_Pending" not in s)
    clear = approved | denied
    amounts = log.groupby(C["case"])[C["amount"]].first()
    return {
        "validated_cases": int(len(validated)),
        "approved": int(approved.sum()),
        "denied": int(denied.sum()),
        "denied_share": float(denied.sum() / clear.sum()),
        "mean_amount": float(amounts.loc[clear[clear].index].mean()),
    }


def interval_diagnostics(log, clip=cfg.CLIP_MINUTES):
    low, high = clip
    active = log[C["lifecycle"]].isin(["start", "resume"])
    human_active = log["is_human"] & active
    measured = log.loc[human_active & log["duration"].notna(), "duration"]
    unmatched = int((human_active & log["duration"].isna()).sum())
    below = int((measured < low).sum())
    above = int((measured > high).sum())
    clipped_minutes = measured.clip(low, high).sum()
    return {
        "cap_minutes": float(high),
        "measured_intervals": int(len(measured)),
        "at_floor": below,
        "at_floor_share": below / len(measured),
        "at_cap": above,
        "at_cap_share": above / len(measured),
        "minutes_from_capped_intervals_share": float(above * high / clipped_minutes),
        "active_rows_without_next_event": unmatched,
    }
