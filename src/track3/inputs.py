import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config as cfg
from .model import Activity, CreditAnchor


@dataclass(frozen=True)
class Inputs:
    months: float
    credit: Activity
    complete: Activity
    anchor: CreditAnchor
    allocated_process: float
    allocated_credit: float
    allocated_complete: float


def build_inputs(profile, lifecycle, anchor, months):
    credit = profile.loc[cfg.CREDIT_ACTIVITY]
    complete = profile.loc[cfg.COMPLETE_ACTIVITY]
    return {
        "months": months,
        "credit": {
            "tasks": float(credit["cases"] / months),
            "minutes": float(credit["task_min_mean"]),
            "decisions": float(lifecycle.loc[cfg.CREDIT_ACTIVITY, "schedule"] / credit["cases"]),
        },
        "complete": {
            "tasks": float(complete["cases"] / months),
            "minutes": float(complete["task_min_mean"]),
            "decisions": 1.0,
        },
        "denied_share": anchor["denied_share"],
        "mean_amount": anchor["mean_amount"],
        "allocated_monthly_cost": {
            "process": float(profile["alloc_cost_eur"].sum() / months),
            "credit": float(credit["labor_cost_eur"] / months),
            "complete": float(complete["labor_cost_eur"] / months),
        },
    }


def save_inputs(payload, path):
    Path(path).write_text(json.dumps(payload, indent=2))


def inputs_from_payload(payload):
    return Inputs(
        months=payload["months"],
        credit=Activity(payload["credit"]["tasks"], payload["credit"]["minutes"], payload["credit"]["decisions"], True),
        complete=Activity(payload["complete"]["tasks"], payload["complete"]["minutes"], payload["complete"]["decisions"], False),
        anchor=CreditAnchor(payload["denied_share"], payload["mean_amount"]),
        allocated_process=payload["allocated_monthly_cost"]["process"],
        allocated_credit=payload["allocated_monthly_cost"]["credit"],
        allocated_complete=payload["allocated_monthly_cost"]["complete"],
    )


def load_inputs(path=cfg.DERIVED_DIR / "inputs.json"):
    return inputs_from_payload(json.loads(Path(path).read_text()))


def load_profile(path=cfg.DERIVED_DIR / "activity_profile.csv"):
    return pd.read_csv(path).set_index("activity")
