from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DERIVED_DIR = DATA_DIR / "derived"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

WAGE_PER_HOUR = 50.0
LOSS_GIVEN_DEFAULT = 0.45
EVENT_RATES = {"orchestration": 0.003, "inference": 0.012}
CLIP_MINUTES = (0.5, 30.0)
PROXY_MINUTES = 0.5

THRESHOLDS = np.round(np.arange(0.05, 0.9951, 0.005), 3)
RETRY_BOUNDS = (0, 3)

DEFAULT_DRAWS = 4000
DEFAULT_SEED = 2026
CATCH_RANGE = (0.50, 0.95)
AGREEMENT_RANGE = (0.80, 0.98)
OPTIMISTIC_CATCH_RANGE = (0.90, 0.99)
OPTIMISTIC_AGREEMENT_RANGE = (0.95, 0.995)
SHARE_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)

ACTIVITY_CLASS = {
    "W_Validate application": "decision",
    "W_Assess potential fraud": "decision",
    "O_Create Offer": "decision",
    "W_Complete application": "mixed",
    "W_Handle leads": "customer_contact",
    "W_Call after offers": "customer_contact",
    "W_Call incomplete files": "customer_contact",
    "W_Personal Loan collection": "customer_contact",
    "W_Shortened completion": "unclassified",
    "A_Create Application": "system_event",
    "A_Submitted": "system_event",
    "A_Concept": "system_event",
    "A_Accepted": "outcome_record",
    "A_Complete": "outcome_record",
    "A_Validating": "system_event",
    "A_Incomplete": "outcome_record",
    "A_Pending": "outcome_record",
    "A_Denied": "outcome_record",
    "A_Cancelled": "outcome_record",
    "O_Created": "system_event",
    "O_Sent (mail and online)": "system_event",
    "O_Sent (online only)": "system_event",
    "O_Returned": "customer_event",
    "O_Accepted": "customer_event",
    "O_Refused": "customer_event",
    "O_Cancelled": "customer_event",
}

CLASS_ORDER = [
    "decision",
    "mixed",
    "customer_contact",
    "customer_event",
    "outcome_record",
    "system_event",
    "unclassified",
]

CLASS_LABEL = {
    "decision": "Decision",
    "mixed": "Mixed",
    "customer_contact": "Customer contact",
    "system_event": "System event",
    "outcome_record": "Outcome record",
    "customer_event": "Customer event",
    "unclassified": "Unclassified",
}

NAVY = "#1f3a5f"
GOLD = "#c9a227"
RED = "#a32a2a"
GREY = "#8a93a6"
TEAL = "#1f6f6b"
SLATE = "#4a5568"

CLASS_COLOR = {
    "decision": NAVY,
    "mixed": GOLD,
    "customer_contact": "#7b8fb2",
    "system_event": "#b9c0cc",
    "outcome_record": "#5f9ea0",
    "customer_event": "#9bb7a3",
    "unclassified": "#d9d9d9",
}

SUCCESS_ACTIVITY = "A_Pending"
CREDIT_ACTIVITY = "W_Validate application"
COMPLETE_ACTIVITY = "W_Complete application"

COLUMNS = {
    "case": "case:concept:name",
    "activity": "concept:name",
    "resource": "org:resource",
    "timestamp": "time:timestamp",
    "lifecycle": "lifecycle:transition",
    "amount": "case:RequestedAmount",
    "credit_score": "CreditScore",
}
AUTOMATED_RESOURCE = "User_1"
