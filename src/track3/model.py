from dataclasses import dataclass

import numpy as np
from scipy.stats import beta as beta_dist

from . import config as cfg


@dataclass(frozen=True)
class Activity:
    tasks: float
    minutes: float
    decisions: float
    credit: bool

    @property
    def minutes_per_decision(self):
        return self.minutes / self.decisions


@dataclass(frozen=True)
class CreditAnchor:
    denied_share: float
    mean_amount: float


def gate_dynamics(accuracy, shape, decay, repeat, retries, thresholds):
    correct_cdf = beta_dist.cdf(thresholds, 5, 2)
    wrong_cdf = beta_dist.cdf(thresholds, shape, shape)
    pass_prob = accuracy * (1 - correct_cdf) + (1 - accuracy) * (1 - wrong_cdf)
    wrong_pass = (1 - accuracy) * (1 - wrong_cdf)
    reach = np.ones_like(thresholds)
    attempts = np.zeros_like(thresholds)
    false_accept = np.zeros_like(thresholds)
    for t in range(retries + 1):
        fresh = 1.0 if t == 0 else 1 - repeat
        accept = np.clip(pass_prob * decay**t * fresh, 0, 1)
        attempts += reach
        false_accept += wrong_pass * decay**t * fresh * reach
        reach = reach * (1 - accept)
    return attempts, reach, false_accept


def sample_parameters(rng, n, mode="two_rate", catch_range=cfg.CATCH_RANGE, agreement_range=cfg.AGREEMENT_RANGE):
    params = {
        "rho": rng.uniform(0.05, 0.40, n),
        "sigma": rng.uniform(0.10, 0.40, n),
        "delta": rng.uniform(0.30, 0.95, n),
        "repeat": rng.uniform(0, 1, n),
        "ai_cost": np.exp(rng.uniform(np.log(0.01), np.log(0.30), n)) + 0.005,
        "shape": rng.uniform(1.5, 8, n),
        "rework": rng.uniform(1, 6, n),
        "gov_high": rng.uniform(0.5, 5, n),
        "gov_low": rng.uniform(0.05, 0.5, n),
        "pd": rng.uniform(0.10, 0.40, n),
        "margin": rng.uniform(0.01, 0.05, n),
        "acc_complete": rng.uniform(0.70, 0.95, n),
    }
    if mode == "single_accuracy":
        params["acc_credit"] = rng.uniform(0.75, 0.95, n)
    else:
        params["catch"] = rng.uniform(*catch_range, n)
        params["agree"] = rng.uniform(*agreement_range, n)
    return params


def credit_error_mix(i, params, mode, anchor, catch=None, agree=None):
    if mode == "single_accuracy":
        accuracy = params["acc_credit"][i]
        false_accept_share = 0.5
    else:
        catch = params["catch"][i] if catch is None else catch
        agree = params["agree"][i] if agree is None else agree
        accuracy = anchor.denied_share * catch + (1 - anchor.denied_share) * agree
        false_accept_share = anchor.denied_share * (1 - catch) / max(1 - accuracy, 1e-12)
    loss_accept = params["pd"][i] * cfg.LOSS_GIVEN_DEFAULT * anchor.mean_amount
    loss_reject = params["margin"][i] * anchor.mean_amount
    mixed = false_accept_share * loss_accept + (1 - false_accept_share) * loss_reject
    return accuracy, mixed


def policy_table(i, params, activity, share, accuracy, credit_loss, governance, loss_basis):
    handling = activity.minutes_per_decision
    rho, sigma, ai_cost = params["rho"][i], params["sigma"][i], params["ai_cost"][i]
    rework = 0.0 if activity.credit else params["rework"][i]
    volume = share * activity.tasks * activity.decisions
    governance_cost = governance * activity.tasks
    policies = []
    for retries in cfg.RETRY_BOUNDS:
        attempts, escalation, false_accept = gate_dynamics(
            accuracy, params["shape"][i], params["delta"][i], params["repeat"][i], retries, cfg.THRESHOLDS
        )
        minutes_with_agent = handling * ((1 - escalation) * rho + escalation * (1 + sigma))
        hours_gross = volume * (handling - minutes_with_agent) / 60.0
        vendor = volume * attempts * ai_cost
        wrong = volume * false_accept
        if activity.credit and loss_basis == "application":
            costly = share * activity.tasks * false_accept
        else:
            costly = wrong
        unit_cost = credit_loss if activity.credit else rework * handling * cfg.WAGE_PER_HOUR / 60.0
        value_free = cfg.WAGE_PER_HOUR * hours_gross - vendor - governance_cost
        value = value_free - costly * unit_cost
        hours = hours_gross - (0 if activity.credit else wrong * rework * handling / 60.0)
        money = costly * unit_cost if activity.credit else np.zeros_like(costly)
        policies.append(
            {
                "retries": retries,
                "value": value,
                "value_free": value_free,
                "costly": costly,
                "hours": hours,
                "vendor": vendor,
                "money": money,
                "escalation": escalation,
                "attempts": attempts,
                "false_accept": false_accept,
            }
        )
    unit = credit_loss if activity.credit else params["rework"][i] * handling * cfg.WAGE_PER_HOUR / 60.0
    return policies, governance_cost, unit


def best_policy(policies):
    index = max(range(len(policies)), key=lambda k: policies[k]["value"].max())
    return policies[index], int(np.argmax(policies[index]["value"]))


def evaluate_draw(i, params, activity, share, mode, anchor, loss_basis, catch=None, agree=None):
    if activity.credit:
        accuracy, loss = credit_error_mix(i, params, mode, anchor, catch, agree)
        governance = params["gov_high"][i]
    else:
        accuracy, loss, governance = params["acc_complete"][i], 0.0, params["gov_low"][i]
    policies, governance_cost, unit = policy_table(i, params, activity, share, accuracy, loss, governance, loss_basis)
    best, j = best_policy(policies)
    ratios = []
    for policy in policies:
        feasible = policy["value_free"] > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(feasible, np.where(policy["costly"] > 0, policy["value_free"] / policy["costly"], np.inf), 0.0)
        ratios.append(ratio.max())
    dilution = share if not activity.credit else 1.0
    return {
        "value": float(best["value"][j]),
        "hours": float(best["hours"][j]),
        "vendor": float(best["vendor"][j]),
        "governance": governance_cost,
        "money": float(best["money"][j]),
        "threshold": float(cfg.THRESHOLDS[j]),
        "retries": best["retries"],
        "escalation": float(best["escalation"][j]),
        "attempts": float(best["attempts"][j]),
        "accuracy": accuracy,
        "breakeven_cost": float(max(ratios)) * dilution,
        "assumed_cost": unit * dilution,
        "breakeven_governance": float((best["value"][j] + governance_cost) / activity.tasks),
    }


def best_value(i, params, activity, mode, anchor, loss_basis, catch, agree):
    accuracy, loss = credit_error_mix(i, params, mode, anchor, catch, agree)
    policies, _, _ = policy_table(i, params, activity, 1.0, accuracy, loss, params["gov_high"][i], loss_basis)
    best, j = best_policy(policies)
    return float(best["value"][j])


def credit_breakevens(i, params, activity, mode, anchor, loss_basis):
    accuracy_at_breakeven = None
    for error in np.geomspace(0.25, 1e-4, 36):
        if best_value(i, params, activity, mode, anchor, loss_basis, 1 - error, 1 - error) > 0:
            accuracy_at_breakeven = 1 - error
            break
    catch_at_breakeven = None
    for catch in np.linspace(0.0, 1.0, 41):
        if best_value(i, params, activity, mode, anchor, loss_basis, catch, params["agree"][i]) > 0:
            catch_at_breakeven = float(catch)
            break
    return accuracy_at_breakeven, catch_at_breakeven


def simulate(activity, share, anchor, n=cfg.DEFAULT_DRAWS, seed=cfg.DEFAULT_SEED, mode="two_rate",
             catch_range=cfg.CATCH_RANGE, agreement_range=cfg.AGREEMENT_RANGE, loss_basis="application", params=None):
    if params is None:
        params = sample_parameters(np.random.default_rng(seed), n, mode, catch_range, agreement_range)
    rows = [evaluate_draw(i, params, activity, share, mode, anchor, loss_basis) for i in range(len(params["rho"]))]
    return params, rows


def summarize(rows, activity, share):
    value = np.array([r["value"] for r in rows])
    deployed = value > 0
    wage = cfg.WAGE_PER_HOUR
    legacy_cost = share * activity.tasks * activity.minutes * wage / 60.0
    saving = np.where(deployed, value / legacy_cost * 100, 0.0)
    hours = np.where(deployed, [r["hours"] for r in rows], 0.0)

    def cash(release):
        return np.where(deployed, [release * wage * r["hours"] - r["vendor"] - r["governance"] - r["money"] for r in rows], 0.0)

    pct = lambda x, q: float(np.percentile(x, q))
    chosen = [r for r, d in zip(rows, deployed) if d]
    breakeven = np.array([r["breakeven_cost"] for r in rows])
    breakeven = np.where(np.isinf(breakeven), np.nan, breakeven)
    governance_be = np.array([r["breakeven_governance"] for r in rows])
    return {
        "p_pos": float(deployed.mean()),
        "saving_med": pct(saving, 50),
        "saving_p5": pct(saving, 5),
        "saving_p95": pct(saving, 95),
        "hours_med": pct(hours, 50),
        "hours_p5": pct(hours, 5),
        "hours_p95": pct(hours, 95),
        "cash0_med": pct(cash(0), 50),
        "cash05_med": pct(cash(0.5), 50),
        "cash05_p5": pct(cash(0.5), 5),
        "cash05_p95": pct(cash(0.5), 95),
        "cash1_med": pct(cash(1), 50),
        "gate_med": float(np.median([r["threshold"] for r in chosen])) if chosen else float("nan"),
        "esc_med": float(np.median([r["escalation"] for r in chosen])) if chosen else float("nan"),
        "assumed_cost_med": float(np.median([r["assumed_cost"] for r in rows])),
        "be_cost_med": float(np.nanpercentile(breakeven, 50)),
        "be_cost_p5": float(np.nanpercentile(breakeven, 5)),
        "be_cost_p95": float(np.nanpercentile(breakeven, 95)),
        "be_gov_med": pct(governance_be, 50),
    }
