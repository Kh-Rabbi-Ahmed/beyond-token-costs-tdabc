import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config as cfg
from . import model


def process_totals(credit_rows, complete_rows, inputs):
    deployed_credit = np.array([r["value"] > 0 for r in credit_rows])
    deployed_complete = np.array([r["value"] > 0 for r in complete_rows])

    def total(key):
        return np.where(deployed_credit, [r[key] for r in credit_rows], 0.0) + np.where(deployed_complete, [r[key] for r in complete_rows], 0.0)

    def cash(release):
        credit = np.where(
            deployed_credit,
            [release * cfg.WAGE_PER_HOUR * r["hours"] - r["vendor"] - r["governance"] - r["money"] for r in credit_rows],
            0.0,
        )
        complete = np.where(
            deployed_complete,
            [release * cfg.WAGE_PER_HOUR * r["hours"] - r["vendor"] - r["governance"] - r["money"] for r in complete_rows],
            0.0,
        )
        return credit + complete

    value, hours = total("value"), total("hours")
    saving = value / inputs.allocated_process * 100
    pct = lambda x, q: float(np.percentile(x, q))
    table = {
        "sav_med": pct(saving, 50),
        "sav_p5": pct(saving, 5),
        "sav_p95": pct(saving, 95),
        "h_med": pct(hours, 50),
        "h_p5": pct(hours, 5),
        "h_p95": pct(hours, 95),
        "cash0": pct(cash(0), 50),
        "cash05": pct(cash(0.5), 50),
        "cash05_p5": pct(cash(0.5), 5),
        "cash05_p95": pct(cash(0.5), 95),
        "cash1": pct(cash(1), 50),
        "p_any": float((deployed_credit | deployed_complete).mean()),
    }
    return table, saving


def main_results(inputs, n, seed, loss_basis="application"):
    credit_params, credit_rows = model.simulate(inputs.credit, 1.0, inputs.anchor, n, seed, loss_basis=loss_basis)
    _, half_rows = model.simulate(inputs.complete, 0.5, inputs.anchor, n, seed, loss_basis=loss_basis)
    _, full_rows = model.simulate(inputs.complete, 1.0, inputs.anchor, n, seed, loss_basis=loss_basis)
    by_activity = pd.DataFrame(
        {
            "W_Validate (credit, two rates)": model.summarize(credit_rows, inputs.credit, 1.0),
            "W_Complete share 0.5": model.summarize(half_rows, inputs.complete, 0.5),
            "W_Complete share 1.0": model.summarize(full_rows, inputs.complete, 1.0),
        }
    ).T
    half_total, saving = process_totals(credit_rows, half_rows, inputs)
    full_total, _ = process_totals(credit_rows, full_rows, inputs)
    totals = pd.DataFrame({"share_0.5": half_total, "share_1.0": full_total})
    names = ["rework", "rho", "gov_low", "repeat", "ai_cost", "sigma", "pd", "gov_high", "margin", "delta", "catch", "agree"]
    drivers = pd.DataFrame(
        [{"parameter": k, "spearman": float(spearmanr(credit_params[k], saving).correlation)} for k in names]
    )
    drivers = drivers.reindex(drivers["spearman"].abs().sort_values(ascending=False).index)
    return by_activity, totals, drivers, credit_rows


def credit_extras(inputs, n, seed, credit_rows):
    anchor, credit = inputs.anchor, inputs.credit
    breakeven_draws = 1500
    params = model.sample_parameters(np.random.default_rng(seed), breakeven_draws)
    accuracies, catches = [], []
    for i in range(breakeven_draws):
        accuracy, catch = model.credit_breakevens(i, params, credit, "two_rate", anchor, "application")
        accuracies.append(np.nan if accuracy is None else accuracy)
        catches.append(np.nan if catch is None else catch)
    accuracies, catches = np.array(accuracies), np.array(catches)
    extras = {
        "draws": breakeven_draws,
        "symmetric_accuracy_median": float(np.nanmedian(accuracies)),
        "symmetric_accuracy_p5": float(np.nanpercentile(accuracies, 5)),
        "symmetric_accuracy_p95": float(np.nanpercentile(accuracies, 95)),
        "share_without_feasible_catch_rate": float(np.isnan(catches).mean()),
        "always_approve_agreement": 1 - anchor.denied_share,
    }
    _, optimistic_rows = model.simulate(
        credit, 1.0, anchor, n, seed, catch_range=cfg.OPTIMISTIC_CATCH_RANGE, agreement_range=cfg.OPTIMISTIC_AGREEMENT_RANGE
    )
    extras["optimistic"] = model.summarize(optimistic_rows, credit, 1.0)

    def zero_governance(catch_range, agreement_range):
        zero = model.sample_parameters(np.random.default_rng(seed), n, "two_rate", catch_range, agreement_range)
        zero["gov_high"] = np.zeros(n)
        rows = [model.evaluate_draw(i, zero, credit, 1.0, "two_rate", anchor, "application") for i in range(n)]
        return float(np.mean([r["value"] > 0 for r in rows]))

    extras["share_paying_at_zero_governance"] = zero_governance(cfg.CATCH_RANGE, cfg.AGREEMENT_RANGE)
    extras["share_paying_at_zero_governance_optimistic"] = zero_governance(cfg.OPTIMISTIC_CATCH_RANGE, cfg.OPTIMISTIC_AGREEMENT_RANGE)
    equal_rates = {}
    for rate in (0.95, 0.96, 0.97, 0.98, 0.99):
        sample = model.sample_parameters(np.random.default_rng(seed + 3), breakeven_draws)
        rows = [model.evaluate_draw(i, sample, credit, 1.0, "two_rate", anchor, "application", catch=rate, agree=rate) for i in range(breakeven_draws)]
        equal_rates[str(rate)] = float(np.mean([r["value"] > 0 for r in rows]))
    extras["share_paying_at_equal_rates"] = equal_rates
    extras["share_below_always_approve"] = float(
        np.mean(anchor.denied_share * params["catch"] + (1 - anchor.denied_share) * params["agree"] < 1 - anchor.denied_share)
    )
    _, decision_rows = model.simulate(credit, 1.0, anchor, n, seed, loss_basis="decision")
    _, decision_optimistic = model.simulate(
        credit, 1.0, anchor, n, seed, catch_range=cfg.OPTIMISTIC_CATCH_RANGE, agreement_range=cfg.OPTIMISTIC_AGREEMENT_RANGE, loss_basis="decision"
    )
    summary = model.summarize(decision_rows, credit, 1.0)
    extras["loss_charged_per_decision"] = {
        "share_paying": summary["p_pos"],
        "breakeven_median": summary["be_cost_med"],
        "breakeven_p5": summary["be_cost_p5"],
        "breakeven_p95": summary["be_cost_p95"],
        "optimistic_share_paying": model.summarize(decision_optimistic, credit, 1.0)["p_pos"],
    }
    single = {}
    for basis in ("application", "decision"):
        _, rows = model.simulate(credit, 1.0, anchor, n, seed, mode="single_accuracy", loss_basis=basis)
        s = model.summarize(rows, credit, 1.0)
        single[basis] = {"share_paying": s["p_pos"], "breakeven_median": s["be_cost_med"], "breakeven_p5": s["be_cost_p5"], "breakeven_p95": s["be_cost_p95"]}
    extras["single_accuracy"] = single
    deployed = np.array([r["value"] > 0 for r in credit_rows])
    extras["credit_deployment_share"] = float(deployed.mean())
    extras["credit_mean_hours_freed"] = float(np.mean(np.where(deployed, [r["hours"] for r in credit_rows], 0.0)))
    return extras


def share_curve(inputs, n, seed):
    rows = []
    for share in cfg.SHARE_GRID:
        if share == 0:
            rows.append({"share": 0.0, **{k: 0.0 for k in ("saving_med", "saving_p5", "saving_p95", "hours_med", "hours_p5", "hours_p95", "p_pos")}})
            continue
        _, sim = model.simulate(inputs.complete, float(share), inputs.anchor, n, seed)
        s = model.summarize(sim, inputs.complete, float(share))
        rows.append({"share": float(share), **{k: s[k] for k in ("saving_med", "saving_p5", "saving_p95", "hours_med", "hours_p5", "hours_p95", "p_pos")}})
    curve = pd.DataFrame(rows)
    paying = curve[curve["p_pos"] >= 0.5]
    positive = curve[curve["saving_med"] > 0]
    breakeven = {
        "share_where_half_of_draws_pay": float(paying["share"].min()) if len(paying) else None,
        "first_share_with_positive_median_saving": float(positive["share"].min()) if len(positive) else None,
    }
    return curve, breakeven


def frontier(inputs, seed, draws=300, points=13):
    params = model.sample_parameters(np.random.default_rng(seed + 1), draws)
    catches = np.linspace(0.5, 1.0, points)
    agreements = np.linspace(0.80, 1.0, points)
    grid = np.zeros((points, points))
    for a, agree in enumerate(agreements):
        for c, catch in enumerate(catches):
            grid[a, c] = np.mean(
                [
                    model.evaluate_draw(i, params, inputs.credit, 1.0, "two_rate", inputs.anchor, "application", catch=catch, agree=agree)["value"] > 0
                    for i in range(draws)
                ]
            )
    return pd.DataFrame(grid, index=np.round(agreements, 3), columns=np.round(catches, 3))


def waterfall(inputs, n, seed):
    activity = inputs.complete
    share = 0.5
    params = model.sample_parameters(np.random.default_rng(seed), n)
    handling = activity.minutes_per_decision
    legacy = share * activity.tasks * activity.decisions * handling / 60 * cfg.WAGE_PER_HOUR
    wage = cfg.WAGE_PER_HOUR
    volume = share * activity.tasks * activity.decisions
    records = []
    for i in range(n):
        policies, governance_cost, _ = model.policy_table(
            i, params, activity, share, params["acc_complete"][i], 0.0, params["gov_low"][i], "application"
        )
        best, j = model.best_policy(policies)
        if best["value"][j] <= 0:
            continue
        escalation, false_accept = best["escalation"][j], best["false_accept"][j]
        records.append(
            {
                "value": best["value"][j],
                "legacy": legacy,
                "oversight": volume * handling * (1 - escalation) * params["rho"][i] / 60 * wage,
                "escalated": volume * handling * escalation / 60 * wage,
                "setup": volume * handling * escalation * params["sigma"][i] / 60 * wage,
                "rework": volume * handling * false_accept * params["rework"][i] / 60 * wage,
                "ai": best["vendor"][j],
                "governance": governance_cost,
            }
        )
    frame = pd.DataFrame(records)
    result = frame.mean().to_dict()
    result["draws_where_deployed"] = int(len(frame))
    return result


def cash_curves(inputs, n, seed):
    params, credit_rows = model.simulate(inputs.credit, 1.0, inputs.anchor, n, seed)
    outputs = {}
    for tag, share in (("share05", 0.5), ("share10", 1.0)):
        _, complete_rows = model.simulate(inputs.complete, share, inputs.anchor, n, seed)
        records = []
        for release in np.linspace(0, 1, 21):
            cash = np.array(
                [
                    (release * cfg.WAGE_PER_HOUR * a["hours"] - a["vendor"] - a["governance"] - a["money"] if a["value"] > 0 else 0.0)
                    + (release * cfg.WAGE_PER_HOUR * b["hours"] - b["vendor"] - b["governance"] - b["money"] if b["value"] > 0 else 0.0)
                    for a, b in zip(credit_rows, complete_rows)
                ]
            )
            records.append({"release": release, "median": np.median(cash), "p5": np.percentile(cash, 5), "p95": np.percentile(cash, 95)})
        outputs[tag] = pd.DataFrame(records)
    return outputs


def release_share_breakeven(inputs, n, seed):
    result = {}
    for tag, share in (("share05", 0.5), ("share10", 1.0)):
        _, rows = model.simulate(inputs.complete, share, inputs.anchor, n, seed)
        needed = np.array([(r["vendor"] + r["governance"] + r["money"]) / (cfg.WAGE_PER_HOUR * r["hours"]) for r in rows if r["value"] > 0])
        result[tag] = {"median": float(np.median(needed)), "p5": float(np.percentile(needed, 5)), "p95": float(np.percentile(needed, 95))}
    return result


def strategy_metrics(activity, share, params, n, anchor, kind):
    handling = activity.minutes_per_decision
    volume = share * activity.tasks * activity.decisions
    legacy_cost = share * activity.tasks * activity.minutes * cfg.WAGE_PER_HOUR / 60
    legacy_hours = volume * handling / 60
    governance_cap = 5.0 if activity.credit else 0.5
    values, hours, wrong, governance_break = [], [], [], []
    for i in range(n):
        if activity.credit:
            accuracy, loss = model.credit_error_mix(i, params, "two_rate", anchor)
            governance = params["gov_high"][i]
        else:
            accuracy, loss, governance = params["acc_complete"][i], 0.0, params["gov_low"][i]
        policies, governance_cost, _ = model.policy_table(i, params, activity, share, accuracy, loss, governance, "application")
        if kind == "prepare":
            value = cfg.WAGE_PER_HOUR * 0.25 * legacy_hours - volume * params["ai_cost"][i] - governance_cost
            freed, false_accept = 0.25 * legacy_hours, 0.0
        else:
            if kind == "ungated":
                policy, j = policies[0], 0
            elif kind == "fixed":
                policy, j = policies[0], int(np.argmin(abs(cfg.THRESHOLDS - 0.7)))
            else:
                policy, j = model.best_policy(policies)
            value, freed, false_accept = float(policy["value"][j]), float(policy["hours"][j]), float(policy["false_accept"][j])
            if kind == "optimal" and value <= 0:
                value, freed, false_accept = 0.0, 0.0, 0.0
        values.append(value)
        hours.append(freed)
        wrong.append(false_accept)
        governance_break.append((value + governance_cost) / activity.tasks)
    values, hours, wrong, governance_break = map(np.array, (values, hours, wrong, governance_break))
    return {
        "cost_efficiency": float(np.clip(np.median(values) / legacy_cost, 0, 1)),
        "hours_freed": float(np.clip(np.median(hours) / legacy_hours, 0, 1)),
        "false_accept_rate": float(np.median(wrong)),
        "governance_headroom": float(np.clip(np.median(governance_break) / governance_cap, 0, 1)),
        "robustness": float(np.mean(values > 0)),
    }


def radar(inputs, n=300, seed=11):
    output = {}
    for name, activity, share in (("W_Complete application (share 0.5)", inputs.complete, 0.5), ("W_Validate application (credit decision)", inputs.credit, 1.0)):
        params = model.sample_parameters(np.random.default_rng(seed), n)
        metrics = {k: strategy_metrics(activity, share, params, n, inputs.anchor, k) for k in ("ungated", "fixed", "optimal", "prepare")}
        reference = max(metrics["ungated"]["false_accept_rate"], 1e-9)
        for k, m in metrics.items():
            m["error_safety"] = 0.0 if k == "ungated" else float(np.clip(1 - m["false_accept_rate"] / reference, 0, 1))
        output[name] = metrics
    return output


def gate_tradeoff(inputs):
    activity = inputs.complete
    params = {
        "rho": np.array([0.225]),
        "sigma": np.array([0.25]),
        "delta": np.array([0.625]),
        "repeat": np.array([0.5]),
        "ai_cost": np.array([np.sqrt(0.01 * 0.30) + 0.005]),
        "shape": np.array([4.75]),
        "rework": np.array([3.5]),
    }
    policies, _, _ = model.policy_table(0, params, activity, 0.5, 0.825, 0.0, 0.275, "application")
    frames = []
    for policy in policies:
        frames.append(
            pd.DataFrame(
                {
                    "retries": policy["retries"],
                    "threshold": cfg.THRESHOLDS,
                    "escalation": policy["escalation"],
                    "false_accept": policy["false_accept"],
                    "value": policy["value"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def expected_allocation(inputs, n, seed):
    activity = inputs.complete
    share = 0.5
    params = model.sample_parameters(np.random.default_rng(seed), n)
    handling = activity.minutes_per_decision
    volume = share * activity.tasks * activity.decisions
    addressable_hours = volume * handling / 60
    totals = np.zeros(5)
    for i in range(n):
        policies, _, _ = model.policy_table(i, params, activity, share, params["acc_complete"][i], 0.0, params["gov_low"][i], "application")
        best, j = model.best_policy(policies)
        if best["value"][j] <= 0:
            totals[0] += addressable_hours
            continue
        escalation, false_accept = best["escalation"][j], best["false_accept"][j]
        oversight = volume * handling * (1 - escalation) * params["rho"][i] / 60
        escalated = volume * handling * escalation * (1 + params["sigma"][i]) / 60
        rework = volume * handling * false_accept * params["rework"][i] / 60
        totals += [0, oversight, escalated, rework, addressable_hours - oversight - escalated - rework]
    totals /= n
    return {
        "addressable_hours": float(addressable_hours),
        "stays_human": float(totals[0]),
        "oversight": float(totals[1]),
        "escalated": float(totals[2]),
        "rework": float(totals[3]),
        "freed": float(totals[4]),
    }


def release_rule(inputs, n, seed):
    params = model.sample_parameters(np.random.default_rng(seed), n)
    wage = cfg.WAGE_PER_HOUR
    cases = (("W_Validate (credit)", inputs.credit, 1.0), ("W_Complete share 0.5", inputs.complete, 0.5), ("W_Complete share 1.0", inputs.complete, 1.0))
    releases = (0.0, 0.5, 1.0)
    cash = {name: {r: np.zeros(n) for r in releases} for name, _, _ in cases}
    for name, activity, share in cases:
        for i in range(n):
            if activity.credit:
                accuracy, loss = model.credit_error_mix(i, params, "two_rate", inputs.anchor)
                governance = params["gov_high"][i]
            else:
                accuracy, loss, governance = params["acc_complete"][i], 0.0, params["gov_low"][i]
            policies, governance_cost, _ = model.policy_table(i, params, activity, share, accuracy, loss, governance, "application")
            for release in releases:
                cash[name][release][i] = max((release * wage * p["hours"] - p["vendor"] - governance_cost - p["money"]).max() for p in policies)
    rows = []
    for name, _, _ in cases:
        for release in releases:
            realized = np.where(cash[name][release] > 0, cash[name][release], 0.0)
            rows.append({"case": name, "release": release, "share_paying": float((cash[name][release] > 0).mean()), "cash_median": float(np.median(realized)),
                         "cash_p5": float(np.percentile(realized, 5)), "cash_p95": float(np.percentile(realized, 95))})
    for label, complete in (("Process, share 0.5", "W_Complete share 0.5"), ("Process, share 1.0", "W_Complete share 1.0")):
        for release in releases:
            credit_cash = np.where(cash["W_Validate (credit)"][release] > 0, cash["W_Validate (credit)"][release], 0.0)
            complete_cash = np.where(cash[complete][release] > 0, cash[complete][release], 0.0)
            total = credit_cash + complete_cash
            rows.append({"case": label, "release": release, "share_paying": float(((credit_cash > 0) | (complete_cash > 0)).mean()), "cash_median": float(np.median(total)),
                         "cash_p5": float(np.percentile(total, 5)), "cash_p95": float(np.percentile(total, 95))})
    return pd.DataFrame(rows)


def run_all(inputs, out_dir=cfg.RESULTS_DIR, n=cfg.DEFAULT_DRAWS, seed=cfg.DEFAULT_SEED):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_activity, totals, drivers, credit_rows = main_results(inputs, n, seed)
    by_activity.round(4).to_csv(out / "results_by_activity.csv")
    totals.round(3).to_csv(out / "process_total.csv")
    drivers.round(3).to_csv(out / "drivers.csv", index=False)
    (out / "credit_extras.json").write_text(json.dumps(credit_extras(inputs, n, seed, credit_rows), indent=2))
    curve, breakeven = share_curve(inputs, n, seed)
    curve.to_csv(out / "share_curve.csv", index=False)
    (out / "share_break_even.json").write_text(json.dumps(breakeven, indent=2))
    frontier(inputs, seed).to_csv(out / "frontier.csv")
    (out / "waterfall.json").write_text(json.dumps(waterfall(inputs, n, seed), indent=2))
    for tag, table in cash_curves(inputs, n, seed).items():
        table.to_csv(out / f"cash_release_{tag}.csv", index=False)
    (out / "release_share_breakeven.json").write_text(json.dumps(release_share_breakeven(inputs, n, seed), indent=2))
    (out / "radar.json").write_text(json.dumps(radar(inputs), indent=2))
    gate_tradeoff(inputs).to_csv(out / "gate_tradeoff.csv", index=False)
    release_rule(inputs, n, seed).round(4).to_csv(out / "release_rule.csv", index=False)
    (out / "expected_allocation.json").write_text(json.dumps(expected_allocation(inputs, n, seed), indent=2))
