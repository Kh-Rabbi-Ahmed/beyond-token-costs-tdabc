import json

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from . import config as cfg
from . import style
from .style import plt

NAVY, GOLD, RED, GREY, TEAL = cfg.NAVY, cfg.GOLD, cfg.RED, cfg.GREY, cfg.TEAL


def read_json(path):
    with open(path) as handle:
        return json.load(handle)


def break_even_cost(results_dir, out_dir):
    table = pd.read_csv(results_dir / "results_by_activity.csv", index_col=0)
    labels = ["W_Validate\n(credit decision)", "W_Complete\nshare 0.5", "W_Complete\nshare 1.0"]
    assumed = table["assumed_cost_med"].values
    median, low, high = table["be_cost_med"].values, table["be_cost_p5"].values, table["be_cost_p95"].values
    x = np.arange(3)
    figure, axis = plt.subplots(figsize=(5.6, 3.0))
    axis.errorbar(x + 0.12, median, yerr=[median - low, high - median], fmt="o", color=NAVY, capsize=4, label="Break-even (median, 5-95%)")
    axis.scatter(x - 0.12, assumed, marker="s", color=RED, label="Assumed (median)", zorder=3)
    for i in range(3):
        text = f"{assumed[i]:,.0f}" if assumed[i] > 50 else f"{assumed[i]:.1f}"
        axis.text(x[i] - 0.2, assumed[i], text, ha="right", va="center", fontsize=7, color=RED)
        axis.text(x[i] + 0.2, median[i], f"{median[i]:,.0f}", ha="left", va="center", fontsize=7, color=NAVY)
    axis.set_yscale("log")
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("EUR per wrong decision")
    axis.set_xlim(-0.6, 2.7)
    axis.legend(frameon=False, loc="upper right", fontsize=7.5)
    plt.tight_layout()
    style.save(figure, "fig_breakeven_cost", out_dir)


def share_dependence(results_dir, out_dir):
    curve = pd.read_csv(results_dir / "share_curve.csv")
    breakeven = read_json(results_dir / "share_break_even.json")["share_where_half_of_draws_pay"]
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.8))
    panels = (
        (axes[0], "saving", "Saving, % of addressable cost", "(a) Saving"),
        (axes[1], "hours", "Net hours freed per month", "(b) Net hours"),
    )
    for axis, key, label, title in panels:
        axis.plot(curve["share"], curve[f"{key}_med"], color=NAVY)
        axis.fill_between(curve["share"], curve[f"{key}_p5"], curve[f"{key}_p95"], color=NAVY, alpha=0.16)
        axis.axvline(breakeven, ls="--", color=RED, lw=1)
        axis.axvline(0.5, ls=":", color="k", lw=0.8)
        axis.set_xlabel("Addressable share")
        axis.set_ylabel(label)
        axis.set_title(title)
    axes[2].plot(curve["share"], curve["p_pos"] * 100, color=TEAL)
    axes[2].axhline(50, color=GREY, lw=0.7)
    axes[2].axvline(breakeven, ls="--", color=RED, lw=1)
    axes[2].axvline(0.5, ls=":", color="k", lw=0.8)
    axes[2].set_xlabel("Addressable share")
    axes[2].set_ylabel("Draws in which deployment pays, %")
    axes[2].set_title("(c) Pr(E>0)")
    axes[2].text(breakeven + 0.02, 8, f"break-even\nshare {breakeven:.2f}", color=RED, fontsize=7)
    plt.tight_layout()
    style.save(figure, "fig_share", out_dir)


def deployment_frontier(results_dir, out_dir):
    grid = pd.read_csv(results_dir / "frontier.csv", index_col=0)
    catches = grid.columns.astype(float).values
    agreements = grid.index.values
    figure, axis = plt.subplots(figsize=(5.4, 4.2))
    image = axis.imshow(
        grid.values * 100,
        origin="lower",
        extent=[catches[0] - 0.0208, catches[-1] + 0.0208, agreements[0] - 0.0083, agreements[-1] + 0.0083],
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=100,
    )
    contours = axis.contour(catches, agreements, grid.values, levels=[0.1, 0.5], colors=[GOLD, RED], linewidths=1.2)
    axis.clabel(contours, fmt={0.1: "10%", 0.5: "50%"}, fontsize=7)
    axis.add_patch(Rectangle((0.50, 0.80), 0.45, 0.18, fill=False, ec="k", ls="--", lw=1))
    axis.text(0.505, 0.805, "default prior", fontsize=7)
    axis.add_patch(Rectangle((0.90, 0.95), 0.09, 0.045, fill=False, ec=TEAL, lw=1.4))
    axis.text(0.985, 0.948, "optimistic\nprior", fontsize=7, color=TEAL, va="top", ha="right")
    axis.set_xlabel("Catch rate of human denials $q$")
    axis.set_ylabel("Approval agreement $a_{app}$")
    colorbar = plt.colorbar(image, ax=axis)
    colorbar.set_label("Draws in which deployment pays, %")
    plt.tight_layout()
    style.save(figure, "fig_frontier", out_dir)


def cost_bridge(results_dir, out_dir):
    parts = read_json(results_dir / "waterfall.json")
    freed = parts["legacy"] - parts["oversight"] - parts["escalated"] - parts["setup"] - parts["rework"]
    steps = [
        ("Legacy\ncost", parts["legacy"], "total"),
        ("Over-\nsight", -parts["oversight"], "cut"),
        ("Escal.\nhandling", -parts["escalated"], "cut"),
        ("Escal.\nset-up", -parts["setup"], "cut"),
        ("Rework", -parts["rework"], "cut"),
        ("Labor\nfreed", freed, "subtotal"),
        ("AI\nattempts", -parts["ai"], "cost"),
        ("Gover-\nnance", -parts["governance"], "cost"),
        ("Economic\nvalue", parts["value"], "final"),
    ]
    palette = {"total": GREY, "subtotal": NAVY, "final": TEAL}
    figure, axis = plt.subplots(figsize=(7.0, 3.2))
    running = 0.0
    for i, (_, amount, kind) in enumerate(steps):
        if kind in palette:
            axis.bar(i, amount, color=palette[kind])
            running = amount
            axis.text(i, amount + 120, f"{abs(amount):,.0f}", ha="center", fontsize=7)
        else:
            axis.bar(i, amount, bottom=running, color=RED if kind == "cut" else GOLD)
            axis.text(i, running + 120, f"{abs(amount):,.0f}", ha="center", fontsize=7)
            running += amount
    axis.set_xticks(range(len(steps)))
    axis.set_xticklabels([s[0] for s in steps], fontsize=7.2)
    axis.set_ylabel("EUR per month")
    axis.set_ylim(0, 7400)
    plt.tight_layout()
    style.save(figure, "fig_waterfall", out_dir)


def driver_tornado(results_dir, out_dir):
    names = {
        "rework": "Rework multiple",
        "rho": "Oversight share",
        "gov_low": "Governance, limited risk",
        "repeat": "Retry repeat probability",
        "delta": "Retry decay",
        "ai_cost": "AI cost per attempt",
        "sigma": "Set-up share",
        "gov_high": "Governance, high-risk",
        "catch": "Catch rate (credit)",
        "agree": "Approval agreement (credit)",
        "margin": "Lost margin (false reject)",
        "pd": "PD of denied applicants",
    }
    drivers = pd.read_csv(results_dir / "drivers.csv")
    drivers["label"] = drivers["parameter"].map(names)
    drivers = drivers.reindex(drivers["spearman"].abs().sort_values().index)
    figure, axis = plt.subplots(figsize=(5.6, 3.3))
    axis.barh(drivers["label"], drivers["spearman"], color=[NAVY if v < 0 else TEAL for v in drivers["spearman"]])
    for y, value in enumerate(drivers["spearman"]):
        axis.text(value + (0.012 if value >= 0 else -0.012), y, f"{value:+.2f}", va="center", ha="left" if value >= 0 else "right", fontsize=7)
    axis.axvline(0, color="k", lw=0.7)
    axis.set_xlim(-0.55, 0.3)
    axis.set_xlabel("Spearman correlation with the process saving")
    plt.tight_layout()
    style.save(figure, "fig_tornado", out_dir)


def strategy_radar(results_dir, out_dir):
    data = read_json(results_dir / "radar.json")
    labels = ["Cost\nefficiency", "Hours\nfreed", "Error\nsafety", "Governance\nheadroom", "Robustness\nPr(E>0)"]
    angles = np.linspace(0, 2 * np.pi, 5, endpoint=False).tolist()
    angles += angles[:1]
    styles = (
        ("ungated", GREY, "--", "AI, no gate"),
        ("fixed", GOLD, "-.", "Fixed gate (0.7)"),
        ("optimal", NAVY, "-", "Optimal gate (adopter)"),
        ("prepare", TEAL, "-", "AI prepares, human decides"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), subplot_kw={"polar": True})
    for axis, (title, metrics) in zip(axes, data.items()):
        for key, color, line, label in styles:
            m = metrics[key]
            values = [m["cost_efficiency"], m["hours_freed"], m["error_safety"], m["governance_headroom"], m["robustness"]]
            values += values[:1]
            axis.plot(angles, values, color=color, ls=line, lw=1.8)
            axis.fill(angles, values, color=color, alpha=0.10, label=label)
        axis.set_xticks(angles[:-1])
        axis.set_xticklabels(labels, fontsize=7)
        axis.set_ylim(0, 1)
        axis.set_yticks([0.25, 0.5, 0.75, 1.0])
        axis.set_yticklabels([".25", ".50", ".75", "1.0"], fontsize=6)
        axis.set_title(title, fontsize=8.5, pad=16)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.1), ncol=4, frameon=False, fontsize=7)
    style.save(figure, "fig_radar", out_dir)


def gate_tradeoff_3d(results_dir, out_dir):
    table = pd.read_csv(results_dir / "gate_tradeoff.csv")
    single = table[table["retries"] == 0]
    retried = table[table["retries"] == 3]
    floor = table["value"].min() - 200
    best = table.loc[table["value"].idxmax()]
    figure = plt.figure(figsize=(6.9, 4.9))
    axis = figure.add_subplot(111, projection="3d")
    for frame, color, line, label in ((single, GREY, "--", "one attempt (k=0)"), (retried, None, "-", "up to 3 retries (k=3)")):
        x, y, z = frame["escalation"] * 100, frame["false_accept"] * 100, frame["value"]
        axis.plot(x, y, np.full(len(z), floor), color="#c8ccd4", lw=1.0, ls=line)
        if color:
            axis.plot(x, y, z, color=color, lw=1.4, ls=line, label=label)
        else:
            scatter = axis.scatter(x, y, z, c=frame["threshold"], cmap="viridis", s=11, depthshade=False)
            axis.plot(x, y, z, color="#3a6d8c", lw=0.8, alpha=0.6, label=label)
    for threshold in (0.3, 0.5, 0.7, 0.9):
        row = retried.iloc[int(np.argmin(abs(retried["threshold"].values - threshold)))]
        point = (row["escalation"] * 100, row["false_accept"] * 100, row["value"])
        axis.plot([point[0]] * 2, [point[1]] * 2, [floor, point[2]], color="#9aa3b2", lw=0.7, ls=":")
        axis.scatter([point[0]], [point[1]], [point[2]], s=24, c="white", edgecolor=NAVY, zorder=9, depthshade=False)
        axis.text(point[0], point[1], point[2] + 150, f"$\\tau$={threshold}", fontsize=7, ha="center")
    axis.scatter([best["escalation"] * 100], [best["false_accept"] * 100], [best["value"]], marker="*", s=210, c=RED, edgecolor="white", depthshade=False, zorder=10,
                 label=f"Optimal gate ($\\tau$={best['threshold']:.3f}, k={int(best['retries'])})")
    first = single.iloc[0]
    axis.scatter([first["escalation"] * 100], [first["false_accept"] * 100], [first["value"]], marker="s", s=40, c=GREY, depthshade=False, label="No gate")
    axis.scatter([100], [0], [retried["value"].iloc[-1]], marker="D", s=36, c=GOLD, depthshade=False, label="Escalate all")
    axis.set_xlabel("Escalation rate (%)")
    axis.set_ylabel("False-accept rate (%)")
    axis.set_zlabel("")
    figure.text(0.03, 0.5, "Economic value, EUR / month", rotation=90, va="center", fontsize=8.5)
    axis.set_zlim(floor, table["value"].max() + 300)
    axis.set_box_aspect((1.2, 1, 0.8))
    axis.view_init(elev=24, azim=-128)
    colorbar = figure.colorbar(scatter, ax=axis, shrink=0.5, pad=0.12)
    colorbar.set_label("Confidence threshold $\\tau$ (k=3 curve)")
    axis.legend(loc="upper left", frameon=False, fontsize=7, bbox_to_anchor=(0.04, 0.98))
    figure.subplots_adjust(left=0.1, right=0.98)
    style.save(figure, "fig_pareto", out_dir)


def draw_alluvial(axis, columns, flows, gap=0.04, width=0.035):
    total = max(sum(v for _, v, _ in column) for column in columns)
    positions = {}
    for index, column in enumerate(columns):
        span = sum(v for _, v, _ in column) + gap * total * (len(column) - 1)
        y = (total - span) / 2 + span
        for name, value, color in column:
            positions[(index, name)] = [y, y - value, color, value]
            axis.add_patch(Rectangle((index - width / 2, y - value), width, value, fc=color, ec="white", lw=0.5, zorder=3))
            y -= value + gap * total
    out_used = {key: positions[key][0] for key in positions}
    in_used = {key: positions[key][0] for key in positions}
    for index, source, target, value, color in sorted(flows, key=lambda f: (f[0], positions[(f[0], f[1])][0], positions[(f[0] + 1, f[2])][0])):
        key_a, key_b = (index, source), (index + 1, target)
        ya, yb = out_used[key_a], in_used[key_b]
        xs = np.linspace(index + width / 2, index + 1 - width / 2, 40)
        smooth = (1 - np.cos(np.pi * (xs - xs[0]) / (xs[-1] - xs[0]))) / 2
        top = ya + (yb - ya) * smooth
        bottom = (ya - value) + ((yb - value) - (ya - value)) * smooth
        axis.fill_between(xs, bottom, top, color=color, alpha=0.45, lw=0)
        out_used[key_a] -= value
        in_used[key_b] -= value
    return positions, total


def hours_alluvial(results_dir, profile, out_dir):
    allocation = read_json(results_dir / "expected_allocation.json")
    hours = profile["hours_per_month"]
    class_hours = {}
    for activity, value in hours.items():
        name = cfg.ACTIVITY_CLASS.get(activity, "unclassified")
        class_hours[name] = class_hours.get(name, 0.0) + value
    credit_hours = hours[cfg.CREDIT_ACTIVITY]
    decision_hours = class_hours["decision"]
    other_decisions = decision_hours - credit_hours
    mixed_hours = class_hours["mixed"]
    addressable = allocation["addressable_hours"]
    not_modelled = sum(v for k, v in class_hours.items() if k not in ("decision", "mixed"))
    stay = credit_hours + other_decisions + (mixed_hours - addressable) + not_modelled + allocation["stays_human"]
    first = [
        (f"Decision ({decision_hours:.0f} h)", decision_hours, cfg.NAVY),
        (f"Mixed ({mixed_hours:.0f} h)", mixed_hours, cfg.GOLD),
        (f"Contact, events,\nrecords ({not_modelled:.0f} h)", not_modelled, "#9aa5b8"),
    ]
    second = [
        (f"Credit decision\n(W_Validate, {credit_hours:.0f} h)", credit_hours, NAVY),
        (f"Other decisions\n({other_decisions:.0f} h)", other_decisions, "#6b84a8"),
        (f"W_Complete,\naddressable ({addressable:.0f} h)", addressable, GOLD),
        (f"W_Complete,\nnot addressable ({mixed_hours - addressable:.0f} h)", mixed_hours - addressable, "#e3d28f"),
        (f"Not modelled ({not_modelled:.0f} h)", not_modelled, "#9aa5b8"),
    ]
    third = [
        (f"Stays human\n({stay:.0f} h)", stay, "#b6bdca"),
        (f"Oversight of\naccepted ({allocation['oversight']:.0f} h)", allocation["oversight"], RED),
        (f"Escalated, incl.\nset-up ({allocation['escalated']:.0f} h)", allocation["escalated"], "#d9825b"),
        (f"Rework after\nfalse accepts ({allocation['rework']:.0f} h)", allocation["rework"], "#c0504d"),
        (f"Net hours\nfreed ({allocation['freed']:.0f} h)", allocation["freed"], TEAL),
    ]
    flows = [
        (0, first[0][0], second[0][0], credit_hours, NAVY),
        (0, first[0][0], second[1][0], other_decisions, "#6b84a8"),
        (0, first[1][0], second[2][0], addressable, GOLD),
        (0, first[1][0], second[3][0], mixed_hours - addressable, "#e3d28f"),
        (0, first[2][0], second[4][0], not_modelled, "#9aa5b8"),
        (1, second[0][0], third[0][0], credit_hours, NAVY),
        (1, second[1][0], third[0][0], other_decisions, "#6b84a8"),
        (1, second[3][0], third[0][0], mixed_hours - addressable, "#e3d28f"),
        (1, second[4][0], third[0][0], not_modelled, "#9aa5b8"),
        (1, second[2][0], third[0][0], allocation["stays_human"], "#d9c27a"),
    ]
    for k, color in zip(range(1, 5), [RED, "#d9825b", "#c0504d", TEAL]):
        flows.append((1, second[2][0], third[k][0], [allocation["oversight"], allocation["escalated"], allocation["rework"], allocation["freed"]][k - 1], color))
    flows = [f for f in flows if f[3] > 1e-6]
    figure, axis = plt.subplots(figsize=(7.4, 4.1))
    positions, total = draw_alluvial(axis, [first, second, third], flows)
    right = []
    for (index, name), (top, bottom, color, value) in positions.items():
        centre = (top + bottom) / 2
        if index == 0:
            axis.text(-0.055, centre, name, ha="right", va="center", fontsize=6.6)
        elif index == 1:
            axis.text(1, centre, name, ha="center", va="center", fontsize=6.2, bbox={"fc": "white", "ec": "none", "alpha": 0.78, "pad": 1.2}, zorder=6)
        else:
            right.append((centre, name))
    right.sort(key=lambda item: -item[0])
    spacing = 0.085 * total
    placed = []
    for k, (centre, _) in enumerate(right):
        placed.append(centre if k == 0 else min(centre, placed[-1] - spacing))
    for (centre, name), y in zip(right, placed):
        axis.plot([2.02, 2.085], [centre, y], color="#9aa3b2", lw=0.6)
        axis.text(2.095, y, name, ha="left", va="center", fontsize=6.6)
    axis.set_xlim(-0.75, 2.8)
    axis.set_ylim(-0.28 * total, 1.04 * total)
    axis.axis("off")
    style.save(figure, "fig_alluvial", out_dir)


def build_all(results_dir=cfg.RESULTS_DIR, derived_dir=cfg.DERIVED_DIR, out_dir=cfg.FIGURES_DIR):
    style.apply()
    profile = pd.read_csv(derived_dir / "activity_profile.csv").set_index("activity")
    break_even_cost(results_dir, out_dir)
    share_dependence(results_dir, out_dir)
    deployment_frontier(results_dir, out_dir)
    cost_bridge(results_dir, out_dir)
    driver_tornado(results_dir, out_dir)
    strategy_radar(results_dir, out_dir)
    gate_tradeoff_3d(results_dir, out_dir)
    hours_alluvial(results_dir, profile, out_dir)
