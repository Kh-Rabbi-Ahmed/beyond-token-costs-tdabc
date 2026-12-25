import json

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path
from scipy.stats import gaussian_kde

from . import config as cfg
from . import model, style
from .logdata import C
from .style import plt

NAVY, GOLD, RED, GREY, TEAL, SLATE = cfg.NAVY, cfg.GOLD, cfg.RED, cfg.GREY, cfg.TEAL, cfg.SLATE
ACTIVITY, CASE = C["activity"], C["case"]
integrate = getattr(np, "trapezoid", None) or np.trapz


def process_topology(log, months, out_dir, top_edges=70):
    hours = log.groupby(ACTIVITY)["human_minutes"].sum() / 60 / months
    following = log.assign(next_activity=log.groupby(CASE)[ACTIVITY].shift(-1))
    edges = following[following["next_activity"].notna() & (following[ACTIVITY] != following["next_activity"])]
    edges = edges.groupby([ACTIVITY, "next_activity"]).size().sort_values(ascending=False)
    activities = [a for a in hours.index if a in cfg.ACTIVITY_CLASS]
    sequence = []
    for name in cfg.CLASS_ORDER:
        sequence += sorted([a for a in activities if cfg.ACTIVITY_CLASS[a] == name], key=lambda a: -hours[a]) + [None]
    sequence = sequence[:-1]
    slot, cursor = {}, 0.0
    for activity in sequence:
        if activity is None:
            cursor += 0.9
            continue
        slot[activity] = cursor
        cursor += 1
    angle = {a: np.pi / 2 - 2 * np.pi * (v / cursor) for a, v in slot.items()}
    position = {a: np.array([np.cos(t), np.sin(t)]) for a, t in angle.items()}
    figure, axis = plt.subplots(figsize=(7.2, 7.2))
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_xlim(-1.75, 1.75)
    axis.set_ylim(-2.05, 1.55)
    selected = [(s, d, w) for (s, d), w in edges.items() if s in position and d in position][:top_edges]
    heaviest = max(w for _, _, w in selected) if selected else 1
    for source, target, weight in sorted(selected, key=lambda e: e[2]):
        start, end = position[source], position[target]
        path = Path([start, 0.12 * (start + end), end], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        axis.add_patch(PathPatch(path, fc="none", ec=cfg.CLASS_COLOR[cfg.ACTIVITY_CLASS[source]], lw=0.4 + 3.6 * np.sqrt(weight / heaviest), alpha=0.42 + 0.3 * (weight / heaviest)))
    largest = hours[activities].max()
    modelled = (cfg.CREDIT_ACTIVITY, cfg.COMPLETE_ACTIVITY)
    for activity in position:
        radius = 0.018 + 0.075 * np.sqrt(max(hours[activity], 0) / largest)
        point = position[activity]
        axis.add_patch(Circle(point, radius, fc=cfg.CLASS_COLOR[cfg.ACTIVITY_CLASS[activity]], ec="white", lw=0.8, zorder=3))
        if activity in modelled:
            axis.add_patch(Circle(point, radius + 0.03, fc="none", ec=RED, lw=1.6, zorder=4))
        theta = angle[activity]
        rotation, align = np.degrees(theta), "left"
        if np.cos(theta) < 0:
            rotation += 180
            align = "right"
        label = activity.replace("application", "appl.")
        text = f"{label}  {hours[activity]:.0f} h" if hours[activity] >= 1 else label
        axis.text(1.17 * np.cos(theta) * (1 + radius * 0.6), 1.17 * np.sin(theta) * (1 + radius * 0.6), text, rotation=rotation, ha=align, va="center",
                  rotation_mode="anchor", fontsize=6.4, fontweight="bold" if activity in modelled else "normal")
    axis.text(0, 0.06, f"{len(position)} activities", ha="center", fontsize=10, fontweight="bold", color=NAVY)
    axis.text(0, -0.08, f"{hours[activities].sum():,.0f} human h / month", ha="center", fontsize=8, color=SLATE)
    handles = [Line2D([0], [0], marker="o", color="w", mfc=cfg.CLASS_COLOR[c], ms=7, label=cfg.CLASS_LABEL[c]) for c in cfg.CLASS_ORDER if any(cfg.ACTIVITY_CLASS[a] == c for a in position)]
    handles.append(Line2D([0], [0], marker="o", color="w", mfc="none", mec=RED, ms=8, mew=1.6, label="Modelled with an agent"))
    axis.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.01))
    axis.text(-1.7, -2.02, "Node size: human hours per month. Ribbons: most frequent directly-follows flows.", fontsize=6.5, color=SLATE)
    style.save(figure, "fig_topology", out_dir)


def effort_concentration(log, out_dir):
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for activity, color in ((cfg.CREDIT_ACTIVITY, NAVY), (cfg.COMPLETE_ACTIVITY, GOLD)):
        minutes = log[log[ACTIVITY] == activity].groupby(CASE)["human_minutes"].sum()
        minutes = np.sort(minutes[minutes > 0].values)
        cumulative = np.cumsum(minutes) / minutes.sum()
        fraction = np.arange(1, len(minutes) + 1) / len(minutes)
        gini = 1 - 2 * integrate(cumulative, fraction)
        top20 = 1 - cumulative[int(0.8 * len(minutes)) - 1]
        label = activity.replace(" application", "")
        axes[0].plot(fraction, cumulative, color=color, lw=2, label=f"{label} (Gini {gini:.2f})")
        axes[1].plot(minutes, np.linspace(0, 100, len(minutes)), color=color, lw=2)
        for q in (50, 90):
            axes[1].axvline(np.percentile(minutes, q), color=color, ls=":", lw=0.9)
        axes[0].annotate(f"top 20% of tasks:\n{top20 * 100:.0f}% of minutes", xy=(0.8, cumulative[int(0.8 * len(minutes)) - 1]),
                         xytext=(0.28, 0.58 if color == NAVY else 0.30), fontsize=7, color=color, arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8})
    axes[0].plot([0, 1], [0, 1], color="k", lw=0.7, ls="--")
    axes[0].set_xlabel("Cumulative share of tasks (sorted by minutes)")
    axes[0].set_ylabel("Cumulative share of minutes")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    axes[0].set_title("(a) Concentration of effort", fontsize=8.5, loc="left")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Minutes per task (log scale)")
    axes[1].set_ylabel("Percentile of tasks")
    axes[1].set_title("(b) Heavy tails: dotted = p50, p90", fontsize=8.5, loc="left")
    plt.tight_layout()
    style.save(figure, "fig_lorenz", out_dir)


def credit_score_leak(log, out_dir):
    first_validation = log[log[ACTIVITY] == cfg.CREDIT_ACTIVITY].groupby(CASE)["time"].min()
    scored = log[(log[ACTIVITY] == "O_Create Offer") & (log[C["credit_score"]] > 0)].groupby(CASE)["time"].min()
    accepted = log[log[ACTIVITY] == "O_Accepted"].groupby(CASE)["time"].min()
    score_offset = (scored - first_validation).dropna().dt.total_seconds() / 3600
    accept_offset = (accepted - first_validation).dropna().dt.total_seconds() / 3600
    has_accept = log[ACTIVITY].eq("O_Accepted").groupby(log[CASE]).any()
    has_score = (log[C["credit_score"]] > 0).groupby(log[CASE]).any()
    with_accept = float(has_score[has_accept].mean() * 100)
    without_accept = float(has_score[~has_accept].mean() * 100) if (~has_accept).any() else float("nan")
    figure = plt.figure(figsize=(7.2, 4.6))
    grid = figure.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=0.5, wspace=0.3)
    axis = figure.add_subplot(grid[0, :])
    x = np.linspace(-600, 600, 600)
    for offset, color, label in ((score_offset, GREY, "Scored offer created"), (accept_offset, RED, "O_Accepted")):
        values = offset.clip(-600, 600).values
        if len(values) > 5:
            density = gaussian_kde(values)(x)
            axis.fill_between(x, 0, density / density.max(), color=color, alpha=0.4, label=f"{label} (median {np.median(offset):+.0f} h)")
            axis.axvline(np.median(offset), color=color, lw=1.4)
    axis.axvline(0, color="k", lw=1.6)
    axis.text(4, 1.03, "first validation event", fontsize=7, va="bottom")
    axis.set_ylim(0, 1.2)
    axis.set_yticks([])
    axis.set_xlabel("Hours relative to the first W_Validate event")
    axis.legend(frameon=False, fontsize=7, loc="upper left")
    axis.annotate("score looks available\nbefore validation", xy=(np.median(score_offset), 0.5), xytext=(-540, 0.78), fontsize=7, arrowprops={"arrowstyle": "->", "lw": 0.8})
    axis.annotate("...but its value is fixed here", xy=(np.median(accept_offset), 0.5), xytext=(180, 0.85), fontsize=7, color=RED, arrowprops={"arrowstyle": "->", "color": RED, "lw": 0.8})
    bars = figure.add_subplot(grid[1, 0])
    bars.bar(["with O_Accepted", "without O_Accepted"], [with_accept, without_accept], color=[RED, GREY])
    bars.set_ylabel("% of cases with a score")
    bars.set_title("Score exists only after acceptance", fontsize=8, loc="left")
    for i, value in enumerate([with_accept, without_accept]):
        bars.text(i, value + 2, f"{value:.3g}%", ha="center", fontsize=7.5)
    bars.set_ylim(0, 112)
    note = figure.add_subplot(grid[1, 1])
    note.axis("off")
    note.text(0, 0.9, "Protocol for any log feature", fontweight="bold", fontsize=8, color=NAVY)
    note.text(0, 0.15, "1. Timing: is the event before the decision?\n2. Origin: which later event determines the value?\n3. Drop strata that are outcome-defined.", fontsize=7.5, va="bottom")
    style.save(figure, "fig_leak", out_dir)
    return {
        "cases": int(len(score_offset)),
        "median_score_offset_hours": float(score_offset.median()),
        "median_accept_offset_hours": float(accept_offset.median()),
        "score_share_with_accept": with_accept,
        "score_share_without_accept": without_accept,
    }


def log_replay(log, inputs, out_dir, draws=2000, seed=cfg.DEFAULT_SEED):
    start = log["time"].min()
    activities = (cfg.COMPLETE_ACTIVITY, cfg.CREDIT_ACTIVITY)
    first = log[log[ACTIVITY].isin(activities)].groupby([ACTIVITY, CASE])["time"].min().reset_index()
    first["bin"] = ((first["time"] - start).dt.total_seconds() / 86400 / 30.44).astype(int)
    span = (log["time"].max() - start).total_seconds() / 86400 / 30.44
    bins = int(np.floor(span))
    first = first[first["bin"] < bins]
    volume = {a: np.bincount(first[first[ACTIVITY] == a]["bin"], minlength=bins).astype(float) for a in activities}
    factor = {a: v / v.mean() for a, v in volume.items()}
    _, credit_rows = model.simulate(inputs.credit, 1.0, inputs.anchor, draws, seed)
    _, complete_rows = model.simulate(inputs.complete, 0.5, inputs.anchor, draws, seed)
    figure, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True, gridspec_kw={"height_ratios": [1, 1.5]})
    months = np.arange(1, bins + 1)
    axes[0].bar(months, volume[cfg.COMPLETE_ACTIVITY], color=GOLD, alpha=0.85, label="W_Complete application (tasks)")
    axes[0].plot(months, volume[cfg.CREDIT_ACTIVITY], color=NAVY, marker="o", ms=3.5, lw=1.5, label="W_Validate application (tasks)")
    axes[0].set_ylabel("Tasks started per 30 days")
    axes[0].legend(frameon=False, fontsize=7, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ends = {}
    for release, color in ((0, RED), (0.5, NAVY), (1.0, TEAL)):
        monthly = np.zeros((draws, bins))
        for i in range(draws):
            for row, scale in ((complete_rows[i], factor[cfg.COMPLETE_ACTIVITY]), (credit_rows[i], factor[cfg.CREDIT_ACTIVITY])):
                if row["value"] > 0:
                    monthly[i] += (release * cfg.WAGE_PER_HOUR * row["hours"] - row["vendor"] - row["governance"] - row["money"]) * scale
        cumulative = np.cumsum(monthly, axis=1)
        median = np.median(cumulative, 0)
        axes[1].plot(months, median, color=color, lw=2, label=f"release {release:g}")
        axes[1].fill_between(months, np.percentile(cumulative, 5, 0), np.percentile(cumulative, 95, 0), color=color, alpha=0.12)
        ends[f"release_{release:g}"] = float(median[-1])
    axes[1].axhline(0, color="k", lw=0.7)
    axes[1].set_ylabel("Cumulative cash, EUR")
    axes[1].yaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].set_xlabel("Month of the log (30-day bins)")
    axes[1].legend(frameon=False, fontsize=7, title="Capacity release $\\phi$", title_fontsize=7, loc="upper left")
    style.save(figure, "fig_replay", out_dir)
    return {"months": bins, "cumulative_cash_at_end": ends, "monthly_volume": {k: v.tolist() for k, v in volume.items()}}


def build_all(log, months, inputs, out_dir=cfg.FIGURES_DIR, results_dir=cfg.RESULTS_DIR):
    style.apply()
    summary = {}
    process_topology(log, months, out_dir)
    effort_concentration(log, out_dir)
    summary["credit_score_leak"] = credit_score_leak(log, out_dir)
    summary["log_replay"] = log_replay(log, inputs, out_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "log_figures_summary.json").write_text(json.dumps(summary, indent=2))
