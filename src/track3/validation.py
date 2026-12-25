import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from . import config as cfg
from . import model, style
from .style import plt

ACCURACIES = (0.5, 0.7, 0.9)
THRESHOLDS = (0.4, 0.6, 0.8)
RETRY_BOUNDS = (0, 2, 4)
DECAY = 0.8
WRONG_SHAPE = 4.0
DRAWS = 300000


def simulate_gate(accuracy, threshold, retries, decay, shape, draws, rng):
    attempts = np.zeros(draws)
    escalated = np.ones(draws, dtype=bool)
    false_accept = np.zeros(draws, dtype=bool)
    active = np.ones(draws, dtype=bool)
    for t in range(retries + 1):
        attempts += active
        correct = rng.random(draws) < accuracy
        score = np.where(correct, rng.beta(5, 2, draws), rng.beta(shape, shape, draws))
        accepted = active & (score >= threshold) & (rng.random(draws) <= decay**t)
        false_accept |= accepted & ~correct
        escalated &= ~accepted
        active &= ~accepted
    return attempts.mean(), escalated.mean(), false_accept.mean()


def validate(draws=DRAWS, seed=cfg.DEFAULT_SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for accuracy in ACCURACIES:
        for threshold in THRESHOLDS:
            for retries in RETRY_BOUNDS:
                attempts, escalation, false_accept = model.gate_dynamics(accuracy, WRONG_SHAPE, DECAY, 0.0, retries, np.array([threshold]))
                simulated = simulate_gate(accuracy, threshold, retries, DECAY, WRONG_SHAPE, draws, rng)
                rows.append(
                    {
                        "accuracy": accuracy,
                        "threshold": threshold,
                        "retries": retries,
                        "attempts_closed": float(attempts[0]),
                        "attempts_simulated": float(simulated[0]),
                        "escalation_closed": float(escalation[0]),
                        "escalation_simulated": float(simulated[1]),
                        "false_accept_closed": float(false_accept[0]),
                        "false_accept_simulated": float(simulated[2]),
                    }
                )
    return pd.DataFrame(rows)


def plot(table, out_dir=cfg.FIGURES_DIR):
    style.apply()
    panels = (("attempts", "Expected attempts"), ("escalation", "Escalation probability"), ("false_accept", "False-accept probability"))
    colors = {0: cfg.GREY, 2: cfg.GOLD, 4: cfg.NAVY}
    figure, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for axis, (key, title) in zip(axes, panels):
        for retries, group in table.groupby("retries"):
            axis.scatter(group[f"{key}_closed"], group[f"{key}_simulated"], s=18, color=colors[retries], label=f"$k_{{\\max}}$={retries}")
        low = min(table[f"{key}_closed"].min(), table[f"{key}_simulated"].min())
        high = max(table[f"{key}_closed"].max(), table[f"{key}_simulated"].max())
        axis.plot([low, high], [low, high], color="k", lw=0.7)
        axis.set_xlabel("Closed form")
        axis.set_ylabel("Simulation (300,000 draws)")
        axis.set_title(title, fontsize=8.5)
    axes[0].legend(frameon=False, fontsize=7)
    plt.tight_layout()
    style.save(figure, "fig10_closed_form_validation", out_dir)
