import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as cfg


def apply():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def save(figure, name, directory=cfg.FIGURES_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(directory / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(figure)
