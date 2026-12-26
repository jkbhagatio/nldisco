"""Draw the ICML linear-baseline figure using the saved comparisons only."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from beartype import beartype
from matplotlib.axes import Axes

from experiments.synthetic.scripts.pca_supplement import display_scale

ICA = Path(__file__).resolve().parent
PCA = ICA.with_name("pca")
OUTPUT = ICA.parents[3] / "paper/icml_paper/figures/linear_baselines.pdf"
BLUE, ORANGE = "#2166a4", "#ba5317"


@beartype
def direction_panel(ax: Axes, result: dict, runs: list, crossing: bool) -> None:
    """Show the same signed axis in the crossing and track-wide comparisons."""
    pc = result["best_oriented_clean_auc"] if crossing else 1 - result["right_global_auc"]
    key = "clean_auc" if crossing else "global_auc"
    ax.axhline(0.5, color=".6", ls=":", lw=0.9)
    ax.scatter(0, pc, color=BLUE, s=17)
    for i, run in enumerate(runs):
        ax.scatter(1 + (i - 2) * 0.085, run["direction"][key], color=ORANGE, s=12)
    ax.set(
        xticks=[0, 1],
        xticklabels=["PCA", "ICA"],
        xlim=(-0.45, 1.45),
        ylim=(0.36, 1.04),
        yticks=[0.4, 0.6, 0.8, 1.0],
        ylabel="AUROC",
    )
    ax.tick_params(labelbottom=not crossing)
    ax.set_title("Crossings" if crossing else "Full track", fontsize=9)


@beartype
def main() -> None:
    """Plot PC and IC tuning in the orientation stored by each baseline."""
    with (PCA / "spatial_independent_winners.csv").open() as stream:
        pcs = list(csv.DictReader(stream))
    with (PCA / "direction_all_candidates.csv").open() as stream:
        pc4 = next(row for row in csv.DictReader(stream) if row["pc"] == "4")
    runs = json.loads((ICA / "summary.json").read_text())["runs"]
    assert pc4["pc"] == "4" and float(pc4["right_clean_auc"]) < 0.5
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
        }
    )
    fig = plt.figure(figsize=(7.25, 2.95))
    grid = fig.add_gridspec(
        2, 4, left=0.07, right=0.735, bottom=0.17, top=0.88, hspace=0.42, wspace=0.19
    )
    with np.load(PCA / "diagnostics.npz") as pca, np.load(ICA / "diagnostics.npz") as ica:
        x = ica["position_centers"]
        for col, pc in enumerate(pcs):
            target = display_scale(ica["exact_fields"][col])
            for row in range(2):
                ax = fig.add_subplot(grid[row, col])
                ax.axhline(0, color=".87", lw=0.6)
                if row == 0:
                    curve = pca["spatial_tuning"][int(pc["pc"]) - 1]
                    ax.plot(x, display_scale(int(pc["orientation"]) * curve), color=BLUE, lw=1.35)
                    title = ("Cell 1", "Cell 2", "Cell 3, broad", "Cell 4, narrow")[col]
                    ax.set_title(title, fontsize=9)
                else:
                    for run in runs:
                        ic = run["independent"]["oriented_ic"][col]
                        curve = ica["spatial_tuning"][run["seed"], abs(ic) - 1]
                        ax.plot(
                            x, display_scale(np.sign(ic) * curve), color=ORANGE, lw=1, alpha=0.7
                        )
                ax.plot(x, target, color=".12", lw=1.05, ls="--")
                ax.set(
                    xlim=(0, 1),
                    ylim=(-2.6, 3.6),
                    xticks=[0, 0.5, 1],
                    xticklabels=["0", "0.5", "1"],
                    yticks=[-2, 0, 2],
                )
                ax.tick_params(labelleft=col == 0, labelbottom=row == 1)
                if col == 0:
                    ax.set_ylabel("PCA (z)" if row == 0 else "ICA (z)")
    fig.text(0.405, 0.02, "Position on track (m)", ha="center")
    for label, y in (("a", 0.905), ("b", 0.487)):
        fig.text(0.006, y, label, size=10, weight="bold")
    fig.text(0.769, 0.905, "c", size=10, weight="bold")
    for y, crossing in ((0.587, True), (0.17, False)):
        ax = fig.add_axes((0.851, y, 0.14, 0.293))
        direction_panel(ax, {k: float(v) for k, v in pc4.items() if "auc" in k}, runs, crossing)
    fig.savefig(OUTPUT, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
