"""Plots for the WoLF-PHC project (run run_experiments.py first).

Produces in results/:
  figure2a.png               reproduction of Figure 2(a): Pr(Heads) over time
  figure2a_policy_space.png  same runs, both players' policies (cycle vs spiral)
  figure2a_seeds.png         distance to the equilibrium at the end, all seeds
  adaptation.png             extension: reaction to a sudden change of opponent
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Two colours that stay distinguishable for colour-blind readers;
# the line style (solid / dotted, as in the paper) also tells them apart.
COLORS = {"WoLF-PHC": "#257de0", "PHC": "#f47230"}
STYLES = {"WoLF-PHC": "-", "PHC": ":"}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def _path(name):
    return os.path.join(RESULTS_DIR, name)


def plot_figure_2a():
    d = np.load(_path("figure2a_traces.npz"))
    fig, (ax, zoom) = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [3, 2]})
    ax.plot(d["iterations"], d["phc_player0"], STYLES["PHC"], color=COLORS["PHC"],
            lw=1.5, label="PHC: Pr(Heads)")
    ax.plot(d["iterations"], d["wolf_player0"], STYLES["WoLF-PHC"], color=COLORS["WoLF-PHC"],
            lw=1.5, label="WoLF-PHC: Pr(Heads)")
    ax.axhline(0.5, color="#9c9c9c", lw=1, ls="--", label="Nash equilibrium (0.5)")
    ax.set_xlim(0, int(d["steps"]))
    ax.set_ylim(0, 1)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Pr(Heads), player 0")
    ax.set_title("Matching Pennies, self-play (reproduction of Figure 2a)")
    ax.legend(loc="upper right")

    # Zoom on WoLF-PHC: early swings that shrink over time
    early = d["iterations"] <= 200_000
    zoom.plot(d["iterations"][early], d["wolf_player0"][early], STYLES["WoLF-PHC"],
              color=COLORS["WoLF-PHC"], lw=1.2)
    zoom.axhline(0.5, color="#9c9c9c", lw=1, ls="--")
    zoom.set_xlim(0, 200_000)
    zoom.set_ylim(0.4, 0.6)
    zoom.set_xlabel("Iterations")
    zoom.set_ylabel("Pr(Heads)")
    zoom.set_title("Zoom on WoLF-PHC, first 200 000 iterations", fontsize=11)
    fig.tight_layout()
    fig.savefig(_path("figure2a.png"), dpi=200)
    plt.close(fig)


def plot_policy_space():
    d = np.load(_path("figure2a_traces.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)
    for ax, kind, key in ((axes[0], "PHC", "phc"), (axes[1], "WoLF-PHC", "wolf")):
        ax.plot(d[f"{key}_player0"], d[f"{key}_player1"], STYLES[kind],
                color=COLORS[kind], lw=1)
        ax.plot([0.5], [0.5], "o", color="#191919", ms=8, label="Nash equilibrium")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(kind)
        ax.set_xlabel("Pr(Heads), player 0")
    axes[0].set_ylabel("Pr(Heads), player 1")
    axes[1].legend(loc="lower right")
    fig.suptitle("Joint policy trajectory over one million iterations")
    fig.tight_layout()
    fig.savefig(_path("figure2a_policy_space.png"), dpi=200)
    plt.close(fig)


def plot_seeds():
    with open(_path("figure2a_seeds.csv")) as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, kind in enumerate(("PHC", "WoLF-PHC")):
        values = [float(r["max_deviation_last_window"]) for r in rows if r["algorithm"] == kind]
        x = np.full(len(values), i) + np.linspace(-0.12, 0.12, len(values))
        ax.plot(x, values, "o", color=COLORS[kind], ms=8, label=kind)
        ax.hlines(np.mean(values), i - 0.25, i + 0.25, color="#191919", lw=2)
        ax.annotate(f"mean {np.mean(values):.3f}", (i + 0.28, np.mean(values)), va="center")
    ax.set_xticks([0, 1], ["PHC", "WoLF-PHC"])
    ax.set_xlim(-0.5, 1.9)
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("max |Pr(Heads) - 0.5| in the last 100 000 steps")
    ax.set_title("Distance to the equilibrium after training, one dot per seed")
    fig.tight_layout()
    fig.savefig(_path("figure2a_seeds.png"), dpi=200)
    plt.close(fig)


def plot_adaptation():
    d = np.load(_path("adaptation_traces.npz"))
    iters, switch, threshold = d["iterations"], int(d["phase_steps"]), float(d["threshold"])
    with open(_path("adaptation_times.csv")) as f:
        rows = list(csv.reader(f))[1:]
    times = {kind: np.nanmean([float(r[2]) for r in rows if r[0] == kind])
             for kind in ("PHC", "WoLF-PHC")}

    fig, ax = plt.subplots(figsize=(8, 4.5))
    # WoLF drawn wide underneath, PHC dotted on top: the two curves almost coincide.
    for kind, key, lw, z in (("WoLF-PHC", "wolf", 4.0, 1), ("PHC", "phc", 1.8, 2)):
        p_tails = 1.0 - d[key]          # one row per seed
        mean, std = p_tails.mean(axis=0), p_tails.std(axis=0)
        ax.plot(iters, mean, STYLES[kind], color=COLORS[kind], lw=lw, zorder=z,
                label=f"{kind}: mean of {p_tails.shape[0]} runs, "
                      f"Pr(Tails) ≥ {threshold} after {times[kind]:,.0f} steps")
        ax.fill_between(iters, mean - std, mean + std, color=COLORS[kind], alpha=0.15, lw=0)
    ax.axvline(switch, color="#191919", lw=1)
    ax.text(switch, 1.02, " opponent: Pr(Heads) 0.8 → 0.2", va="bottom")
    ax.axhline(threshold, color="#9c9c9c", lw=1, ls="--")
    ax.set_xlim(switch - 0.1 * switch, iters[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Pr(Tails) of the learner")
    ax.set_title("Adaptation to a sudden change of a fixed opponent", pad=22)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(_path("adaptation.png"), dpi=200)
    plt.close(fig)


def main():
    plot_figure_2a()
    plot_policy_space()
    plot_seeds()
    plot_adaptation()
    print("Figures written to results/")


if __name__ == "__main__":
    main()
