"""Sensitivity of our results to the learning rates alpha and delta.

The paper does not give the exact schedules for Matching Pennies. We chose
    alpha_t = 1 / (10 + t / 10000),  delta_w = 1 / (1000 + t / 2),  delta_l = 2 delta_w.
Bowling's thesis (2003, Appendix A), which repeats the experiments of the
journal version, uses for Matching Pennies
    alpha_t = 1 / (100 + t / 10000), delta_w = 1 / (20000 + t),     delta_l = 2 delta_w.

Here we change one parameter at a time around our values (and also run the
complete set of values of the paper), and we repeat the two experiments:
  1. self-play: largest |Pr(Heads) - 0.5| over the last 100,000 rounds (10 seeds);
  2. extension: rounds needed to reach Pr(Tails) >= 0.9 after the opponent
     switches from 0.8 to 0.2, and share of the large steps delta_l (20 seeds).

Usage:
    python sensitivity.py            # full analysis (about 30 minutes on 2 cores)
    python sensitivity.py --quick    # short version, to check that it runs
    python sensitivity.py --plot     # only redraw the figure from the CSV files
"""

import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np

import run_experiments as rx
from learners import PHCAgent, WoLFPHCAgent, FixedAgent

RESULTS_DIR = rx.RESULTS_DIR


class Schedule:
    """Rate 1 / (c + t / k), multiplied by `factor` (picklable, unlike a lambda)."""

    def __init__(self, c, k, factor=1.0):
        self.c, self.k, self.factor = c, k, factor

    def __call__(self, t):
        return self.factor * (1.0 / (self.c + t / self.k))


# name: (parameter studied, label of the value, alpha (c, k), delta_w (c, k), ratio)
OURS = dict(alpha=(10, 10000), delta_w=(1000, 2), ratio=2.0)
PAPER = dict(alpha=(100, 10000), delta_w=(20000, 1), ratio=2.0)
CONFIGS = {
    "ours":       ("reference",      "our values",            OURS),
    "alpha_1":    ("alpha",          "1/(1+t/10^4)",          dict(OURS, alpha=(1, 10000))),
    "alpha_100":  ("alpha",          "1/(100+t/10^4)",        dict(OURS, alpha=(100, 10000))),
    "delta_half": ("delta_w",        "1/(2000+t) = ours x 0.5", dict(OURS, delta_w=(2000, 1))),
    "delta_double": ("delta_w",      "1/(500+t/4) = ours x 2",  dict(OURS, delta_w=(500, 4))),
    "delta_paper": ("delta_w",       "1/(20000+t)",           dict(OURS, delta_w=(20000, 1))),
    "ratio_1.5":  ("ratio",          "1.5",                   dict(OURS, ratio=1.5)),
    "ratio_4":    ("ratio",          "4",                     dict(OURS, ratio=4.0)),
    "paper":      ("reference",      "values of the paper",   PAPER),
}
# The ratio delta_l / delta_w has no effect on PHC, which always uses delta_w.
ONLY_WOLF = {"ratio_1.5", "ratio_4"}


def make_agent(kind, rng, cfg):
    alpha = Schedule(*cfg["alpha"])
    delta_w = Schedule(*cfg["delta_w"])
    if kind == "PHC":
        return PHCAgent(rng, alpha=alpha, epsilon=rx.EPSILON, n_actions=2, delta=delta_w)
    delta_l = Schedule(*cfg["delta_w"], factor=cfg["ratio"])
    return WoLFPHCAgent(rng, alpha=alpha, epsilon=rx.EPSILON, n_actions=2,
                        delta_w=delta_w, delta_l=delta_l)


def jobs_for(n_seeds):
    return [(name, kind, seed) for name in CONFIGS for kind in ("PHC", "WoLF-PHC")
            if not (kind == "PHC" and name in ONLY_WOLF) for seed in range(n_seeds)]


# ---------------------------------------------------------------- 1. self-play

def _self_play_job(args):
    name, kind, seed, steps, window = args
    cfg = CONFIGS[name][2]
    rng = np.random.default_rng(seed)
    agents = (make_agent(kind, rng, cfg), make_agent(kind, rng, cfg))
    iters, p0, _ = rx.play(*agents, rx.MATCHING_PENNIES, steps, record_every=100)
    last = iters >= steps - window
    return {"config": name, "algorithm": kind, "seed": seed,
            "max_deviation_last_window": float(np.max(np.abs(p0[last] - 0.5))),
            "mean_deviation_last_window": float(np.mean(np.abs(p0[last] - 0.5)))}


# ---------------------------------------------------------------- 2. extension

def _adaptation_job(args):
    name, kind, seed, phase_steps, threshold = args
    cfg = CONFIGS[name][2]
    rng = np.random.default_rng(seed)
    learner = make_agent(kind, rng, cfg)
    opponent = FixedAgent(rng, [0.8, 1.0 - 0.8])
    losing = []

    def switch(t):
        if t == phase_steps:
            opponent.policy = [0.2, 1.0 - 0.2]

    def record_losing(t):
        if (t >= phase_steps and kind == "WoLF-PHC"
                and 1.0 - learner.policy[0] < threshold and len(losing) == t - phase_steps):
            losing.append(not learner.last_winning)

    iters, p_heads, _ = rx.play(learner, opponent, rx.MATCHING_PENNIES, 2 * phase_steps,
                                record_every=100, on_step=switch, after_step=record_losing)
    return {"config": name, "algorithm": kind, "seed": seed,
            "adaptation_time": rx.adaptation_time(iters, p_heads, phase_steps, threshold),
            "pr_tails_at_end": float(1.0 - p_heads[-1]),
            "fraction_losing": float(np.mean(losing)) if losing else float("nan")}


def _write(rows, filename):
    with open(os.path.join(RESULTS_DIR, filename), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _read(filename):
    with open(os.path.join(RESULTS_DIR, filename)) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- summary and figure

def summary():
    sp, ad = _read("sensitivity_selfplay.csv"), _read("sensitivity_adaptation.csv")
    table = []
    for name, (param, label, _) in CONFIGS.items():
        for kind in ("PHC", "WoLF-PHC"):
            dev = [float(r["max_deviation_last_window"]) for r in sp
                   if r["config"] == name and r["algorithm"] == kind]
            times = np.array([float(r["adaptation_time"]) for r in ad
                              if r["config"] == name and r["algorithm"] == kind])
            frac = [float(r["fraction_losing"]) for r in ad
                    if r["config"] == name and r["algorithm"] == kind]
            if not dev:
                continue
            table.append({
                "config": name, "parameter": param, "value": label, "algorithm": kind,
                "max_dev_mean": np.mean(dev), "max_dev_std": np.std(dev),
                "adapt_mean": np.nanmean(times) if np.any(~np.isnan(times)) else float("nan"),
                "adapt_std": np.nanstd(times) if np.any(~np.isnan(times)) else float("nan"),
                "adapt_not_reached": int(np.isnan(times).sum()), "runs": len(times),
                "pr_tails_end": np.mean([float(r["pr_tails_at_end"]) for r in ad
                                         if r["config"] == name and r["algorithm"] == kind]),
                "losing_pct": 100 * np.nanmean(frac) if kind == "WoLF-PHC" else float("nan"),
            })
    _write(table, "sensitivity_summary.csv")
    for r in table:
        print(f"  {r['config']:12s} {r['algorithm']:9s} max|p-0.5| {r['max_dev_mean']:.3f}"
              f" (std {r['max_dev_std']:.3f})   adaptation {r['adapt_mean']:8.0f}"
              f" (std {r['adapt_std']:6.0f}, not reached {r['adapt_not_reached']}/{r['runs']})"
              f"   Pr(T) end {r['pr_tails_end']:.2f}   delta_l {r['losing_pct']:.2f}%")
    return table


def plot(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plot_results  # noqa: F401  (same style as the other figures)
    from plot_results import COLORS

    order = list(CONFIGS)
    labels = {"ours": "Our values", "alpha_1": "α: c = 1", "alpha_100": "α: c = 100",
              "delta_half": "δ_win × 0.5", "delta_double": "δ_win × 2",
              "delta_paper": "δ_win = 1/(20000+t)",
              "ratio_1.5": "δ_lose/δ_win = 1.5", "ratio_4": "δ_lose/δ_win = 4",
              "paper": "Values of the paper"}
    y = np.arange(len(order))[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for i, (kind, shift, marker) in enumerate((("PHC", 0.14, "s"), ("WoLF-PHC", -0.14, "o"))):
        rows = {r["config"]: r for r in table if r["algorithm"] == kind}
        ys = [y[order.index(n)] + shift for n in order if n in rows]
        left.errorbar([rows[n]["max_dev_mean"] for n in order if n in rows], ys,
                      xerr=[rows[n]["max_dev_std"] for n in order if n in rows],
                      fmt=marker, ms=7, color=COLORS[kind], capsize=3, lw=1.5, label=kind)
        reached = [n for n in order if n in rows and not np.isnan(rows[n]["adapt_mean"])]
        right.errorbar([rows[n]["adapt_mean"] / 1000 for n in reached],
                       [y[order.index(n)] + shift for n in reached],
                       xerr=[rows[n]["adapt_std"] / 1000 for n in reached],
                       fmt=marker, ms=7, color=COLORS[kind], capsize=3, lw=1.5, label=kind)
    rows_by = {(r["config"], r["algorithm"]): r for r in table}
    for n in order:
        yy = y[order.index(n)]
        missed = [k for k in ("PHC", "WoLF-PHC") if (n, k) in rows_by
                  and rows_by[(n, k)]["adapt_not_reached"] == rows_by[(n, k)]["runs"]]
        if missed:
            pt = ", ".join(f"{k} {rows_by[(n, k)]['pr_tails_end']:.2f}" for k in missed)
            right.text(50, yy, f"0.9 never reached in 100,000 rounds\n(final Pr(Tails): {pt})",
                       ha="center", va="center", fontsize=8.5, color="#555555")
        if n in ONLY_WOLF:
            left.text(0.03, yy + 0.14, "no effect on PHC", va="center", fontsize=8.5,
                      color="#555555")
    for ax in (left, right):
        ax.axhspan(y[order.index("ours")] - 0.45, y[order.index("ours")] + 0.45,
                   color="#f0f0f0", zorder=0)
        ax.grid(axis="y", visible=False)
    left.set_yticks(y, [labels[n] for n in order])
    left.set_xlabel("max |Pr(Heads) − 0.5|, last 100,000 rounds")
    left.set_title("Self-play: distance to the equilibrium", fontsize=11)
    left.set_xlim(left=0)
    right.set_xlabel("Rounds after the switch to reach Pr(Tails) ≥ 0.9 (thousands)")
    right.set_title("Extension: adaptation time", fontsize=11)
    right.set_xlim(0, 100)
    left.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "sensitivity.png"), dpi=200)
    print("  figure written to results/sensitivity.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--plot", action="store_true", help="only redraw from the CSV files")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not args.plot:
        if args.quick:
            steps, window, n_seeds, phase = 20_000, 2_000, 2, 5_000
        else:
            steps, window, n_seeds, phase = 1_000_000, 100_000, 10, 100_000
        with Pool(args.workers) as pool:
            print("1. Self-play with each set of learning rates")
            rows = pool.map(_self_play_job,
                            [(n, k, s, steps, window) for n, k, s in jobs_for(n_seeds)])
            _write(rows, "sensitivity_selfplay.csv")
            print("2. Extension with each set of learning rates")
            rows = pool.map(_adaptation_job,
                            [(n, k, s, phase, 0.9) for n, k, s in jobs_for(2 * n_seeds)])
            _write(rows, "sensitivity_adaptation.csv")
    plot(summary())


if __name__ == "__main__":
    main()
