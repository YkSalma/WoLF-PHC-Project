"""Sensitivity of the adaptation time to the threshold on Pr(Tails).

In the extension, the adaptation time is the number of rounds after the switch
of the opponent (Pr(Heads) 0.8 -> 0.2) until the learner plays Tails with
probability >= 0.9. This threshold is a choice, so here we also use 0.80, 0.85
and 0.95. Compared with run_experiments.py and sensitivity.py:
  - the second phase lasts 200,000 rounds instead of 100,000, so that the runs
    with small steps have the time to reach the threshold;
  - the policy is read after every round instead of every 100 rounds.
The four thresholds are measured on the same runs (20 seeds). We do it for our
learning rates and for the other learning rates of sensitivity.py.

Usage:
    python sensitivity_threshold.py            # full analysis (about 5 minutes on 2 cores)
    python sensitivity_threshold.py --quick    # short version, to check that it runs
    python sensitivity_threshold.py --plot     # only redraw the figure from the CSV file
"""

import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np

import run_experiments as rx
from learners import FixedAgent
from sensitivity import CONFIGS, ONLY_WOLF, make_agent

THRESHOLDS = (0.80, 0.85, 0.90, 0.95)
RUNS_CSV = os.path.join(rx.RESULTS_DIR, "threshold_runs.csv")
SUMMARY_CSV = os.path.join(rx.RESULTS_DIR, "threshold_summary.csv")


def _job(args):
    """One run; returns one row per threshold."""
    name, kind, seed, phase_1, phase_2 = args
    rng = np.random.default_rng(seed)
    learner = make_agent(kind, rng, CONFIGS[name][2])
    opponent = FixedAgent(rng, [0.8, 1.0 - 0.8])
    times = {}          # threshold -> rounds after the switch
    losing = {}         # threshold -> share of the steps where delta_l was used
    n_losing = 0

    for t in range(phase_1 + phase_2):
        if t == phase_1:
            opponent.policy = [0.2, 1.0 - 0.2]
        if t >= phase_1:
            pr_tails = 1.0 - learner.policy[0]  # policy after t - phase_1 rounds
            for th in THRESHOLDS:
                if th not in times and pr_tails >= th:
                    times[th] = t - phase_1
                    losing[th] = n_losing / max(t - phase_1, 1)
            if len(times) == len(THRESHOLDS):
                break
        a0, a1 = learner.select_action(), opponent.select_action()
        reward = rx.MATCHING_PENNIES[a0, a1]
        learner.learn(a0, reward)
        opponent.learn(a1, -reward)
        if t >= phase_1 and kind == "WoLF-PHC":
            n_losing += not learner.last_winning

    nan = float("nan")
    return [{"config": name, "algorithm": kind, "seed": seed, "threshold": th,
             "adaptation_time": times.get(th, nan),
             "fraction_losing": losing.get(th, nan) if kind == "WoLF-PHC" else nan}
            for th in THRESHOLDS]


def _write(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summary():
    with open(RUNS_CSV) as f:
        rows = list(csv.DictReader(f))
    table = []
    for name in CONFIGS:
        for kind in ("PHC", "WoLF-PHC"):
            for th in THRESHOLDS:
                sel = [r for r in rows if r["config"] == name and r["algorithm"] == kind
                       and float(r["threshold"]) == th]
                if not sel:
                    continue
                times = np.array([float(r["adaptation_time"]) for r in sel])
                ok = times[~np.isnan(times)]
                frac = np.array([float(r["fraction_losing"]) for r in sel])
                frac = frac[~np.isnan(frac)]
                table.append({
                    "config": name, "algorithm": kind, "threshold": th,
                    "time_mean": ok.mean() if ok.size else float("nan"),
                    "time_std": ok.std() if ok.size else float("nan"),
                    "not_reached": int(np.isnan(times).sum()), "runs": len(times),
                    "losing_pct": 100 * frac.mean() if frac.size else float("nan"),
                })
    _write(table, SUMMARY_CSV)
    for r in table:
        print(f"  {r['config']:12s} {r['algorithm']:9s} {r['threshold']:.2f}  "
              f"{r['time_mean']:9.1f} (std {r['time_std']:6.1f}, not reached "
              f"{r['not_reached']}/{r['runs']})  delta_l {r['losing_pct']:.2f}%")
    return table


def plot(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_results import COLORS, STYLES

    rows = {(r["config"], r["algorithm"], r["threshold"]): r for r in table}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))

    # Left: adaptation time as a function of the threshold
    x = [100 * th for th in THRESHOLDS]
    for name, text in (("paper", "values of the thesis"), ("delta_half", "δ_win × 0.5"),
                       ("ours", "our values"), ("delta_double", "δ_win × 2")):
        for kind, marker in (("PHC", "s"), ("WoLF-PHC", "o")):
            y = [rows[(name, kind, th)]["time_mean"] / 1000 for th in THRESHOLDS]
            left.plot(x, y, STYLES[kind], marker=marker, ms=6, lw=2, color=COLORS[kind],
                      label=kind if name == "ours" else None)
        left.text(95.8, y[-1], text, va="center", fontsize=9.5, color="#333333")
    left.set_xticks(x, [f"{v:.0f}%" for v in x])
    left.set_xlim(79, 102.5)
    left.set_ylim(0, 215)
    left.set_xlabel("Threshold on Pr(Tails)")
    left.set_ylabel("Adaptation time (thousands of rounds)")
    left.set_title("Adaptation time for each threshold", fontsize=11)
    left.legend(loc="upper left", ncols=2)

    # Right: how much earlier WoLF-PHC adapts, in % of the time of PHC
    names = [("ours", "Our values"), ("alpha_1", "α: c = 1"), ("alpha_100", "α: c = 100"),
             ("delta_half", "δ_win × 0.5"), ("delta_double", "δ_win × 2"),
             ("delta_paper", "δ_win = 1/(20000+t)"), ("paper", "Values of the thesis")]
    shades = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
    pos = np.arange(len(names))[::-1]
    for i, (th, shade) in enumerate(zip(THRESHOLDS, shades)):
        gain, err = [], []
        for name, _ in names:
            phc, wolf = rows[(name, "PHC", th)], rows[(name, "WoLF-PHC", th)]
            se = np.sqrt((phc["time_std"] ** 2 + wolf["time_std"] ** 2) / (phc["runs"] - 1))
            gain.append(100 * (phc["time_mean"] - wolf["time_mean"]) / phc["time_mean"])
            err.append(100 * 1.96 * se / phc["time_mean"])
        right.errorbar(gain, pos + 0.27 - 0.18 * i, xerr=err, fmt="o", ms=5, lw=1.3,
                       capsize=2, color=shade, label=f"{100 * th:.0f}%")
    right.axvline(0, color="#9c9c9c", lw=1, ls="--")
    right.set_yticks(pos, [label for _, label in names])
    right.grid(axis="y", visible=False)
    right.set_xlim(-0.4, 3.2)
    right.set_xlabel("Rounds saved by WoLF-PHC (% of the time of PHC)")
    right.set_title("Advantage of WoLF-PHC over PHC", fontsize=11)
    right.legend(title="Threshold", loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(rx.RESULTS_DIR, "threshold.png"), dpi=200)
    print("  figure written to results/threshold.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--plot", action="store_true", help="only redraw from the CSV file")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    os.makedirs(rx.RESULTS_DIR, exist_ok=True)
    if not args.plot:
        n_seeds, phase_1, phase_2 = (2, 5_000, 10_000) if args.quick else (20, 100_000, 200_000)
        jobs = [(n, k, s, phase_1, phase_2) for n in CONFIGS for k in ("PHC", "WoLF-PHC")
                if not (k == "PHC" and n in ONLY_WOLF) for s in range(n_seeds)]
        with Pool(args.workers) as pool:
            out = pool.map(_job, jobs, chunksize=1)
        _write([row for rows in out for row in rows], RUNS_CSV)
    plot(summary())


if __name__ == "__main__":
    main()
