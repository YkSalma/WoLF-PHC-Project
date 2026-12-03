"""Experiments for the WoLF-PHC project.

1. Reproduction of Figure 2(a) of Bowling & Veloso (2001):
   self-play PHC vs PHC and WoLF-PHC vs WoLF-PHC on Matching Pennies,
   one million iterations, Pr(Heads) of player 0 over time.
2. Robustness of 2(a): the same self-play over several seeds, measuring how
   far the policy stays from the Nash equilibrium (0.5) at the end of training.
3. Extension: a learner plays against a fixed opponent whose bias suddenly
   switches (Pr(Heads) 0.8 -> 0.2). How fast does it adapt to the new best
   response?

Usage:
    python run_experiments.py           # full experiments (a few minutes)
    python run_experiments.py --quick   # short version, to check that it runs

Results are written to results/ and plotted by plot_results.py.
"""

import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np

from learners import PHCAgent, WoLFPHCAgent, FixedAgent

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Row player's payoffs (Figure 1 of the paper); the column player gets the opposite.
MATCHING_PENNIES = np.array([[1.0, -1.0],
                             [-1.0, 1.0]])

# Learning-rate schedules. The paper only says that alpha and delta decrease
# proportionally to 1/t and that delta_l / delta_w = 2 for matrix games;
# the exact constants below are our choice.
EPSILON = 0.05
RATIO_L_W = 2.0


def alpha_schedule(t):
    return 1.0 / (10.0 + t / 10000.0)


def delta_w_schedule(t):
    return 1.0 / (1000.0 + t / 2.0)


def delta_l_schedule(t):
    return RATIO_L_W * delta_w_schedule(t)


def make_agent(kind, rng):
    if kind == "PHC":
        return PHCAgent(rng, alpha=alpha_schedule, epsilon=EPSILON,
                        n_actions=2, delta=delta_w_schedule)
    if kind == "WoLF-PHC":
        return WoLFPHCAgent(rng, alpha=alpha_schedule, epsilon=EPSILON,
                            n_actions=2, delta_w=delta_w_schedule,
                            delta_l=delta_l_schedule)
    raise ValueError(f"unknown agent kind: {kind}")


def play(agent_0, agent_1, payoff, steps, record_every=500, on_step=None, after_step=None):
    """Repeated matrix game between two agents.

    Returns the recorded iterations and Pr(action 0) of both agents.
    on_step(t) is called before each iteration (used to switch an opponent),
    after_step(t) after both agents have learned.
    """
    iters, p0, p1 = [], [], []
    for t in range(steps):
        if on_step is not None:
            on_step(t)
        if t % record_every == 0:
            iters.append(t)
            p0.append(agent_0.policy[0])
            p1.append(agent_1.policy[0])
        a0 = agent_0.select_action()
        a1 = agent_1.select_action()
        r0 = payoff[a0, a1]
        agent_0.learn(a0, r0)
        agent_1.learn(a1, -r0)  # zero-sum game
        if after_step is not None:
            after_step(t)
    return np.array(iters), np.array(p0), np.array(p1)


# ---------------------------------------------------------------- 1 and 2

def self_play(kind, steps, seed, record_every=500):
    rng = np.random.default_rng(seed)
    agents = (make_agent(kind, rng), make_agent(kind, rng))
    return play(*agents, MATCHING_PENNIES, steps, record_every)


def _self_play_job(args):
    kind, steps, seed, window = args
    iters, p0, p1 = self_play(kind, steps, seed, record_every=100)
    last = iters >= steps - window
    return {
        "algorithm": kind,
        "seed": seed,
        "max_deviation_last_window": float(np.max(np.abs(p0[last] - 0.5))),
        "mean_deviation_last_window": float(np.mean(np.abs(p0[last] - 0.5))),
    }


def experiment_figure_2a(steps, seed=1):
    traces = {}
    for kind in ("PHC", "WoLF-PHC"):
        iters, p0, p1 = self_play(kind, steps, seed)
        traces[kind] = (iters, p0, p1)
        print(f"  {kind:9s} self-play done: final Pr(Heads) player 0 = {p0[-1]:.3f}")
    np.savez(os.path.join(RESULTS_DIR, "figure2a_traces.npz"),
             iterations=traces["PHC"][0],
             phc_player0=traces["PHC"][1], phc_player1=traces["PHC"][2],
             wolf_player0=traces["WoLF-PHC"][1], wolf_player1=traces["WoLF-PHC"][2],
             seed=seed, steps=steps)


def experiment_seeds(steps, n_seeds, window, workers):
    jobs = [(kind, steps, seed, window)
            for kind in ("PHC", "WoLF-PHC") for seed in range(n_seeds)]
    with Pool(workers) as pool:
        rows = pool.map(_self_play_job, jobs)
    path = os.path.join(RESULTS_DIR, "figure2a_seeds.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for kind in ("PHC", "WoLF-PHC"):
        dev = [r["max_deviation_last_window"] for r in rows if r["algorithm"] == kind]
        print(f"  {kind:9s} max |Pr(Heads) - 0.5| over the last {window} steps: "
              f"mean {np.mean(dev):.3f} over {n_seeds} seeds")


# ---------------------------------------------------------------- 3

def adaptation_run(kind, seed, phase_steps, bias_before, bias_after, record_every=100,
                   threshold=0.9):
    """Returns the trace of Pr(Heads) and, for WoLF-PHC, the fraction of the
    steps between the switch and the threshold where the agent was 'losing'
    (i.e. used the large step delta_l)."""
    rng = np.random.default_rng(seed)
    learner = make_agent(kind, rng)
    opponent = FixedAgent(rng, [bias_before, 1.0 - bias_before])
    losing = []

    def switch(t):
        if t == phase_steps:
            opponent.policy = [bias_after, 1.0 - bias_after]

    def record_losing(t):
        if (t >= phase_steps and kind == "WoLF-PHC"
                and 1.0 - learner.policy[0] < threshold and len(losing) == t - phase_steps):
            losing.append(not learner.last_winning)

    iters, p_heads, _ = play(learner, opponent, MATCHING_PENNIES, 2 * phase_steps,
                             record_every, on_step=switch, after_step=record_losing)
    fraction_losing = float(np.mean(losing)) if losing else np.nan
    return iters, p_heads, fraction_losing


def adaptation_time(iters, p_heads, phase_steps, threshold):
    """Steps after the switch until Pr(Tails) of the learner reaches threshold."""
    after = iters >= phase_steps
    reached = np.flatnonzero(1.0 - p_heads[after] >= threshold)
    if reached.size == 0:
        return np.nan
    return float(iters[after][reached[0]] - phase_steps)


def _adaptation_job(args):
    kind, seed, phase_steps, threshold = args
    iters, p_heads, fraction_losing = adaptation_run(kind, seed, phase_steps, 0.8, 0.2,
                                                     threshold=threshold)
    return (kind, seed, iters, p_heads,
            adaptation_time(iters, p_heads, phase_steps, threshold), fraction_losing)


def experiment_adaptation(phase_steps, n_seeds, threshold, workers):
    jobs = [(kind, seed, phase_steps, threshold)
            for kind in ("PHC", "WoLF-PHC") for seed in range(n_seeds)]
    with Pool(workers) as pool:
        out = pool.map(_adaptation_job, jobs)

    iters = out[0][2]
    curves = {kind: np.array([o[3] for o in out if o[0] == kind]) for kind in ("PHC", "WoLF-PHC")}
    np.savez(os.path.join(RESULTS_DIR, "adaptation_traces.npz"), iterations=iters,
             phc=curves["PHC"], wolf=curves["WoLF-PHC"], phase_steps=phase_steps,
             threshold=threshold)

    path = os.path.join(RESULTS_DIR, "adaptation_times.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algorithm", "seed", f"steps_to_pr_tails_{threshold}",
                         "fraction_of_steps_losing"])
        for kind, seed, _, _, t, frac in out:
            writer.writerow([kind, seed, t, frac])
    for kind in ("PHC", "WoLF-PHC"):
        times = np.array([o[4] for o in out if o[0] == kind])
        print(f"  {kind:9s} steps to reach Pr(Tails) >= {threshold} after the switch: "
              f"mean {np.nanmean(times):.0f} (std {np.nanstd(times):.0f}, "
              f"{int(np.isnan(times).sum())} runs never reached it)")
    frac = np.array([o[5] for o in out if o[0] == "WoLF-PHC"])
    print(f"  WoLF-PHC used the large step delta_l in {100 * np.nanmean(frac):.2f}% "
          f"of the steps between the switch and the threshold")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="much shorter runs, only to check that everything works")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    if args.quick:
        steps, n_seeds, window, phase = 20_000, 2, 2_000, 5_000
    else:
        steps, n_seeds, window, phase = 1_000_000, 10, 100_000, 100_000

    print("1. Figure 2(a): self-play on Matching Pennies")
    experiment_figure_2a(steps)
    print(f"2. Robustness over {n_seeds} seeds")
    experiment_seeds(steps, n_seeds, window, args.workers)
    print("3. Extension: fixed opponent switching from Pr(Heads)=0.8 to 0.2")
    experiment_adaptation(phase, 2 * n_seeds, threshold=0.9, workers=args.workers)
    print("Results written to results/")


if __name__ == "__main__":
    main()
