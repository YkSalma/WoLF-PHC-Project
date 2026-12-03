"""Deterministic tests for learners.py.

Run with:  python test_project.py      (or: python -m pytest test_project.py)

The WoLF-PHC cases are the hand-worked examples of Table 2
(average policy, winning/losing test, step size).
"""

import numpy as np

from learners import QLearningAgent, PHCAgent, WoLFPHCAgent, FixedAgent
from run_experiments import MATCHING_PENNIES, play


def close(a, b, tol=1e-9):
    return np.allclose(a, b, atol=tol)


# ------------------------------------------------------------ Q-learning

def test_q_update():
    agent = QLearningAgent(2, alpha=0.5)
    agent.q_values[0] = 0.8
    agent.update(action=0, reward=1.0)
    assert close(agent.q_values, [0.9, 0.0])


def test_q_update_with_schedule():
    agent = QLearningAgent(2, alpha=lambda t: 1.0 / t)
    agent.t = 2
    agent.update(action=1, reward=4.0)
    assert close(agent.q_values, [0.0, 2.0])


# ------------------------------------------------------------ PHC (Table 1)

def test_phc_moves_towards_greedy_action():
    agent = PHCAgent(np.random.default_rng(1))
    agent.q_values[:] = [0.8, 0.2]
    agent.policy = [0.4, 0.6]
    agent.update_policy(delta=0.1)
    assert close(agent.policy, [0.5, 0.5])


def test_phc_stays_a_distribution_at_the_boundary():
    agent = PHCAgent(np.random.default_rng(1))
    agent.q_values[:] = [0.8, 0.2]
    agent.policy = [0.98, 0.02]
    agent.update_policy(delta=0.1)
    assert close(agent.policy, [1.0, 0.0])


def test_phc_three_actions():
    # delta = 0.12 is split over the two non-greedy actions (0.06 each)
    agent = PHCAgent(np.random.default_rng(1), n_actions=3)
    agent.q_values[:] = [0.1, 0.9, 0.3]
    agent.policy = [0.40, 0.35, 0.25]
    agent.update_policy(delta=0.12)
    assert close(agent.policy, [0.34, 0.47, 0.19])


def test_phc_three_actions_partial_boundary():
    # the action with 0.01 can only give 0.01; the greedy one gets 0.06 + 0.01
    agent = PHCAgent(np.random.default_rng(1), n_actions=3)
    agent.q_values[:] = [0.9, 0.1, 0.3]
    agent.policy = [0.5, 0.49, 0.01]
    agent.update_policy(delta=0.12)
    assert close(agent.policy, [0.57, 0.43, 0.0])
    assert close(sum(agent.policy), 1.0)


def test_phc_with_delta_one_is_greedy():
    agent = PHCAgent(np.random.default_rng(1))
    agent.q_values[:] = [0.0, 1.0]
    agent.update_policy(delta=1.0)
    assert close(agent.policy, [0.0, 1.0])


# ------------------------------------------------------------ WoLF-PHC (Table 2)

def test_wolf_average_policy_first_visit_equals_policy():
    agent = WoLFPHCAgent(np.random.default_rng(0))
    agent.policy = [0.7, 0.3]
    agent.update_average_policy()
    assert agent.count == 1
    assert close(agent.avg_policy, [0.7, 0.3])


def test_wolf_losing_step():
    # Fourth visit: pi = (0.40, 0.60), average of the 3 previous visits (0.60, 0.40).
    # Heads is played and earns 1: Q(H) 0.8 -> 0.9 with alpha = 0.5, Q(T) = 0.2.
    # New average (0.55, 0.45). V_now = 0.48 < V_avg = 0.585 -> losing -> delta_l.
    agent = WoLFPHCAgent(np.random.default_rng(0), alpha=0.5, epsilon=0.0,
                         delta_w=0.05, delta_l=0.10)
    agent.policy = [0.40, 0.60]
    agent.avg_policy = [0.60, 0.40]
    agent.count = 3
    agent.q_values[:] = [0.8, 0.2]
    agent.learn(action=0, reward=1.0)
    assert close(agent.q_values, [0.9, 0.2])
    assert close(agent.avg_policy, [0.55, 0.45])
    assert agent.last_winning is False
    assert close(agent.policy, [0.50, 0.50])


def test_wolf_winning_step():
    # pi = (0.70, 0.30), updated average (0.60, 0.40), Q = (0.9, 0.2):
    # V_now = 0.69 > V_avg = 0.62 -> winning -> delta_w = 0.05.
    agent = WoLFPHCAgent(np.random.default_rng(0), delta_w=0.05, delta_l=0.10)
    agent.policy = [0.70, 0.30]
    agent.avg_policy = [0.60, 0.40]
    agent.q_values[:] = [0.9, 0.2]
    assert agent.is_winning()
    agent.update_policy(agent.current_delta())
    assert close(agent.policy, [0.75, 0.25])


def test_wolf_tie_counts_as_losing():
    # On the first visit the average equals the policy, so the values are equal.
    agent = WoLFPHCAgent(np.random.default_rng(0), alpha=0.5, epsilon=0.0,
                         delta_w=0.05, delta_l=0.10)
    agent.learn(action=0, reward=1.0)
    assert agent.last_winning is False
    assert close(agent.policy, [0.60, 0.40])


def test_wolf_uses_schedules():
    agent = WoLFPHCAgent(np.random.default_rng(0), alpha=0.5, epsilon=0.0,
                         delta_w=lambda t: 0.1 / t, delta_l=lambda t: 0.2 / t)
    agent.learn(action=0, reward=1.0)  # t = 1, tie -> losing -> 0.2
    assert close(agent.policy, [0.70, 0.30])


# ------------------------------------------------------------ sampling and games

def test_select_action_follows_policy():
    agent = PHCAgent(np.random.default_rng(3), epsilon=0.0)
    agent.policy = [0.0, 1.0]
    assert all(agent.select_action() == 1 for _ in range(100))
    agent.policy = [0.8, 0.2]
    freq = np.mean([agent.select_action() == 0 for _ in range(20000)])
    assert abs(freq - 0.8) < 0.02


def test_fixed_agent_does_not_learn():
    opponent = FixedAgent(np.random.default_rng(0), [0.8, 0.2])
    opponent.learn(0, 1.0)
    assert opponent.policy == [0.8, 0.2]


def test_rational_against_fixed_opponent():
    # Rationality: against Pr(Heads) = 0.8, the best response is Heads.
    rng = np.random.default_rng(5)
    learner = WoLFPHCAgent(rng, alpha=0.1, epsilon=0.05, delta_w=0.001, delta_l=0.002)
    opponent = FixedAgent(rng, [0.8, 0.2])
    play(learner, opponent, MATCHING_PENNIES, 5000)
    assert learner.policy[0] > 0.99


def test_policies_remain_distributions_in_self_play():
    rng = np.random.default_rng(7)
    a = WoLFPHCAgent(rng, delta_w=0.01, delta_l=0.02)
    b = PHCAgent(rng, delta=0.01)
    play(a, b, MATCHING_PENNIES, 2000)
    for agent in (a, b):
        assert close(sum(agent.policy), 1.0)
        assert min(agent.policy) >= 0.0
    assert close(sum(a.avg_policy), 1.0)


def test_same_seed_same_result():
    def run():
        rng = np.random.default_rng(11)
        a, b = WoLFPHCAgent(rng), WoLFPHCAgent(rng)
        return play(a, b, MATCHING_PENNIES, 1000)[1]
    assert close(run(), run())


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items())
             if name.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"ok   {name}")
    print(f"\n{len(tests)} tests passed")
