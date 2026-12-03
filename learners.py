"""Learning agents for repeated matrix games.

Implements the algorithms of Bowling & Veloso (IJCAI 2001):
  - QLearningAgent : Q-learning on a single-state (repeated) matrix game
  - PHCAgent       : policy hill-climbing (Table 1 of the paper)
  - WoLFPHCAgent   : WoLF policy hill-climbing (Table 2 of the paper)

The games studied here have a single state, so the Q update uses no
next-state term (gamma = 0):  Q(a) <- Q(a) + alpha * (r - Q(a)).

Learning rates (alpha, delta) can be constants or functions of the number
of updates t = 1, 2, ... (the paper decreases them proportionally to 1/t).
"""

import numpy as np


def _rate(value, t):
    """Return value(t) if value is a schedule, otherwise the constant."""
    return value(t) if callable(value) else value


class QLearningAgent:
    """Q-learning for a single-state game (same update as in project.ipynb)."""

    def __init__(self, n_actions, alpha=0.1):
        self.n_actions = n_actions
        self.alpha = alpha
        self.q_values = np.zeros(n_actions)
        self.t = 0  # number of updates (C(s) in the paper, one state here)

    def update(self, action, reward):
        a = _rate(self.alpha, max(self.t, 1))
        self.q_values[action] += a * (reward - self.q_values[action])


class PHCAgent(QLearningAgent):
    """Policy hill-climbing (Table 1).

    The policy moves by delta towards the action with the highest Q-value,
    and stays a legal probability distribution: each other action gives up
    at most delta / (n - 1), and never more than it has (rule of Bowling &
    Veloso 2002). With two actions this is exactly the rule of the original
    PHCAgent in project.ipynb.
    """

    def __init__(self, rng, alpha=0.1, epsilon=0.05, n_actions=2, delta=0.01):
        super().__init__(n_actions, alpha)
        self.rng = rng
        self.epsilon = epsilon
        self.delta = delta
        self.policy = [1.0 / n_actions] * n_actions

    def select_action(self):
        """Sample an action from the policy, with epsilon-uniform exploration."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        u = self.rng.random()
        cumulative = 0.0
        for action, p in enumerate(self.policy):
            cumulative += p
            if u < cumulative:
                return action
        return self.n_actions - 1

    def greedy_action(self):
        """Action with the highest Q-value (ties broken at random)."""
        best = np.flatnonzero(self.q_values == self.q_values.max())
        return int(self.rng.choice(best))

    def update_policy(self, delta):
        """Move up to delta probability towards the greedy action."""
        best = self.greedy_action()
        share = delta / (self.n_actions - 1)
        moved = 0.0
        for b in range(self.n_actions):
            if b != best:
                taken = min(share, self.policy[b])
                self.policy[b] -= taken
                moved += taken
        self.policy[best] += moved

    def current_delta(self):
        return _rate(self.delta, self.t)

    def learn(self, action, reward):
        """One learning step: Q update (Table 1, b) then policy step (c)."""
        self.t += 1
        self.update(action, reward)
        self.update_policy(self.current_delta())


class WoLFPHCAgent(PHCAgent):
    """WoLF policy hill-climbing (Table 2).

    Keeps the average of its own past policies. After each Q update it
    compares the expected value of the current policy with that of the
    average policy, using the same Q-values:
        winning  if sum_b pi(b) Q(b) > sum_b avg_pi(b) Q(b)  -> step delta_w
        losing   otherwise (ties included)                   -> step delta_l
    with delta_l > delta_w ("learn quickly while losing, slowly while winning").
    """

    def __init__(self, rng, alpha=0.1, epsilon=0.05, n_actions=2,
                 delta_w=0.01, delta_l=0.02):
        super().__init__(rng, alpha, epsilon, n_actions, delta=delta_w)
        self.delta_w = delta_w
        self.delta_l = delta_l
        self.avg_policy = [1.0 / n_actions] * n_actions
        self.count = 0  # C(s): visits to the (single) state
        self.last_winning = None

    def update_average_policy(self):
        """Table 2 (c): running mean of the current policy."""
        self.count += 1
        for b in range(self.n_actions):
            self.avg_policy[b] += (self.policy[b] - self.avg_policy[b]) / self.count

    def is_winning(self):
        """Strict comparison of Table 2: a tie counts as losing."""
        v_now = float(np.dot(self.policy, self.q_values))
        v_avg = float(np.dot(self.avg_policy, self.q_values))
        return v_now > v_avg

    def current_delta(self):
        self.last_winning = self.is_winning()
        rate = self.delta_w if self.last_winning else self.delta_l
        return _rate(rate, self.t)

    def learn(self, action, reward):
        """Q update, average-policy update, then WoLF policy step."""
        self.t += 1
        self.update(action, reward)
        self.update_average_policy()
        self.update_policy(self.current_delta())


class FixedAgent:
    """Opponent with a stationary (or switchable) mixed policy."""

    def __init__(self, rng, policy):
        self.rng = rng
        self.policy = list(policy)

    def select_action(self):
        u = self.rng.random()
        cumulative = 0.0
        for action, p in enumerate(self.policy):
            cumulative += p
            if u < cumulative:
                return action
        return len(self.policy) - 1

    def learn(self, action, reward):
        pass
