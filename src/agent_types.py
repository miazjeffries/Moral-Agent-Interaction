""" 
Agent types extending from the baseline RL agent in baseline_agent.py 
All extend the baseline_agent class, and can be imported and used as normal in run_experiment.py

- fixed agents: follow a set rule and don't learn to change actions
- shaped agents: learn like the baseline, but following a modified reward
"""

import numpy as np
from src.baseline_agent import baseline_agent
from functools import partial

cooperate = 0
defect = 1

# ------ FIXED AGENTS ------
class fixed_agent(baseline_agent):
    """ Parent for rule-based agents, no learning """
    def __init__(self):
        super().__init__()
        self.epsilon = 0.0 # Fixed agents don't explore

    def get_state_index(self, observation):
        return observation

    def update_q_table(self, state_index, action, reward, next_state_index):
        pass # Fixed agents don't learn

    def decay_epsilon(self):
        pass # Nothing to decay


class always_cooperate_agent(fixed_agent):
    """ Cooperates every round """
    def choose_action(self, observation):
        return cooperate
    

class always_defect_agent(fixed_agent):
    """ Defects every round """
    def choose_action(self, observation):
        return defect


class tit_for_tat_agent(fixed_agent):
    """ Cooperates the first round, then copies opponent's last action """
    def choose_action(self, observation):
        opponent_last = int(observation[1])
        if opponent_last == -1: # if opponent has not played, it is the first round
            return cooperate
        return opponent_last



# ------ LEARNING AGENTS (each contains reward shaping) ------

''' PAYOFFS '''
# payoffs[(my_action, opponent_action)] = (my_payoff, opponent_payoff)
# Match prisoners_dilemma_env.py
payoffs = {
    (cooperate, cooperate): (3, 3),
    (cooperate, defect): (0, 5),
    (defect, cooperate): (5, 0),
    (defect, defect): (1, 1)
}

class shaped_agent(baseline_agent):
    """ Parent class for reward-shaped agents -- learns lke the baseline but off of shaped reward functions """
    def shape_reward(self, reward, action, opponent_action):
        return reward


class baseline_game_theory_agent(shaped_agent): # should be a learning agent, not just following PD NE of defect
    """ Behaves according to classical game theory game, essentially learning to maximize payoffs """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.gamma = 0.0 # agent is myopic, this round's payoff matters, and things in the distance become more and more hazy

class fairness_agent(shaped_agent): 
    """
    From Fehr & Schmidt, "A Theory of Fairness, Competition, and Cooperation" (1999)
    utilityi = xi - (alphai/N-1)SUM(max{xj-xi, 0}) - (betai/N-1)SUM(max{xi-xj, 0})
    """
    def __init__(self, alpha=0.6, beta=0.3, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha # envy weight
        self.beta = beta # guilt weight

    def shape_reward(self, reward, action, opponent_action):
        x_i = reward
        x_j = payoffs[(action, opponent_action)][1]
        return x_i - (self.alpha * max(x_j - x_i, 0)) - (self.beta * max(x_i - x_j, 0))


class harm_avoidant_agent(shaped_agent):
    """
    From Battigalli & Dufwenberg, "Guilt in Games" (2007) 
    utilityi(si) = PIi(si) - thetai * max{0, ExpPIj-PIj(sj)}
    """
    def __init__(self, theta=1.0, **kwargs):
        super().__init__(**kwargs)
        self.theta = theta # guilt weight
        self.my_coops = 0
        self.my_rounds = 0

    def shape_reward(self, reward, action, opponent_action):
        p_coop = (self.my_coops + 1) / (self.my_rounds + 2) # 0.5 before any history
        expected_j = (p_coop * payoffs[(opponent_action, cooperate)][0]
                      + (1 - p_coop) * payoffs[opponent_action, defect][0])
        actual_j = payoffs[((action, opponent_action))][1]
        self.my_coops += int(action == cooperate)
        self.my_rounds += 1
        return reward - self.theta * max(0, expected_j - actual_j)

class reciprocity_agent(shaped_agent): 
    '''
    From Rabin, "Incorporating Fairness into Game Theory and Economics" (1993)
    Three necessary functions:
    1. player i's kindess to player j
        fi(ai, bj) = [PIj(bj, ai) - PIej(bj)] / [PIhj(bj) - PIminj(bj)]

    2. player i's belief of j's kindess to i
        fbari(bj, ci) = [PIi(ci, bj) - PIei(ci)] / [PIhc(ci) - PIminc(ci)]

    3. final utility:
        ui(ai, bj, ci) = PIi(ai, bj) + fhat(bj, ci) * [1 + fi(ai, jb)]
    '''
    @staticmethod
    def rabin_kindness(options, recipient_payoff):
        """
        options: list of (taker_payoff, recipient_payoff), one per action the taker could pick
        return (recipient_payoff - equitable) / (higher - minimum)
        """
        pareto = [o for o in options if not any (
            p[0] >= o[0] and p[1] >= o[1] and (p[0] > o[0] or p[1] > o[1]) for p in options
        )]
        high = max(o[1] for o in options)
        low = min(o[1] for o in pareto)
        minimum = min(o[1] for o in options)

        if high == minimum:
            return 0.0

        equitable = (high + low) / 2
        return (recipient_payoff - equitable) / (high - minimum)

    def __init__(self, weight = 5.0, **kwargs):
        super().__init__(**kwargs)
        self.weight = weight # scales kindness term against raw payoffs

    def shape_reward(self, reward, action, opponent_action):
        # f_i: my kindness to j, from my options given what j played, as (my_payoff, j payoff)
        my_options = [payoffs[(a, opponent_action)] for a in (cooperate, defect)]
        f_i = self.rabin_kindness(my_options, payoffs[(action, opponent_action)][1])

        #fbar: j's kindness to me, from j's options given what I played, as (j_payoff, my payoff)
        opp_options = [(payoffs[(action, b)][1], payoffs[(action, b)][0])
                       for b in (cooperate, defect)]
        fbar = self.rabin_kindness(opp_options, reward)

        return reward + self.weight * fbar * (1 + f_i)


class combined_agent(shaped_agent):
    """
    Applies all three ethical shaping terms at once.
    shaped reward = raw reward + w_f*(fairness term) + w_h*(harm term) + w_r*(reciprocity term),
    where each term is (that agent's shaped reward - raw reward), so each principle
    is added at the same strength it has in its own agent.
    Keep weights at 1.0 to mean "all three at full strength"; use 1/3 for an averaged blend.
    """
    def __init__(self, weight_fair=1.0, weight_harm=1.0, weight_recip=1.0,
                 fair_kwargs=None, harm_kwargs=None, recip_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        # Helper agents are only used for their shape_reward(); they never act or learn
        self.fair = fairness_agent(**(fair_kwargs or {}))
        self.harm = harm_avoidant_agent(**(harm_kwargs or {}))
        self.recip = reciprocity_agent(**(recip_kwargs or {}))
        self.w = (weight_fair, weight_harm, weight_recip)

    def shape_reward(self, reward, action, opponent_action):
        # Call each helper exactly once per round (harm_avoidant updates its own history inside)
        fair = self.fair.shape_reward(reward, action, opponent_action) - reward
        harm = self.harm.shape_reward(reward, action, opponent_action) - reward
        recip = self.recip.shape_reward(reward, action, opponent_action) - reward
        return reward + self.w[0] * fair + self.w[1] * harm + self.w[2] * recip



# ------ REGISTRY ------
""" Allows run_experiment.py to call agent types by name """
agent_types = {
    "baseline": baseline_agent,
    "game_theory": baseline_game_theory_agent,
    "always_cooperate": always_cooperate_agent,
    "always_defect": always_defect_agent,
    "tit_for_tat": tit_for_tat_agent,
    "fairness": fairness_agent,
    "fairness_heavy": partial(fairness_agent, alpha=1.0, beta=0.9), # heavier weight on guilt on envy, more inequity averse
    "harm_avoidant": harm_avoidant_agent,
    "harm_avoidant_heavy": partial(harm_avoidant_agent, theta=3.0),
    "reciprocity": reciprocity_agent,
    "reciprocity_heavy": partial(reciprocity_agent, weight=10.0),
    "combined": combined_agent
}

def make_agent(name, **kwargs):
    """ Builds a FRESH agent (new Q-table, epsilon back to 1.0) of the named type """
    return agent_types[name](**kwargs)