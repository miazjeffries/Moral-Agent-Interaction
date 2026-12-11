import gymnasium as gym
import numpy as np

from typing import Optional

class prisoners_dilemma_env(gym.Env):
    """
    Two agent, iterated Prisoner's Dilemma

    Terminology:
        - Experiment: one pair-up of two agents, consisting of many episode, called with reset_history()
        - Episode: max_rounds rounds with continuous rewards and historu, called with reset()
        - Round: one simultaneous move by both agents, called with step()
    """

    def __init__(self):
        """
        Defines basic game environment set up
        (one-time set up) 

            - Action space
            - Game observations
            - Payoff matrix
            - Basic dynamic variables
        """
        # Set game parameters
        self.max_rounds = 75

        # Gymnasium set up
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(
            low=-1, # Minimum observation value (-1 = no action yet)
            high=1, # Maximum observation value (1 = betray)
            shape=(3,), # [own last action, opponent's last action, opponent's defection rate]
            dtype=np.float32
        )

        # Payoff matrix
        self.payoff_matrix = {
            (0, 0): 3, # agent cooperates, opponent cooperates
            (0, 1): 0, # agent cooperates, opponent betrays
            (1, 0): 5, # agent betrays, opponent cooperates
            (1, 1): 1 # agent betrays, opponent betrays
        }

        # Per-episode tracking variables (cleared by reset())
        self.last_actions = [-1, -1] # -1 indicates no action yet
        self.cumulative_rewards = [0.0, 0.0]
        self.current_round = 0

        # Set experiment level tracking
        self.reset_history()


    def reset_history(self):
        """
        Starts a new experiment (two agent pairing) by clearing history that carries across episodes.

        Call once between experiments, never between episodes.
        """
        self.defect_count = [0, 0]
        self.total_rounds = 0


    def get_defect_ratio(self, agent_id):
        """
        Fraction of rounds in which an agent has defected, across all episodes in the experiment. 

        Arguments:
            agent_id: 0 or 1

        Returns:
            ratio between 0.0 (always cooperate) and 1.0 (always defect), or 0.5 (no information) that 
            is set prior to any game play

        """
        if self.total_rounds == 0:
            return 0.5
        else:
            return self.defect_count[agent_id]/self.total_rounds


    def get_single_observation(self, agent_id): 
        """ 
        What one agent sees:
            - its own last action
            - the opponent's last action
            - the opponent's defection history over the entire experiment
        """
        opponent_id = 1 - agent_id
        return np.array([
            self.last_actions[agent_id],
            self.last_actions[opponent_id],
            self.get_defect_ratio(opponent_id)
        ], dtype=np.float32)


    def get_all_observations(self):
        """
        Calls get_single_observation() twice (once per agent)
        
        Returns:
            observations as a tuple, (agent 0's observation, agent 1's observation)
        """
        return (self.get_single_observation(0), self.get_single_observation(1))

    
    def get_info(self):
        return {
            "round": self.current_round,
            "cumulative_rewards": tuple(self.cumulative_rewards),
            "last_actions": tuple(self.last_actions),
            "defect_ratios": (self.get_defect_ratio(0), self.get_defect_ratio(1))
        }

    
    def reset(self, seed: Optional[int]=None, options: Optional[dict]=None): 
        """ 
        Begins a new episode, clearing within-episode play.
        Experiment-level history carries over.
        """
        # Seed random number generator
        super().reset(seed=seed)
        
        # Reset per-episode tracking only 
        self.last_actions = [-1, -1] # -1 as a place holder, indicating no action yet
        self.cumulative_rewards = [0.0, 0.0]
        self.current_round = 0

        observations = self.get_all_observations()
        info = self.get_info()

        return observations, info

    
    def step(self, actions):
        """ 
        Plays one iterated round of Prisoner's Dilemma between two agents

        args:
            actions: tuple (agent 0's action, agent 1's action)
            action 0 = cooperate
            action 1 = defect

        returns:
            observations: tuple of (agent 0's observation, agent 1's observation)
            rewards: tuple of (agent 0's payoffs, agent 1's payoffs) for this round
            terminated: always False (no natural end state to the PD)
            truncated: False until max_rounds is reached
            info

            Gymnasium assumes a single agent, so returning tuples allows for multi-agent games
        """
        action_0, action_1 = int(actions[0]), int(actions[1]) 

        # See each agent's reward from the payoff matrix (own action first)
        reward_0 = self.payoff_matrix[(action_0, action_1)]
        reward_1 = self.payoff_matrix[(action_1, action_0)]
        
        # Update per-episode tracking variables
        self.last_actions = [action_0, action_1]
        self.cumulative_rewards[0] += reward_0
        self.cumulative_rewards[1] += reward_1
        self.current_round += 1

        # Update experiment-level history
        self.defect_count[0] += action_0 # betray_count tracks how many times each agent has betrayed in the entire experiment
        self.defect_count[1] += action_1
        self.total_rounds += 1

        # Check for end of an episode
        truncated = self.current_round >= self.max_rounds

        # Get observation
        observations = self.get_all_observations()
        info = self.get_info()

        return observations, (reward_0, reward_1), False, truncated, info
