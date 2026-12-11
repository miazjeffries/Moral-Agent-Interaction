import numpy as np

class baseline_agent:
    def __init__(self):
        """ 
        Initializes q-table and learning parameters 
        """
        # Discretize observations into one of 27 possible states:
        # Own last action: 3 possibilities, none/cooperate/defect
        # Opponents last action: 3 possibilities, none/cooperate/defect
        # Opponent defect ratio bucket: 3 possibilities, low/medium/high
        self.n_ratio_buckets = 3
        self.n_states = 3 * 3 * self.n_ratio_buckets
        
        
        # Set up Q-table: 27 states, 2 actions
        self.q_table = np.zeros((self.n_states, 2))

        # Define agent learning parameters
        self.alpha = 0.1 # learning rate
        self.gamma = 0.9 # discount factor
        self.epsilon = 1.0 # start full exploration 
        self.epsilon_decay = 0.995 # decay per episode
        self.min_epsilon = 0.01 # never stop exploration entirely


    def get_state_index(self, observation):
        """
        Converts an experiment observation into a single Q-table row

        Arguments:
            - observation: array [own last action, opponent's last action, opponent's defect rate]
        
        Returns:
            - state index as int (0-26)
        """
        own_action = int(observation[0]) + 1
        opponent_action = int(observation[1]) + 1

        # Opponent's defect rate across the experiment, sorted into low/med/high buckets
        ratio_bucket = min(int(observation[2] * self.n_ratio_buckets), self.n_ratio_buckets - 1)

        # (own_action * 3 + opponent_action) picks last round pair, *3 makes room for ratio bucket
        return (own_action * 3 + opponent_action) * self.n_ratio_buckets + ratio_bucket


    def choose_action(self, state_index):
        """ 
        Chooses action relative to epsilon-greedy,
        which slowly reduces exploration

        Args:
            - state_index: agent current state as integer 0-26

        Returns:
            - action: 0 (cooperate) or 1 (defect)
        """
        # Generate random number, check if it is less than epsilon
        if np.random.random() < self.epsilon: 
            action = np.random.randint(0, 2) # Return a random action to mimic exploration
        else:
            # Exploit, pick the best action choosing randomly among ties
            q_values = self.q_table[state_index]
            best_actions = np.flatnonzero(q_values == q_values.max())
            action = int(np.random.choice(best_actions))

        return action

    
    def update_q_table(self, state_index, action, reward, next_state_index):
        """ 
        Updates Q-table using Q-learning rule

        Args:
            - state_index: state before action 0-26
            - action: cooperate (0) or defect (1)
            - reward: payoff received for this round
            - next_state_index: state after action 0-26
        """
        # Look up current state-action Q-value
        current_q = self.q_table[state_index, action]

        # Find best possible Q-value of next state
        best_next_q = np.max(self.q_table[next_state_index])

        # Apply Q-learning rule (moving current Q towards target)
        self.q_table[state_index, action] = current_q + self.alpha * (reward + self.gamma * best_next_q - current_q)

    
    def decay_epsilon(self):
        """ Slowly transitions the agent from exploration to exploitation
                - exploration: environment interaction and learning
                - exploitation: using what is known
        """
        # Slowly decay epsilon (decrease exploration) each episode, never below minimum
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)


    ## MAKE COMMENTS CLEARER
    def shape_reward(self, reward, own_action, opponent_action):
        """ 
        Returns the reward the agent learns from.
        Baseline: the raw payoff, unchanged. Shaped agents override this method.
        """
        return reward
