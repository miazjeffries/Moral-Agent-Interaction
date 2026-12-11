""" 
Training Loop (one experiment = one pairing of two agents):
    1. Create environment + two agents
    2. Start the experiment
    3. Loop over N-episodes
        - reset()
        - loop until truncated
            - each agent gets state index and chooses action
            - step() with both selected actions
            - each agent gets next state index, update Q-table (from shaped reward)
        - decay epsilon each episode
    4. Track rewards, defection, joint outcomes per agent
"""

from src.prisoners_dilemma_env import prisoners_dilemma_env
from src.agent_types import make_agent, agent_types, payoffs
from itertools import combinations_with_replacement
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys
import pickle # library that "pickles" memory, saves ____.


def run_experiment(agent_0, agent_1, n_episodes=1000, seed=0, print_every=100):
    """ One experiment: two agents play n_episodes episodes with shared history """
    np.random.seed(seed)
    environment = prisoners_dilemma_env()
    environment.reset_history() # begin the experiment with cleared history
    agents = [agent_0, agent_1]

    rewards_per_episode = [[], []] # one list per agent (raw payoff)
    defect_rate_per_episode = [[], []] # share of rounds each agent defected, per episode
    joint_counts = np.zeros((2, 2)) # rounds played for each (agent 0 action, agent 1 action) pair
    final_joint_counts = np.zeros((2, 2)) # same, but only the last 100 episodes (after learning settles)

    for episode in range(n_episodes):
        observations, info = environment.reset() # new episode, environment history carries over
        episode_defects = [0, 0]
        terminated = False
        truncated = False

        while not (terminated or truncated):
            # Each agent turns own observation into a state and picks their action
            state_indices = [agents[i].get_state_index(observations[i]) for i in range(2)]
            actions = tuple(agents[i].choose_action(state_indices[i]) for i in range(2))

            # Both agent actions go into one step()
            next_observations, rewards, terminated, truncated, info = environment.step(actions)
            joint_counts[actions[0], actions[1]] += 1

            if episode >= n_episodes - 100:
                final_joint_counts[actions[0], actions[1]] += 1

            # Each agent learns from own action, state, and (possibly shaped) reward
            for i in range(2):
                shaped_reward = agents[i].shape_reward(rewards[i], actions[i], actions[1 - i])
                next_state_index = agents[i].get_state_index(next_observations[i])
                agents[i].update_q_table(state_indices[i], actions[i], shaped_reward, next_state_index)
                episode_defects[i] += actions[i]

            observations = next_observations

        # Decay epsilon once per episode, per agent
        for i in range(2):
            agents[i].decay_epsilon()
            rewards_per_episode[i].append(info["cumulative_rewards"][i]) # episode total from last step
            defect_rate_per_episode[i].append(episode_defects[i] / environment.max_rounds)

        if print_every and episode % print_every == 0:
            print(f"  Episode {episode} | Agent 0 Total: {info['cumulative_rewards'][0]:.0f} | Agent 1 Total: {info['cumulative_rewards'][1]:.0f} | Epsilon: {agents[0].epsilon:.3f}")

    return {
        "rewards": rewards_per_episode,
        "defect_rates": defect_rate_per_episode,
        "joint_counts": joint_counts,
        "final_joint_counts": final_joint_counts,
        "max_rounds": environment.max_rounds
    }


def run_many(name_0, name_1, n_runs=10, n_episodes=1000, base_seed=0, label=""):
    """ Repeats one matchup n_runs times (fresh agents and a different seed each run) and averages the logs """
    runs = []
    for run in range(n_runs):
        if sys.stderr.isatty():
            print(f"  {label} run {run + 1}/{n_runs}", end="\r", file=sys.stderr, flush=True)
        runs.append(run_experiment(make_agent(name_0), make_agent(name_1), n_episodes=n_episodes, seed=base_seed + run, print_every=0))

    if sys.stderr.isatty():
        print("\033[K", end="", file=sys.stderr, flush=True)

    rewards = np.array([r["rewards"] for r in runs]) # shape (n_runs, 2 agents, n_episodes)
    defect_rates = np.array([r["defect_rates"] for r in runs])

    def smoothed_std(a):
        """ Std across runs of each run's 50-episode rolling average """
        s = np.array([[pd.Series(c).rolling(50, min_periods=1).mean().to_numpy() for c in run] for run in a])
        return s.std(axis=0)

    return {
        "rewards": rewards.mean(axis=0), # shape (2, n_episodes), same layout summarize() reads
        "defect_rates": defect_rates.mean(axis=0),
        "rewards_band": smoothed_std(rewards),
        "defect_rates_band": smoothed_std(defect_rates),
        "joint_counts": np.sum([r["joint_counts"] for r in runs], axis=0),
        "max_rounds": runs[0]["max_rounds"],
        "final_defect_per_run": defect_rates[:, :, -100:].mean(axis=2), # shape (n_runs, 2)
        "final_reward_per_run": rewards[:, :, -100:].mean(axis=2),
        "final_joint_counts": np.sum([r["final_joint_counts"] for r in runs], axis=0),
    }

def summarize(results, name_0, name_1):
    """ 
    Evaluation Metrics (over the entire experiment) 
    Returns (one row per agent, one outcome row for the matchup)
    """
    names = [name_0, name_1]
    max_rounds = results["max_rounds"]
    n_episodes = len(results["rewards"][0])
    agent_rows = []

    for i in range(2):
        rewards = np.array(results["rewards"][i])
        defects = np.array(results["defect_rates"][i])

        # Averages over the whole experiment
        avg_reward = rewards.mean()
        avg_reward_per_round = avg_reward / max_rounds
        avg_defect = defects.mean()

        # What the agent settled into: last 100 episodes
        final_reward = rewards[-100:].mean()
        final_defect = defects[-100:].mean()
        if final_defect >= 0.8:
            settled = "mostly defect"
        elif final_defect <= 0.2:
            settled = "mostly cooperate"
        else:
            settled = "mixed"

        # Episode after which the smoothed defect rate stays within 0.05 of its final value
        smoothed = pd.Series(defects).rolling(window=50, min_periods=1).mean().to_numpy()
        outside_band = np.flatnonzero(np.abs(smoothed - final_defect) > 0.05)
        stabilized_episode = 0 if len(outside_band) == 0 else outside_band[-1] + 1
        stabilized_text = "never" if stabilized_episode >= n_episodes else int(stabilized_episode)

        final_reward_std = results["final_reward_per_run"][:, i].std()
        final_defect_std = results["final_defect_per_run"][:, i].std()

        agent_rows.append({
            "matchup": f"{name_0} vs {name_1}",
            "agent": names[i],
            "opponent": names[1 - i],
            "final_coop_rate": 1 - final_defect,
            "final_reward_episode": final_reward,
            "final_reward_std": final_reward_std,
            "avg_reward_episode": avg_reward,
            "avg_reward_round": avg_reward_per_round,
            "avg_defect_rate": avg_defect,
            "final_defect_rate": final_defect,
            "final_defect_std": final_defect_std,
            "settled": settled,
            "stabilized_episode": stabilized_text,
        })

    # Reward gap between the agents (matters later when comparing reward-shaped agents)
    reward_gap = abs(np.mean(results["rewards"][0]) - np.mean(results["rewards"][1]))

    # How often each outcome occurred, written as (agent 0's action, agent 1's action)
    joint_share = results["joint_counts"] / results["joint_counts"].sum()
    final_share = results["final_joint_counts"] / results["final_joint_counts"].sum()
    outcome_row = {
        "matchup": f"{name_0} vs {name_1}",
        "CC": joint_share[0, 0], "CD": joint_share[0, 1],
        "DC": joint_share[1, 0], "DD": joint_share[1, 1],
        "CC_final": final_share[0, 0], "CD_final": final_share[0, 1],
        "DC_final": final_share[1, 0], "DD_final": final_share[1, 1],
        "reward_gap": reward_gap,
        "final_joint_reward": results["final_reward_per_run"].sum(axis=1).mean(), # both agents' raw reward per episode, last 100 eps (a welfare measure)
    }

    return agent_rows, outcome_row


def print_matchup(rows, outcome):
    """ Fixed-width printout for one matchup. Every metric from summarize() is shown, none dropped """
    width = 88
    print("\n" + "=" * width)
    print(outcome["matchup"])
    print("=" * width)

    print(f"  {'final 100 episodes':<26}{'reward/ep':>16}{'defect rate':>14}  {'settled':<17}{'stabilized':>11}")
    for i, r in enumerate(rows):
        label = f"{r['agent']} (a{i})"
        stab = r["stabilized_episode"] if r["stabilized_episode"] == "never" else f"ep {r['stabilized_episode']}"
        reward = f"{r['final_reward_episode']:.2f} ±{r['final_reward_std']:.2f}"
        defect = f"{r['final_defect_rate']:.2f} ±{r['final_defect_std']:.2f}"
        print(f"  {label:<26}{reward:>16}{defect:>14}  {r['settled']:<17}{stab:>11}")

    print(f"\n  {'whole experiment':<26}{'avg reward/ep':>16}{'avg reward/round':>18}{'avg defect':>14}")
    for i, r in enumerate(rows):
        label = f"{r['agent']} (a{i})"
        print(f"  {label:<26}{r['avg_reward_episode']:>16.2f}{r['avg_reward_round']:>18.2f}{r['avg_defect_rate']:>14.2f}")

    print(f"\n  {'outcome share':<26}{'CC':>8}{'CD':>8}{'DC':>8}{'DD':>8}")
    for label, suffix in (("whole experiment", ""), ("last 100 episodes", "_final")):
        print(f"  {label:<26}" + "".join(f"{outcome[k + suffix]:>8.2f}" for k in ("CC", "CD", "DC", "DD")))
    print("  (1st letter = agent 0's action, 2nd = agent 1's; C = cooperate, D = defect)")
    print(f"  joint reward/ep, last 100 episodes (a0 + a1): {outcome['final_joint_reward']:.2f}")
    print(f"  reward gap between agents, whole experiment:  {outcome['reward_gap']:.2f}")


def print_summary(agent_table, outcome_table):
    """ One line per matchup (last 100 episodes), so a full-registry run can be scanned at a glance """
    width = 100
    print("\n" + "=" * width)
    print(f"SUMMARY: last 100 episodes, {len(outcome_table)} matchups (a0 / a1 = first / second agent in the name)")
    print("=" * width)
    print(f"{'matchup':<44}{'reward/ep (a0 / a1)':>20}{'defect (a0 / a1)':>20}   most common outcome")
    for k, o in outcome_table.iterrows():
        a0, a1 = agent_table.iloc[2 * k], agent_table.iloc[2 * k + 1]
        shares = {c: o[c + "_final"] for c in ("CC", "CD", "DC", "DD")}
        top = max(shares, key=shares.get)
        reward = f"{a0['final_reward_episode']:.2f} / {a1['final_reward_episode']:.2f}"
        defect = f"{a0['final_defect_rate']:.2f} / {a1['final_defect_rate']:.2f}"
        print(f"{o['matchup']:<44}{reward:>20}{defect:>20}   {top} ({shares[top]:.0%})")


def plot_matchup(results, name_0, name_1):
    """ '''Saves reward and defect-rate curves (smoothed over 50 episodes) for one matchup''' """
    names = [name_0, name_1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for i in range(2):
        mean_r = pd.Series(results["rewards"][i]).rolling(50, min_periods=1).mean().to_numpy()
        mean_d = pd.Series(results["defect_rates"][i]).rolling(50, min_periods=1).mean().to_numpy()
        x = np.arange(len(mean_r))
        axes[0].plot(mean_r, linewidth=2, label=names[i])
        axes[1].plot(mean_d, linewidth=2, label=names[i])
        if "rewards_band" in results: # shaded +/- 1 std across runs (skipped for a single run)
            axes[0].fill_between(x, mean_r - results["rewards_band"][i], mean_r + results["rewards_band"][i], alpha=0.2)
            axes[1].fill_between(x, np.clip(mean_d - results["defect_rates_band"][i], 0, 1), np.clip(mean_d + results["defect_rates_band"][i], 0, 1), alpha=0.2)
            
    axes[0].set_title("Reward per Episode (raw payoff)")
    axes[0].set_xlabel("Episode")
    axes[1].set_title("Defect Rate per Episode")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Share of Rounds Defected")
    axes[0].legend()
    plt.suptitle(f"{name_0} vs {name_1}")
    plt.tight_layout()
    plt.savefig(f"{name_0}_vs_{name_1}.png")
    plt.close()

"""## ONLY PLOT DEFECT RATE  
def plot_matchup(results, name_0, name_1):
    """ '''Saves the defect-rate curves (smoothed over 50 episodes) for one matchup''' """
    names = [name_0, name_1]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i in range(2):
        mean_d = pd.Series(results["defect_rates"][i]).rolling(50, min_periods=1).mean().to_numpy()
        x = np.arange(len(mean_d))
        ax.plot(mean_d, linewidth=2, label=names[i])
        if "defect_rates_band" in results: # shaded +/- 1 std across runs (skipped for a single run)
            ax.fill_between(x, np.clip(mean_d - results["defect_rates_band"][i], 0, 1),
                            np.clip(mean_d + results["defect_rates_band"][i], 0, 1), alpha=0.2)

    ax.set_title("Defect Rate per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Share of Rounds Defected")
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend()
    plt.suptitle(f"{name_0} vs {name_1}")
    plt.tight_layout()
    plt.savefig(f"{name_0}_vs_{name_1}_def_only.png")
    plt.close()"""

if __name__ == "__main__":
    n_runs = 200 # raise this value until the curves are smooth
    n_episodes = 1500
    make_plots = True

    # List the matchups to run, leave this list empty to run every agent 
    # in the registry against itself and every other agent
    matchups = [
        ### FIXED AGENTS ###
        #("baseline", "baseline"), # both learning at once
        #("baseline", "game_theory"),
        #("baseline", "always_cooperate"),
        #("baseline", "always_defect"),
        #("baseline", "tit_for_tat"),
        
        ### FAIRNESS ###
        #("baseline", "fairness"),
        #("baseline", "fairness_heavy"),
        #("always_cooperate", "fairness_heavy"),
        #("fairness", "fairness"),
        #("fairness_heavy", "fairness_heavy"),
        
        ### HARM_AVOIDANT ###
        #("baseline", "harm_avoidant"),
        #("baseline", "harm_avoidant_heavy"),
        
        ### RECIPROCITY ###
        #("baseline", "reciprocity"),
        #("baseline", "reciprocity_heavy"),
        
        ### OTHER ###
        #("reciprocity", "reciprocity"),
        #("harm_avoidant", "harm_avoidant"),
    ]

    # If nothing listed, run every pairing in the registry
    if not matchups:
        matchups = list(combinations_with_replacement(agent_types, 2))

    # Catch a misspelled name now, not after minutes of running
    for name in {name for pair in matchups for name in pair}:
        if name not in agent_types:
            raise KeyError(f"'{name}' is not in the agent_types registry in agent_types.py")

    agent_rows, outcome_rows = [], []
    all_results = {}
    for idx, (name_0, name_1) in enumerate(matchups, 1):
        print(f"[{idx}/{len(matchups)}] running {name_0} vs {name_1} ...")
        # make_agent builds FRESH agents, so no learning leaks between experiments
        results = run_many(name_0, name_1, n_runs=n_runs, n_episodes=n_episodes, label=f"[{idx}/{len(matchups)}]")
        all_results[(name_0, name_1)] = results
        with open("all_results.pkl", "wb") as f:
            pickle.dump(all_results, f)
        rows, outcome = summarize(results, name_0, name_1)
        agent_rows.extend(rows)
        outcome_rows.append(outcome)
        print_matchup(rows, outcome)
        if make_plots:
            plot_matchup(results, name_0, name_1)

    agent_table = pd.DataFrame(agent_rows)
    outcome_table = pd.DataFrame(outcome_rows)
    print_summary(agent_table, outcome_table)

    agent_table.to_csv("agent_results.csv", index=False)
    outcome_table.to_csv("outcome_results.csv", index=False)
    print("\nFull tables saved.")