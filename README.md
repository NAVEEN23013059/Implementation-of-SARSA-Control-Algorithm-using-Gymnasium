# Implementation-of-SARSA-Control-Algorithm-using-Gymnasium

## Aim

To implement the **SARSA control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an action-value function that helps the agent select better actions for reaching the goal state while avoiding holes.

---

## Problem Statement

Implement the **SARSA (State-Action-Reward-State-Action)** control algorithm in the Gymnasium `FrozenLake-v1` environment. The agent should learn an optimal or near-optimal policy through repeated interaction with the environment using an epsilon-greedy action-selection strategy. The learned Q-values, state-value function, policy, and average reward should be displayed after training.

---

## Software Requirements

* Python 3.x
* Gymnasium
* NumPy
* Matplotlib
* Jupyter Notebook / Google Colab

---

## Environment Description

The `FrozenLake-v1` environment represents a frozen lake divided into a **4 × 4 grid**.

The agent starts at the starting state and must reach the goal while avoiding holes.

The environment contains four types of tiles:

* **S** – Starting position
* **F** – Frozen surface on which the agent can safely move
* **H** – Hole; entering a hole terminates the episode
* **G** – Goal state; reaching the goal terminates the episode

There are **16 states**, numbered from 0 to 15, and **4 possible actions**:

| Action | Direction |
| ------ | --------- |
| 0      | Left      |
| 1      | Down      |
| 2      | Right     |
| 3      | Up        |

The agent receives a reward of **1 when it reaches the goal** and **0 for other transitions**.

---

## Theory

SARSA stands for:

$$
S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}
$$

It updates the Q-value using the action actually selected in the next state.

The SARSA update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol    | Meaning                                       |
| --------- | --------------------------------------------- |
| $S_t$     | Current state                                 |
| $A_t$     | Current action                                |
| $R_{t+1}$ | Reward received after taking action $A_t$     |
| $S_{t+1}$ | Next state                                    |
| $A_{t+1}$ | Next action selected using the current policy |
| $\alpha$  | Learning rate                                 |
| $\gamma$  | Discount factor                               |
| $Q(s,a)$  | Action-value function                         |

SARSA is an **on-policy reinforcement learning algorithm** because the action used in the update is selected according to the same policy that the agent follows.

---

## Epsilon-Greedy Policy

SARSA uses an epsilon-greedy policy for action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

During training, epsilon is gradually reduced so that the agent initially explores different actions and later exploits the learned Q-values.

---

## Algorithm

1. Create the `FrozenLake-v1` environment.
2. Initialize the Q-table with zeros.
3. Set the learning rate $\alpha$, discount factor $\gamma$, and exploration parameters.
4. For each training episode:

   * Reset the environment and obtain the initial state.
   * Select the initial action using the epsilon-greedy policy.
5. Repeat until the episode terminates or the maximum number of steps is reached:

   * Execute the selected action.
   * Observe the next state and reward.
   * Select the next action using the epsilon-greedy policy if the episode has not terminated.
   * Update the Q-value using the SARSA update equation.
   * Move to the next state and action.
6. Reduce epsilon after every episode while maintaining the minimum epsilon value.
7. Calculate the state-value function as the maximum Q-value for each state.
8. Extract the learned policy by selecting the action with the highest Q-value in each state.
9. Display the final Q-table, estimated state-value function, learned policy, and average reward.
10. Plot the learning curve.

---

## Python Program

```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


# -------------------------------------------------
# Create FrozenLake Environment
# -------------------------------------------------

env = gym.make("FrozenLake-v1", is_slippery=False)

num_states = env.observation_space.n
num_actions = env.action_space.n


# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

num_episodes = 10000
max_steps_per_episode = 100

alpha = 0.1          # Learning rate
gamma = 0.99         # Discount factor

epsilon = 1.0        # Initial exploration rate
epsilon_min = 0.05
epsilon_decay = 0.9995


# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------

Q = np.zeros((num_states, num_actions))


# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def epsilon_greedy_action(state, epsilon):

    if np.random.random() < epsilon:
        # Exploration
        return env.action_space.sample()

    else:
        # Exploitation
        return np.argmax(Q[state])


# -------------------------------------------------
# SARSA Training
# -------------------------------------------------

episode_rewards = []

for episode in range(num_episodes):

    state, info = env.reset()

    # Select initial action using epsilon-greedy policy
    action = epsilon_greedy_action(state, epsilon)

    total_reward = 0

    for step in range(max_steps_per_episode):

        # Take action
        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

        # Check whether episode has ended
        done = terminated or truncated

        if done:

            # Terminal state has no future Q-value
            td_target = reward

            Q[state, action] += alpha * (
                td_target - Q[state, action]
            )

            break

        # Select next action using the same epsilon-greedy policy
        next_action = epsilon_greedy_action(
            next_state, epsilon
        )

        # SARSA TD target
        td_target = reward + gamma * Q[next_state, next_action]

        # SARSA Q-value update
        Q[state, action] += alpha * (
            td_target - Q[state, action]
        )

        # Move to next state and action
        state = next_state
        action = next_action

    # Store episode reward
    episode_rewards.append(total_reward)

    # Decay epsilon
    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )


# -------------------------------------------------
# Calculate State-Value Function
# -------------------------------------------------

state_values = np.max(Q, axis=1)


# -------------------------------------------------
# Extract Learned Policy
# -------------------------------------------------

learned_policy = np.argmax(Q, axis=1)


# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):

    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 4), 3))


def print_policy(policy):

    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 4)

    print("\nLearned Policy:")
    print(policy_grid)


# -------------------------------------------------
# Output
# -------------------------------------------------

print("\nFinal Q-table:")
print(np.round(Q, 3))

print_value_function(state_values)

print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])

print(
    "\nAverage reward over last 1000 episodes:",
    average_reward
)


print("Name: NAVEEN")
print("Register number: 212223240106")


# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("SARSA Learning Curve - FrozenLake")
plt.grid(True)
plt.show()

env.close()
```

## Output

<img width="356" height="662" alt="image" src="https://github.com/user-attachments/assets/f945758f-3f1f-4e13-bb4e-e3050b30ce09" />

<img width="457" height="75" alt="image" src="https://github.com/user-attachments/assets/9cfd6512-391c-4489-a070-e86bf96b3070" />

<img width="917" height="587" alt="image" src="https://github.com/user-attachments/assets/863ddd50-6fc4-4e41-b23e-8ac342d664d5" />


## Result

The SARSA control algorithm was successfully implemented using the Gymnasium `FrozenLake-v1` environment. The agent learned an action-value function through repeated interaction with the environment and gradually improved its policy for reaching the goal while avoiding holes.

---

## Inference

The experiment demonstrates that **SARSA can learn a useful policy through on-policy reinforcement learning**. Initially, the agent explores the environment using a high epsilon value. As training progresses, epsilon decreases and the agent increasingly follows actions with higher learned Q-values. The resulting Q-table represents the expected return for different state-action pairs, while the learned policy selects the action with the highest Q-value for each state.

