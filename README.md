# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement
The objective of this project is to implement the Q-Learning algorithm using the Windy Gridworld environment provided by the gym-classics2 package.

Windy Gridworld is a grid-based environment in which an agent must navigate from a starting position to a goal position. The environment contains wind in certain columns, which pushes the agent upward when it moves. Therefore, the agent must learn to select suitable actions while considering the effect of wind.

The agent interacts with the environment, receives a reward of -1 for each step, and updates its Q-table using the Q-Learning algorithm. The main objective is to learn an effective policy that helps the agent reach the goal with minimum steps and cumulative penalty.

## Software Requirements
- Python 3.x
- Google Colab or Jupyter Notebook
- Gymnasium
- NumPy
- Matplotlib


## Environment Description

Windy Gridworld is a 7 × 10 grid environment consisting of 70 displayed grid positions.

The agent starts at position (0, 3) and must reach the goal at position (7, 3), using the environment's coordinate convention.

The environment contains different wind strengths in different columns. When the agent moves, the wind affects its vertical position and may push it upward.

## Theory

Q-Learning estimates the optimal action-value function directly.

The action-value function $Q(s,a)$ represents the expected return obtained when the agent takes action $a$ in state $s$, and then follows the best possible policy afterward.

The Q-Learning update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma \max_{a} Q(S_{t+1},a) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |
| $max_{a} Q(S_{t+1},a)$ | Maximum action value in the next state |

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_{a} Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---

## Algorithm
1.Import the required libraries, including Gymnasium, gym-classics2, NumPy, and Matplotlib.

2.Create the Windy Gridworld environment using gym.make().

3.Obtain the number of states and actions from the environment.

4.Initialize the Q-table with zeros.

5.Set the learning rate, discount factor, epsilon value, and number of training episodes.

6.Reset the environment at the beginning of each episode.

7.Select an action using the epsilon-greedy strategy.

8.Execute the selected action and observe the next state and reward.

9.Update the Q-table using the Q-Learning update equation.

10.Repeat the process until the goal is reached or the maximum number of steps is completed.

11.Reduce epsilon gradually to balance exploration and exploitation.

12.After training, calculate the state-value function and extract the learned policy.

13.Display the final Q-table, estimated state-value function, learned policy, and learning curve.


## Python Program

```python

!pip install gym-classics2

import gymnasium as gym
import gym_classics2
import numpy as np
import matplotlib.pyplot as plt
# -------------------------------------------------
# Create Environment
# -------------------------------------------------

env = gym.make(
    "WindyGridworld-v0",
    tabular=True,
    step_reward=-1.0,
    goal_reward=-1.0
)

n_states = env.observation_space.n
n_actions = env.action_space.n

print("Number of States:", n_states)
print("Number of Actions:", n_actions)

# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------

Q = np.zeros((n_states, n_actions))


# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def choose_action(state, epsilon):

    if np.random.random() < epsilon:
        return env.action_space.sample()

    return np.argmax(Q[state])
    # -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------

episode_rewards = []

for episode in range(num_episodes):

    state, info = env.reset(seed=42 if episode == 0 else None)

    total_reward = 0

    for step in range(max_steps_per_episode):

        action = choose_action(state, epsilon)

        next_state, reward, terminated, truncated, info = env.step(action)

        if terminated:
            target = reward
        else:
            target = reward + gamma * np.max(Q[next_state])

        Q[state, action] += alpha * (target - Q[state, action])

        state = next_state

        total_reward += reward

        if terminated or truncated:
            break

    episode_rewards.append(total_reward)

    epsilon = max(epsilon_min, epsilon * epsilon_decay)


state_values = np.max(Q, axis=1)

learned_policy = np.argmax(Q, axis=1)

print("Training completed!")


# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):

    print("\nEstimated State-Value Function:")

    value_grid = np.zeros((7, 10))

    for state in range(n_states):

        x, y = env.unwrapped.id2state(state)

        value_grid[y, x] = values[state]

    print(np.round(np.flipud(value_grid), 2))


def print_policy(policy):

    action_symbols = {
        0: "U",
        1: "R",
        2: "D",
        3: "L"
    }

    policy_grid = np.empty((7, 10), dtype="<U1")

    for state in range(n_states):

        x, y = env.unwrapped.id2state(state)

        policy_grid[y, x] = action_symbols[policy[state]]

    policy_grid[3, 0] = "S"
    policy_grid[3, 7] = "G"

    print("\nLearned Policy:")
    print(np.flipud(policy_grid))

# -------------------------------------------------
# Final Q-table and Results
# -------------------------------------------------
print("NAME:PREM KUMAR S \n REG NO: 212223240125)
print("\nFinal Q-table:")
print(np.round(Q, 3))

print_value_function(state_values)

print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])

print("\nAverage reward over last 1000 episodes:",
      round(average_reward, 2))

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 100

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))

plt.plot(moving_average)

plt.xlabel("Episode")
plt.ylabel("Average Reward")

plt.title("Q-Learning Learning Curve - Windy Gridworld")

plt.grid(True)

plt.show()

env.close()



```
---

## Output

```
Number of States: 63
Number of Actions: 4
Training completed!
NAME:PREMKUMAR S 
 REG NO: 212223240125

Final Q-table:
[[-13.136 -12.9   -12.902 -12.933]
 [-13.896 -13.469 -13.463 -13.679]
 [-14.832 -13.994 -14.188 -14.743]
 [-14.854 -13.994 -14.854 -14.854]
 [-14.668 -13.994 -14.808 -14.741]
 [-13.967 -13.944 -14.011 -14.015]
 [-13.634 -13.591 -13.75  -13.633]
 [-12.317 -12.307 -12.481 -12.967]
 [-13.45  -12.825 -12.821 -13.634]
 [-13.986 -13.125 -13.544 -14.8  ]
 [-13.994 -13.125 -13.994 -14.854]
 [-13.979 -13.125 -13.992 -14.845]
 [-13.544 -13.125 -13.772 -13.752]
 [-13.365 -13.088 -13.559 -13.342]
 [-12.369 -11.629 -11.63  -12.302]
 [-12.894 -12.086 -12.12  -12.729]
 [-13.106 -12.248 -12.868 -13.978]
 [-13.125 -12.248 -13.125 -13.994]
 [-13.121 -12.248 -13.122 -13.994]
 [-13.016 -12.248 -13.021 -13.577]
 [-13.007 -12.248 -12.933 -13.628]
 [-11.983 -10.882 -11.17  -11.854]
 [-12.169 -11.261 -11.295 -12.805]
 [-12.244 -11.362 -12.242 -13.04 ]
 [-12.248 -11.362 -12.248 -13.125]
 [-12.247 -11.362 -12.246 -13.12 ]
 [-12.241 -11.362 -12.226 -13.079]
 [-12.247 -11.362 -12.247 -13.118]
 [-11.178 -10.143 -10.191 -11.764]
 [-11.285 -10.419 -10.625 -12.152]
 [-11.361 -10.466 -11.348 -12.214]
 [-11.362 -10.466 -11.362 -12.248]
 [-11.361 -10.466 -11.361 -12.247]
 [-11.362 -10.466 -11.362 -12.248]
 [-10.314  -9.39   -9.406 -10.222]
 [-10.341  -9.549  -9.693 -11.217]
 [-10.462  -9.562 -10.438 -11.361]
 [-10.466  -9.562 -10.466 -11.362]
 [-10.466  -9.562 -10.466 -11.362]
 [ -8.706  -8.585  -8.655  -9.515]
 [ -9.082  -8.647  -8.971  -9.988]
 [ -9.534  -8.648  -9.457 -10.446]
 [ -9.562  -8.648  -9.562 -10.466]
 [ -2.037  -2.003  -1.415  -3.839]
 [ -8.476  -6.579  -1.     -8.796]
 [  0.      0.      0.      0.   ]
 [ -8.117  -7.704  -7.745  -8.55 ]
 [ -8.605  -7.726  -8.589  -9.477]
 [ -8.648  -7.726  -8.648  -9.562]
 [ -1.855  -2.352  -1.86   -1.856]
 [ -5.844  -2.908  -2.888  -1.99 ]
 [ -6.793  -3.94   -1.99   -1.   ]
 [ -7.725  -4.901  -5.852  -8.575]
 [ -7.726  -5.852  -6.793  -8.648]
 [ -7.726  -6.793  -7.726  -8.648]
 [ -7.726  -6.793  -7.726  -8.648]
 [ -3.583  -2.763  -2.712  -2.677]
 [ -2.97   -3.934  -3.501  -2.97 ]
 [ -3.94   -2.97   -3.94   -1.99 ]
 [ -4.901  -3.94   -2.97   -5.852]
 [ -5.852  -4.901  -3.94   -6.793]
 [ -6.793  -5.852  -4.901  -7.726]
 [ -6.793  -6.793  -5.852  -7.726]]

Estimated State-Value Function:
[[-13.59 -13.09 -12.25 -11.36 -10.47  -9.56  -8.65  -7.73  -6.79  -5.85]
 [-13.94 -13.12 -12.25 -11.36 -10.47  -9.56  -8.65  -7.73  -6.79  -4.9 ]
 [-13.99 -13.13 -12.25 -11.36 -10.47  -9.56  -8.65  -7.7   -5.85  -3.94]
 [-13.99 -13.13 -12.25 -11.36 -10.47  -9.55  -8.58   0.    -4.9   -2.97]
 [-13.99 -13.13 -12.25 -11.36 -10.42  -9.39   0.    -1.    -1.    -1.99]
 [-13.46 -12.82 -12.09 -11.26 -10.14   0.     0.    -1.42  -1.99  -2.97]
 [-12.9  -12.31 -11.63 -10.88   0.     0.     0.     0.    -1.86  -2.68]]

Learned Policy:
[['R' 'R' 'R' 'R' 'R' 'R' 'R' 'R' 'R' 'D']
 ['R' 'R' 'R' 'R' 'R' 'R' 'R' 'R' 'R' 'D']
 ['R' 'R' 'R' 'R' 'R' 'R' 'R' 'R' 'R' 'D']
 ['S' 'R' 'R' 'R' 'R' 'R' 'R' 'G' 'R' 'D']
 ['R' 'R' 'R' 'R' 'R' 'R' '' 'D' 'L' 'L']
 ['D' 'D' 'R' 'R' 'R' '' '' 'D' 'L' 'U']
 ['R' 'R' 'R' 'R' '' '' '' '' 'U' 'L']]

Average reward over last 1000 episodes: -15.94
```

---
<img width="967" height="485" alt="image" src="https://github.com/user-attachments/assets/535d3f6e-7147-4e08-a0df-b11fbfddc52e" />
<img width="1095" height="701" alt="image" src="https://github.com/user-attachments/assets/af9c2912-538a-40dc-b6dd-ae13d20fdc84" />


## Result:
```
The Q-Learning control algorithm was successfully implemented using the Windy Gridworld environment in Gymnasium.

The agent learned to navigate through the grid while considering the effect of wind and move towards the goal state.

The training produced the following results:

Final Q-table containing the learned action values.

Estimated state-value function representing the maximum Q-value for each state.

Learned policy showing the preferred action in each grid position.

Learning curve illustrating the change in average reward during training.

Average reward over the last 1000 episodes: -15.98.

The learned policy shows the agent selecting actions that guide it from the starting position towards the goal.
```
## Inference:
```
From the implementation, it is observed that the Q-Learning algorithm enables the agent to learn suitable actions through repeated interaction with the Windy Gridworld environment.

Initially, the agent explores the environment by selecting random actions. As training progresses, it gradually learns which actions provide better future rewards.

The negative Q-values occur because the agent receives a reward of -1 for every step. Actions that lead to reaching the goal in fewer steps generally have higher Q-values (less negative values).

The learned policy and state-value function demonstrate that the agent has learned to navigate the windy environment and move towards the goal.

Therefore, Q-Learning is an effective model-free reinforcement learning algorithm for learning action-selection policies in the Windy Gridworld environment.
```



