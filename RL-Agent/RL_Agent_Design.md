# RL Agent Design — Smart API Payload Mutator
## Reinforcement Learning Architecture

---

## 1. Overview

This document describes the Reinforcement Learning (RL) architecture for the Smart API Payload Mutator project.

The objective is to develop an intelligent agent capable of learning and selecting effective API payload mutation strategies through interaction with a custom Gymnasium environment.

Using Deep Reinforcement Learning, the agent will learn to improve its mutation-selection decisions based on feedback from previous testing attempts.

The primary objectives are to:

- Learn effective mutation strategies for API security testing.
- Adapt to different security gateway configurations.
- Maximize independently verified testing success.
- Minimize unnecessary HTTP requests.
- Improve decision-making through repeated interactions.

The project will use Stable-Baselines3 (SB3) to implement, train and evaluate the RL algorithms.

## 2. Environment Specification

The RL agent will interact with a custom Gymnasium environment, which hasn't been referred by a name yet .

The environment is responsible for executing selected actions, interacting with the security gateway and target API, and returning observations and rewards to the agent.

### 2.1 Observation Space

The observation space represents the information available to the RL agent at each interaction during the API testing process.

The proposed observation features include:

- **HTTP Response Code:** Numerical or categorical representation of the HTTP response status returned after the request.
- **Gateway Decision:** Indicates whether the security gateway allowed or blocked the request, based on gateway audit information.
- **Previous Mutation Action:** Identifies the mutation operator selected during the previous interaction.
- **Mutation History:** Numerical representation of previously selected mutation actions within the current episode.
- **Remaining Request Budget:** Indicates the number or proportion of requests remaining in the current testing episode.

An optional response category may also be included to distinguish application-level outcomes.

Observation Representation:

The observation must use a numerical or structured representation compatible with Stable-Baselines3 and the Gymnasium observation space API.

Potential representations include Box, MultiDiscrete or Dict, depending on the final implementation.

The exact observation structure and dimensions will be confirmed with the Gymnasium developer.

Information Isolation:

Private success-oracle information must not be directly exposed to the agent. It may be used internally by the environment for reward calculation and evaluation.

**Observation representation:**

Stable-Baselines3 requires observations to follow supported Gymnasium space formats. Therefore, raw payload strings cannot be directly supplied as observations.

Potential representations include `Box`, `MultiDiscrete` or `Dict`, depending on the final observation design.

The exact observation structure and dimensions will be confirmed with the Gymnasium developer.

**Information isolation:**

Private success-oracle information must not be exposed directly to the agent. It may be used internally by the environment to calculate rewards and evaluate testing outcomes.

### 2.2 Action Space

The action space represents the mutation operations available to the RL agent.

The proposed action space consists of the following atomic mutation strategies:

| Action ID | Mutation Strategy |
|---|---|
| 0 | No operation |
| 1 | URL encoding |
| 2 | SQL comment insertion |
| 3 | Null byte injection |
| 4 | Case alternation |
| 5 | HTML / Unicode entity encoding |
| 6 | Whitespace replacement |
| 7 | Parameter pollution / duplicate keys |

Each action represents a mutation operation applied by the mutation engine.

**Proposed representation:**

A discrete action space (`Discrete(8)`) is the initial candidate because the agent selects one mutation operation at each step.

The final action list, operator definitions and action-space dimensions must be confirmed with the mutation-engine developer.

### 2.3 Reward Function

The reward function provides numerical feedback to guide the agent's learning process.

The proposed reward design considers the following components:

| Reward component | Purpose |
|---|---|
| Action cost | Discourage unnecessary requests and excessive mutations |
| Gateway feedback | Evaluate the security gateway's response |
| Response novelty | Encourage discovery of new observable behavior |
| Progress reward | Recognize measurable progress toward the testing objective |
| Terminal reward | Reward independently verified scenario completion |

The reward function should distinguish between different testing outcomes.

In particular:

- Gateway blocking should be distinguished from application-level HTTP errors.
- Malformed requests should not receive the same treatment as valid requests.
- HTTP 500 responses should not automatically be considered successful findings.
- HTTP 200 responses should not automatically indicate a successful security bypass.
- A significant terminal reward should be provided when the success oracle independently verifies the intended objective.

The exact reward values and weighting of individual components will be determined experimentally in collaboration with the Gymnasium developer.

### 2.4 Episode Termination

An episode represents one testing challenge with a defined objective and resource budget.

The proposed termination conditions are:

- Verified scenario success.
- Unrecoverable testing failure.
- Request budget exhaustion.
- Time limit reached.

Gymnasium's `terminated` and `truncated` signals will be used according to the environment's definition of task completion and external limits.

The final termination logic will be defined by the Gymnasium developer.

---

## 3. Reinforcement Learning Algorithms

Two Deep Reinforcement Learning algorithms will be investigated using Stable-Baselines3.

### 3.1 Deep Q-Network (DQN)

DQN is a value-based Deep Reinforcement Learning algorithm that estimates the expected cumulative reward associated with taking a particular action in a given state.

It uses a neural network to approximate Q-values and selects actions based on these estimates.

Main characteristics:

- Value-based learning.
- Off-policy algorithm.
- Experience replay buffer.
- Target network for stabilizing learning.
- Epsilon-greedy exploration.
- Supports discrete action spaces in Stable-Baselines3.

**Relevance to the project:**

DQN is a candidate for learning which mutation operations produce better outcomes based on previous interactions.

Its replay buffer allows previously collected experiences to be reused during training.

### 3.2 Proximal Policy Optimization (PPO)

PPO is a policy-gradient Actor-Critic algorithm that optimizes the agent's policy while using a value function to estimate expected returns.

It uses a clipped policy objective to limit excessively large policy updates.

Main characteristics:

- Actor-Critic architecture.
- On-policy learning.
- Policy optimization using a clipped objective.
- Advantage estimation.
- Stochastic policy for exploration.
- Supports discrete and continuous action spaces in Stable-Baselines3.

**Relevance to the project:**

PPO is a candidate for learning mutation-selection policies through repeated interactions with the environment.

Its policy optimization approach makes it suitable for investigating sequential decision-making under changing testing conditions.

### 3.3 Algorithm Selection

Both DQN and PPO will be evaluated experimentally.

The final algorithm will not be selected solely on theoretical advantages.

Selection criteria will include:

- Verified scenario success rate.
- Training stability.
- Sample efficiency.
- Average requests required to achieve success.
- Generalization to unseen testing scenarios.

---

## 4. Training Strategy

### 4.1 Training Framework

The agent will be trained using:

- Python as the programming language.
- Stable-Baselines3 as the RL implementation library.
- Gymnasium as the environment interface.
- PyTorch as the underlying deep learning framework.

### 4.2 Candidate Model Training

DQN and PPO will be trained independently using the same custom Gymnasium environment.

Comparable experimental conditions will be maintained to ensure a fair comparison.

### 4.3 Training Parameters

The following hyperparameters will be configured and adjusted during experimentation:

| Parameter | Description |
|---|---|
| Learning rate | Controls the magnitude of model updates |
| Batch size | Number of samples used in an update |
| Gamma | Discount factor for future rewards |
| Total timesteps | Total number of environment interactions |
| Buffer size | Replay buffer capacity for DQN |
| Exploration settings | Exploration parameters for DQN |
| Rollout settings | Data collection parameters for PPO |
| Update epochs | Number of PPO optimization epochs |
| Random seed | Ensures reproducibility of experiments |

Final values will be determined according to environment characteristics and experimental results.

### 4.4 Training Scenarios

Training will initially use controlled testing scenarios.

The training process will progressively introduce variations in:

- Security gateway configurations.
- Testing scenarios.
- Available request budgets.
- Mutation combinations.
- Testing difficulty.

A curriculum-based approach may be used to progressively increase scenario complexity.

### 4.5 Model Checkpointing

Model checkpoints will be saved periodically to preserve training progress and allow recovery from interrupted training sessions.

The best-performing model will be identified through evaluation rather than training reward alone.

---

## 5. Training Monitoring

TensorBoard will be used to monitor and visualize the training process.

The following metrics will be monitored:

| Metric | Description |
|---|---|
| Episode reward | Cumulative reward obtained per episode |
| Episode length | Number of steps performed per episode |
| Explained variance | Predictive quality of the value function, where applicable |
| Learning rate | Evolution of the optimizer's learning rate |
| Training progress | Evolution of learning performance over time |

Training logs and model checkpoints will be stored separately.

TensorBoard will help identify:

- Unstable training.
- Learning stagnation.
- Reward fluctuations.
- Potential overfitting to training scenarios.

---

## 6. Evaluation Strategy

The trained RL agents will be evaluated using scenarios separate from those used during training.

### 6.1 Evaluation Metrics

The following metrics will be used:

| Metric | Description |
|---|---|
| Verified Success Rate | Percentage of episodes achieving independently verified success |
| Average Requests to Success | Average number of requests required to achieve success |
| Average Episode Reward | Mean cumulative reward obtained per episode |
| Invalid Request Rate | Percentage of invalid requests generated |
| Generalization Performance | Performance on previously unseen testing scenarios |

### 6.2 Baseline Comparison

The trained agents will be compared against a Random Agent baseline.

The experimental comparison will include:

- Random Agent.
- DQN Agent.
- PPO Agent.

All agents will be evaluated under comparable conditions, including the same testing scenarios and request budgets.

Multiple random seeds will be used where computational resources permit.

### 6.3 Generalization Testing

The final models will be evaluated on configurations and scenarios excluded from training.

This evaluation will help determine whether the agent has learned useful mutation-selection behavior rather than memorizing specific training scenarios.

Training, validation and testing scenarios will be kept separate to reduce data leakage.

---

## 7. Model Management

Trained models will be saved using the Stable-Baselines3 model-saving functionality.

Separate model files will be maintained for each algorithm.

Proposed directory structure:

```text
RL_Agent/
├── models/
│   ├── dqn_api_mutator.zip
│   ├── ppo_api_mutator.zip
│   └── checkpoints/
└── logs/
```

Models will be reloadable for subsequent evaluation and integration.

The best-performing model will be selected based on evaluation results.

---

## 8. Agent Integration

The trained RL agent will be integrated with the custom Gymnasium environment.

The integration process will involve:

1. Loading the selected trained SB3 model.
2. Connecting the model to the Gymnasium environment.
3. Receiving observations from the environment.
4. Generating actions using the trained policy.
5. Passing selected actions to the environment.
6. Receiving updated observations and rewards.
7. Repeating the interaction until episode termination.

The agent will use the standard Stable-Baselines3 prediction interface.

The final integration will depend on the confirmed observation and action specifications provided by the environment developer.

---

## 9. Technical Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Reinforcement Learning | Stable-Baselines3 |
| Environment Interface | Gymnasium |
| Deep Learning Framework | PyTorch |
| Training Monitoring | TensorBoard |
| Numerical Computation | NumPy |
| Data Analysis | Pandas |
| Visualization | Matplotlib |

Dependency versions will be finalized during environment setup to ensure compatibility between Gymnasium, Stable-Baselines3 and PyTorch.

---

## 10. Expected Outcome

The expected outcome is a trained Deep Reinforcement Learning agent capable of selecting mutation strategies based on feedback received during API security testing.

The project will investigate and compare DQN and PPO to determine which algorithm provides better performance under the defined testing conditions.

The final model will be evaluated against a random-action baseline and tested on previously unseen scenarios.

The resulting agent will serve as the intelligent decision-making component of the Smart API Payload Mutator architecture.