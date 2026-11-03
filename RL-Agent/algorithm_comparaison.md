# Algorithm Comparison: PPO vs DQN for API Fuzzing

## 1. Introduction

Selecting an appropriate Reinforcement Learning (RL) algorithm is essential for optimizing payload mutation strategies against adaptive Web Application Firewalls (WAFs) and security filters.

This document compares two candidate algorithms, **PPO (Proximal Policy Optimization)** and **DQN (Deep Q-Network)**, for the Smart API Payload Mutator project. The comparison focuses on their learning approaches, action-space compatibility, sample efficiency, training stability, and suitability for the proposed mutation environment.

Both algorithms are available in Stable-Baselines3 (SB3) and can be evaluated using the custom Gymnasium environment developed for this project.

---

## 2. Comparison Matrix

| Criteria | PPO (Proximal Policy Optimization) | DQN (Deep Q-Network) |
| :--- | :--- | :--- |
| **Paradigm** | Policy-based, Actor-Critic | Value-based, Q-Learning |
| **Action Space Support** | Supports discrete and continuous action spaces | Supports discrete action spaces in Stable-Baselines3 |
| **Sample Efficiency** | Generally lower, as it learns from on-policy rollouts | Potentially higher, as it uses an experience replay buffer |
| **Training Stability** | Uses a clipped objective to limit policy updates, which can improve training stability | Can experience Q-value overestimation and training instability |
| **Exploration Strategy** | Uses a stochastic policy to support exploration | Uses an epsilon-greedy exploration strategy |
| **Hyperparameter Sensitivity** | Requires tuning parameters such as learning rate, rollout size, and clipping range | Requires tuning parameters such as learning rate, replay buffer size, and exploration schedule |
| **Suitability for This Project** | Suitable for learning sequential mutation strategies through policy optimization | Suitable for learning discrete mutation-action selection through Q-learning |

---

## 3. Algorithm Analysis

### 3.1 PPO (Proximal Policy Optimization)

PPO is an on-policy, policy-gradient algorithm based on the Actor-Critic architecture. It learns a policy that determines which mutation action should be selected based on the current observation.

Its clipped objective function limits the size of policy updates, helping prevent excessively large changes during training.

**Advantages:**
- Supports both discrete and continuous action spaces.
- Uses stochastic policies to facilitate exploration.
- Clipped policy updates can contribute to stable training.
- Suitable for learning sequential decision-making strategies.

**Limitations:**
- Requires collecting new environment interactions for policy updates.
- Can be less sample-efficient than off-policy algorithms.
- Performance depends on appropriate hyperparameter tuning.

### 3.2 DQN (Deep Q-Network)

DQN is an off-policy, value-based algorithm that uses a neural network to estimate the expected cumulative reward of available actions.

It selects mutation actions based on their estimated Q-values and uses an epsilon-greedy strategy to balance exploration and exploitation.

Its experience replay buffer stores previous transitions and reuses them during training, potentially improving sample efficiency.

**Advantages:**
- Naturally suited to discrete action spaces.
- Experience replay allows previously collected transitions to be reused.
- Can be effective when selecting among a fixed set of mutation operations.
- Provides a useful alternative for evaluating discrete action selection.

**Limitations:**
- Does not natively support continuous action spaces in Stable-Baselines3.
- Can experience Q-value overestimation and training instability.
- Performance can be sensitive to exploration and replay-buffer parameters.
- May require careful tuning when rewards are sparse.

---

## 4. Preliminary Recommendation

**PPO is proposed as the initial algorithm for the Smart API Payload Mutator.**

Its policy-based approach provides a suitable framework for learning sequential mutation strategies through interaction with the custom Gymnasium environment. Its clipped policy objective also offers a mechanism for limiting excessively large policy updates during training.

However, DQN remains a strong candidate for this project because the proposed mutation action space consists of a finite set of discrete operations. Its experience replay mechanism may also offer better sample efficiency.

Therefore, PPO will serve as the initial implementation candidate, while DQN will remain part of the experimental comparison. The final algorithm selection will depend on measured performance rather than theoretical assumptions alone.

---

## 5. Evaluation Criteria

Both algorithms will be evaluated under comparable experimental conditions, using the same environment, mutation actions, scenarios, request budgets, and evaluation seeds.

The following metrics will be considered:

| Metric | Purpose |
| :--- | :--- |
| **Verified Success Rate** | Measures the percentage of episodes in which the agent achieves the defined security-testing objective. |
| **Average Requests to Success** | Measures the average number of requests required to achieve verified success, calculated over successful episodes. |
| **Cumulative Reward** | Tracks the total reward obtained during training and evaluation. |
| **Training Stability** | Examines reward progression and consistency across training runs. |
| **Generalization** | Measures performance on scenarios and configurations not encountered during training. |
| **Sample Efficiency** | Evaluates how effectively the algorithm learns from environment interactions. |

A random-action baseline will also be implemented as a reference point to determine whether the RL agents provide a meaningful improvement over non-learning mutation selection.

---

## 6. Conclusion

PPO and DQN are both viable candidates for the Smart API Payload Mutator, but they approach the mutation-selection problem differently.

PPO offers policy-based learning with clipped updates, whereas DQN uses value estimation and experience replay to learn action selection.

PPO will be used as the initial implementation candidate, with DQN retained for comparison. Experimental results will determine which algorithm provides the best balance of verified success rate, training stability, sample efficiency, and generalization to unseen testing scenarios.