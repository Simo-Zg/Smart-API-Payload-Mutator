# Smart API Payload Mutator

An intelligent API fuzzer powered by **Reinforcement Learning (RL)** that dynamically mutates HTTP payloads to bypass Web Application Firewalls (WAF), regex filters, and security controls.

## Overview

Instead of relying solely on static wordlists, this tool trains an RL agent to learn which sequence of payload transformations (URL encoding, null-byte injection, SQL comments, obfuscation) successfully evades target defenses based on HTTP response feedback.

## Tech Stack

* **RL Framework:** Stable-Baselines3 (PPO, DQN)
* **Environment:** Farama Gymnasium (`APIFuzzerEnv-v0`)
* **Mutation Engine:** Python & `requests` (inspired by ProjectDiscovery fuzzing templates)
* **Target Lab:** Dockerized OWASP Juice Shop / custom vulnerable API endpoints

## Environment Mechanics (`APIFuzzerEnv-v0`)

* **`reset()`**: Resets the target state, selects a base payload (e.g., `<script>alert(1)</script>`, `' OR 1=1 --`), and returns the initial observation.
* **`step(action)`**: Applies a discrete mutation rule to the payload, sends the HTTP request, and assigns a reward based on the response:
  * **Heavy Penalty:** Blocked by WAF or regex filter (`HTTP 403`).
  * **Intermediate Reward:** Bypassed initial filter without full execution (`HTTP 400` / `500`).
  * **Maximum Reward:** Filter bypassed with successful execution or data leak (`HTTP 200`).

## Roadmap

- [ ] **Phase 1:** Target lab setup (Docker / OWASP Juice Shop / filtered endpoints)
- [ ] **Phase 2:** Atomic payload mutation engine
- [ ] **Phase 3:** Custom Farama Gymnasium environment (`APIFuzzerEnv-v0`)
- [ ] **Phase 4:** RL agent training with Stable-Baselines3 (PPO / DQN)
- [ ] **Phase 5:** Evaluation against random fuzzing & winning payload export