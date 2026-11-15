# Smart API Payload Mutator — initial RL model

This repository contains the first runnable model of the project described in
`CAHIER DES CHARGES.md`. It is intentionally limited to an isolated training
simulator. The same environment can later use a local Juice Shop adapter without
changing the agent-facing Gymnasium API.

## What is included

- deterministic, atomic mutation actions;
- variable challenge scenarios and difficulty levels;
- a private finish-line oracle;
- status, novelty, progress, action-cost, and terminal reward components;
- a Gymnasium-compatible environment;
- random-policy evaluation;
- a Stable-Baselines3 DQN training baseline;
- unit tests for mutations, scoring, seeding, and episode completion.

## Architecture

```text
DQN or random policy
        |
        v
APIFuzzerEnv
  |     |        |
  |     |        +-- RewardScorer
  |     +----------- MutationEngine
  +----------------- TargetAdapter
                          |
                          +-- SimulatedTarget (now)
                          +-- Local HTTP lab (later)
```

The simulator uses harmless symbolic challenge strings. It exists to validate
the learning formulation and does not contact external systems.

## Installation

Use a Python version supported by PyTorch and Stable-Baselines3 (Python 3.11 or
3.12 is a conservative choice):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[rl,dev]"
```

The environment and random baseline only need the core dependencies:

```powershell
python -m pip install -e ".[dev]"
```

## Run the tests

```powershell
pytest
```

## Evaluate a random baseline

```powershell
python -m smart_api_mutator.evaluate --episodes 100 --policy random
```

## Train and evaluate DQN

```powershell
python -m smart_api_mutator.train --timesteps 30000 --output models/dqn_api_mutator
python -m smart_api_mutator.evaluate --policy dqn --model models/dqn_api_mutator --episodes 100
```

Difficulty can be fixed with `--difficulty easy`, `medium`, or `hard`. Omitting
it samples across the scenario catalogue at every reset.

## Important reward rule

An HTTP-like status is only one reward component. A successful episode requires
the target adapter's private `verified_success` signal. Consequently, an ordinary
success status or a server error cannot accidentally become the finish line.

## Local Juice Shop and Coraza lab

The lab stack publishes only Coraza+Caddy on `127.0.0.1:8080`. Juice Shop stays
on the private Compose network and cannot be reached directly from the host.

```powershell
Copy-Item .env.example .env
docker compose -f docker-compose.lab.yml config
docker compose -f docker-compose.lab.yml up -d
docker compose -f docker-compose.lab.yml ps
```

Open `http://127.0.0.1:8080`. Stop the lab without deleting its Caddy data:

```powershell
docker compose -f docker-compose.lab.yml down
```

Structured logs are written to:

```text
logs/caddy/access.jsonl
logs/coraza/audit.jsonl
logs/coraza/debug.log
```

The future HTTP target adapter will send an `X-RL-Trace-ID` header on every
environment step, allowing Caddy, Coraza, and the RL event log to be joined.

