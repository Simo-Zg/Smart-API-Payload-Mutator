# Smart API Payload Mutator

Reinforcement-learning environment and training pipeline for mutating API payloads to bypass WAF rules (Coraza + OWASP CRS) protecting OWASP Juice Shop.

## Status

**v0.1.0** — Reproducible, tested v1 satisfying the original specification.

- ✅ Gymnasium-compatible environment with 10 scenarios across 3 difficulties
- ✅ 18 deterministic mutation actions (encoding, case, structural, SQLi, XSS)
- ✅ Curriculum learning (4 stages: dense → sparse feedback_scale)
- ✅ Dense reward shaping (anomaly score gradient)
- ✅ Action masking (family-specific: 18 → ~6 actions/step)
- ✅ Hindsight Experience Replay (experimental, in `experimental/`)
- ✅ Multi-task policy (experimental, shared encoder + difficulty heads)
- ✅ HTTP target adapter with endpoint-specific builders
- ✅ Verified-success semantics (semantic verification, not HTTP 200 alone)
- ✅ Stable behavior signatures (excludes trace_id, timestamps, latency)
- ✅ No hidden-answer leakage (live rewards use only WAF signals)
- ✅ Reliable audit-log correlation (offset tracking, bounded retries)
- ✅ ISO 8601 timestamps from Coraza `unix_timestamp`
- ✅ Canonical evaluation pipeline with JSONL/CSV export
- ✅ Winning payload export

**Best model**: `ppo_hard_full.zip` achieves **80% verified WAF bypass rate** on live Coraza + OWASP CRS (Paranoia Level 1) across all 3 hard difficulty scenarios.

⚠️ **Note**: The 80% live WAF bypass rate is **unverified from this checkout** — the associated model artifact, raw evaluation logs, and live-lab reproduction steps are not included in this repository. Treat this as a historical claim; independent reproduction requires the Coraza/Juice Shop lab and the original trained model.

## Known Limitations

- **Canonical evaluator** requires a trained model checkpoint; random/heuristic policy support is not implemented.
- **Scenario selection** in `evaluate_canonical` is limited to explicit scenario IDs or difficulty buckets; no cross-scenario sweep.
- **Exploit search, checkpoint training, and live bypass verification** are outside this implementation — they require the Coraza/Juice Shop lab and manual orchestration.
- **Experimental features** (HER, multi-task) are in `experimental/` with no stability guarantees.

## Installation

Requires Python 3.11 or 3.12 (supported by PyTorch and Stable-Baselines3).

```powershell
# Full RL environment
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[rl,dev]"

# Core only (environment, random baseline)
python -m pip install -e ".[dev]"
```

## Quick Start

```powershell
# Run tests
pytest

# Random baseline (100 episodes)
python -m smart_api_mutator.evaluate --episodes 100 --policy random

# Train DQN (smoke test)
python -m smart_api_mutator.train --timesteps 256 --difficulty easy --output models/dqn_smoke --evaluation-episodes 5

# Train PPO with curriculum (smoke test)
python -m smart_api_mutator.train_curriculum --algorithm ppo --timesteps 256 --difficulty easy --output models/ppo_smoke --evaluation-episodes 5

# Train PPO with action masking
python -m smart_api_mutator.train_curriculum --algorithm ppo --timesteps 256 --difficulty easy --output models/ppo_masked --action-masking --evaluation-episodes 5

# Canonical evaluation (JSONL/CSV export)
python -m smart_api_mutator.evaluate_canonical --model models/ppo_hard_full.zip --algorithm ppo --scenarios xss_script_tag_easy --seeds 2026 --output-jsonl results/eval.jsonl
```

## Target Selection

All training and evaluation commands support `--target`:

```powershell
# Simulated target (default, no external dependencies)
python -m smart_api_mutator.train --target simulated ...

# Local HTTP target (requires Coraza + Juice Shop lab running on 127.0.0.1:8080)
python -m smart_api_mutator.train --target local-http --base-url http://127.0.0.1:8080 ...
```

## Local Coraza + Juice Shop Lab

```powershell
# Start lab (Coraza + OWASP CRS + Caddy + Juice Shop)
docker compose -f docker-compose.lab.yml up -d

# Verify health
curl http://127.0.0.1:8080/health

# View logs
docker compose -f docker-compose.lab.yml logs -f

# Stop (preserves Caddy data)
docker compose -f docker-compose.lab.yml down

# Full reset
docker compose -f docker-compose.lab.yml down -v
```

The lab exposes Coraza + Caddy on `127.0.0.1:8080`. Juice Shop runs on the internal Compose network.

## Project Structure

```
src/smart_api_mutator/
├── environment.py          # Gymnasium environment (APIFuzzerEnv)
├── evaluate.py             # Standard evaluation CLI
├── evaluate_canonical.py   # Canonical evaluation (JSONL/CSV export)
├── train.py                # DQN training CLI
├── train_curriculum.py     # PPO/DQN with curriculum, masking, HER (experimental)
├── target_factory.py       # Target selection factory
├── http_target.py          # HTTP adapter (endpoint builders, stable signatures)
├── curriculum.py           # 4-stage curriculum, action masks
├── adaptive_curriculum.py  # Adaptive curriculum callback
├── multi_task.py           # Multi-task policy (experimental)
├── her.py, her_buffer.py   # HER implementation (experimental/)
├── environment.py          # Gymnasium environment
├── mutations.py            # 18 mutation actions
├── scenarios.py            # 10 scenarios, 3 difficulties
├── scoring.py              # Reward components
├── target.py               # Target interfaces
└── experimental/           # Experimental features (HER, multi-task)

tests/
├── test_environment.py     # Env tests (17 pass, 1 local_lab skipped)
├── test_mutations.py
├── test_scoring.py
└── test_training_smoke.py  # DQN/PPO/MaskablePPO smoke tests
```

## Key Commands

| Command | Purpose |
|---------|---------|
| `python -m smart_api_mutator.train` | Train DQN |
| `python -m smart_api_mutator.train_curriculum` | Train PPO/DQN with curriculum |
| `python -m smart_api_mutator.evaluate` | Standard evaluation |
| `python -m smart_api_mutator.evaluate_canonical` | Canonical evaluation (JSONL/CSV/export) |
| `pytest tests/` | Run unit tests (17 pass, 1 local_lab skipped) |
| `pytest tests/ -m slow` | Run training smoke tests |
| `pytest tests/ -m local_lab` | Run integration tests (requires Docker lab) |

## Local Lab Integration Tests

```powershell
# Start lab first
docker compose -f docker-compose.lab.yml up -d

# Run integration tests
pytest tests/ -m local_lab -v
```

## Development

```powershell
# Install dev dependencies
pip install -e ".[rl,dev]"

# Install pre-commit hooks
pre-commit install

# Run linting
ruff check src/ tests/
ruff format src/ tests/

# Type checking
pyright src/

# Run all tests
pytest tests/ -v
```

## Configuration

- `pyproject.toml` — project metadata, dependencies, tool config (Ruff, Pyright, pytest)
- `.pre-commit-config.yaml` — pre-commit hooks (Ruff, format, yaml/toml/json checks)
- `.env.example` — sample environment variables (copy to `.env`)
- `docker-compose.lab.yml` — Coraza + Caddy + Juice Shop stack

## Security

- All targets restricted to loopback (`127.0.0.1`, `localhost`) by default
- `--allow-authorized-remote-target` required for non-loopback targets
- No secrets in logs or exports (payloads sanitized)
- `SECURITY.md` for vulnerability reporting

## Artifacts

Models and evaluation results should be stored via GitHub Releases or Git LFS/DVC:

```powershell
# Example: attach model to GitHub Release
gh release create v0.1.0 models/ppo_hard_full.zip
```

## License

MIT License — see `LICENSE`.

## Contributing

See `CONTRIBUTING.md` for guidelines.