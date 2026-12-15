# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-12-14

### Added
- Gymnasium-compatible environment (`APIFuzzerEnv`) with 10 scenarios across 3 difficulties (easy, medium, hard)
- 18 deterministic mutation actions (encoding, case, structural, SQLi-specific, XSS-specific)
- Curriculum learning with 4 stages (feedback_scale: 1.0 → 0.5 → 0.25 → 0.0)
- Dense reward shaping (anomaly score gradient, scale=0.02)
- Action masking (family-specific: reduces 18 actions to ~6 per step)
- Hindsight Experience Replay (HER) - moved to `experimental/` as experimental
- Multi-task policy with shared encoder + difficulty-specific heads (experimental)
- Adaptive curriculum callback (single authoritative controller)
- HTTP target adapter with endpoint-specific builders (XSS, SQLi, Traversal)
- Verified-success semantics (semantic verification, not HTTP 200 alone)
- Stable behavior signatures (excludes trace_id, timestamps, latency)
- No hidden-answer leakage (live rewards use only observable WAF signals)
- Reliable audit-log correlation (offset tracking, bounded retries)
- ISO 8601 timestamps from Coraza `unix_timestamp`
- Canonical evaluation pipeline (`smart-mutator-evaluate-canonical`) with JSONL/CSV export
- Winning payload export (`--export-successes`)
- CLI target selection (`--target simulated|local-http`)
- Endpoint-specific request builders (XSS, SQLi, Traversal)
- Stable behavior signatures (bucketed status/score/length)
- No hidden-answer leakage (live rewards use only WAF signals)
- Reliable audit-log correlation (offset tracking, bounded retries)
- ISO 8601 timestamps from Coraza `unix_timestamp`
- Experimental features isolated in `experimental/` (HER, multi-task)
- Comprehensive test suite (17 unit tests, 4 training smoke tests, 1 local_lab integration)
- Pre-commit hooks (Ruff, format, yaml/toml/json checks)

### Changed
- Consolidated curriculum callbacks to single `AdaptiveCurriculumCallback`
- Removed duplicate `CurriculumProgressCallback`
- Replaced all `print()` with structured logging (`logger.info`)
- Observation contract standardized to flat `np.ndarray` with `Box` space
- DQN uses `MlpPolicy` instead of `MultiInputPolicy`
- Evaluation uses robust model-type checks (`isinstance(model, MaskablePPO)`)

### Removed
- HER CLI flags from production commands (moved to `experimental/`)
- Debug `print()` statements from production code
- `CurriculumProgressCallback` (duplicate curriculum controller)
- Embedded action masks in observation (now separate via `env.action_masks()`)

### Fixed
- DQN training with `MlpPolicy` (was using `MultiInputPolicy` incorrectly)
- MaskablePPO model loading and evaluation
- Audit log correlation (offset tracking, bounded retries)
- Stable behavior signatures (no trace_id/timestamp leakage)
- Live reward leakage (no access to `scenario.required_actions`)
- Missing audit log handling (graceful degradation)

## [Unreleased]

### Planned
- GitHub Actions CI pipeline
- Development tooling (Ruff, Pyright, pre-commit)
- Gymnasium environment registration (`gym.make("APIFuzzerEnv-v0")`)
- Complete documentation (README, LICENSE, SECURITY, CONTRIBUTING, CHANGELOG)
- Artifact publishing (GitHub Releases/Git LFS/DVC)
- Evaluation report generation from raw results