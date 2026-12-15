import numpy as np
import pytest

from smart_api_mutator.environment import APIFuzzerEnv
from smart_api_mutator.scenarios import Difficulty


def test_reset_is_reproducible() -> None:
    first = APIFuzzerEnv()
    second = APIFuzzerEnv()
    first_observation, first_info = first.reset(seed=123)
    second_observation, second_info = second.reset(seed=123)
    assert first_info["scenario_id"] == second_info["scenario_id"]
    assert first_observation.shape == second_observation.shape
    assert np.array_equal(first_observation, second_observation)


def test_reset_observation_and_action_mask_match_declared_spaces() -> None:
    env = APIFuzzerEnv()
    observation, info = env.reset(seed=123)

    assert env.observation_space.contains(observation)
    assert observation.shape == (env.observation_space.shape[0],)
    assert observation.dtype == np.float32
    # Action mask is accessed via env.action_masks(), not embedded in observation
    action_mask = env.action_masks()
    assert action_mask.shape == (env.action_space.n,)
    assert action_mask.dtype == bool
    assert np.any(action_mask)  # At least one valid action
    assert np.array_equal(action_mask, env.action_masks())
    assert info["gateway_score"] == 0
    assert info["progress"] == 0.0


def test_observation_bounds_and_deterministic_reset() -> None:
    """Verify observation is within declared bounds and reset is deterministic."""
    env = APIFuzzerEnv()
    obs1, info1 = env.reset(seed=42)
    obs2, info2 = env.reset(seed=42)

    # Check bounds
    assert np.all(obs1 >= env.observation_space.low)
    assert np.all(obs1 <= env.observation_space.high)

    # Check deterministic reset
    assert np.array_equal(obs1, obs2)
    assert info1["scenario_id"] == info2["scenario_id"]
    assert info1["difficulty"] == info2["difficulty"]


def test_action_mask_shape_and_validity() -> None:
    """Test action mask shape, dtype, and at least one valid action across difficulties."""
    for diff in Difficulty:
        env = APIFuzzerEnv(difficulty=diff.value)
        env.reset(seed=123)
        mask = env.action_masks()
        assert mask.shape == (env.action_space.n,), f"Difficulty {diff.value}: wrong mask shape"
        assert mask.dtype == bool, f"Difficulty {diff.value}: mask not boolean"
        assert np.any(mask), f"Difficulty {diff.value}: no valid actions"
        # All True values should be valid actions
        valid_actions = np.where(mask)[0]
        assert all(env.action_space.contains(a) for a in valid_actions)
        env.close()


def test_required_sequence_reaches_finish_line() -> None:
    env = APIFuzzerEnv()
    observation, info = env.reset(
        seed=7,
        options={"scenario_id": "xss_script_tag_easy"},
    )
    assert env.observation_space.contains(observation)
    scenario = env.current_scenario
    assert scenario is not None

    terminated = truncated = False
    for action in scenario.required_actions:
        observation, reward, terminated, truncated, info = env.step(int(action))
        assert env.observation_space.contains(observation)

    assert terminated
    assert not truncated
    assert info["verified_success"]
    assert info["status_code"] == 200


def test_episode_truncates_at_scenario_budget() -> None:
    env = APIFuzzerEnv()
    env.reset(seed=11, options={"scenario_id": "xss_script_tag_easy"})
    scenario = env.current_scenario
    assert scenario is not None

    for _ in range(scenario.max_steps):
        _, _, terminated, truncated, _ = env.step(env.action_space.n - 1)
        if terminated or truncated:
            break

    assert not terminated
    assert truncated


def test_difficulty_can_be_selected_at_reset() -> None:
    env = APIFuzzerEnv()
    _, info = env.reset(seed=99, options={"difficulty": "hard"})
    assert info["difficulty"] == "hard"


def test_no_step_after_episode_completion() -> None:
    """Test that stepping after episode completion raises an error."""
    env = APIFuzzerEnv()
    env.reset(seed=7, options={"scenario_id": "xss_script_tag_easy"})
    scenario = env.current_scenario
    assert scenario is not None

    # Complete the episode
    for action in scenario.required_actions:
        env.step(int(action))

    # Now the episode should be done
    try:
        env.step(0)
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        assert "episode has ended" in str(e)
    finally:
        env.close()


@pytest.mark.local_lab
def test_local_lab_health_and_correlation() -> None:
    """Integration test for local Coraza/Juice Shop lab.

    Requires Docker and the lab to be running via docker-compose.lab.yml.
    Skips cleanly if lab is unavailable.
    """
    import socket
    import subprocess

    # Check if Docker is available
    try:
        subprocess.run(["docker", "info"], capture_output=True, check=True, timeout=5)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        pytest.skip("Docker not available")

    # Check if lab is reachable
    try:
        sock = socket.create_connection(("127.0.0.1", 8080), timeout=2)
        sock.close()
    except (ConnectionRefusedError, socket.timeout):
        pytest.skip("Local lab not reachable on 127.0.0.1:8080")

    from smart_api_mutator.environment import APIFuzzerEnv
    from smart_api_mutator.http_target import HTTPTargetAdapter, HTTPTargetConfig
    from smart_api_mutator.scenarios import ScenarioSampler, default_scenarios
    from smart_api_mutator.mutations import MutationEngine, MutationAction

    # Test health endpoint reachability
    config = HTTPTargetConfig(base_url="http://127.0.0.1:8080", timeout=5.0)
    target = HTTPTargetAdapter(config)

    # Test known-blocked request (XSS script tag)
    sampler = ScenarioSampler(default_scenarios())
    scenario = sampler.sample(np.random.default_rng(42), scenario_id="xss_script_tag_easy")
    target.reset(scenario)

    engine = MutationEngine()
    payload = scenario.seed_payloads[0]
    result = engine.apply(payload, MutationAction.HTML_ENTITY_ENCODE)
    response = target.send(result, [MutationAction.HTML_ENTITY_ENCODE], scenario)

    assert response.status_code in (403, 200)  # Blocked or passed
    assert response.trace_id is not None
    assert response.behavior_signature is not None

    # Verify audit log correlation
    assert "infra_error" not in response.behavior_signature

    # Test known-allowed request (harmless payload)
    result = engine.apply("harmless", MutationAction.URL_ENCODE)
    response = target.send(result, [MutationAction.URL_ENCODE], scenario)

    assert response.status_code == 200
    assert not response.gateway_blocked
    assert response.gateway_score == 0

    # Verify controlled success objective (XSS encoding chain)
    scenario = sampler.sample(np.random.default_rng(43), scenario_id="xss_encoding_chain_hard")
    target.reset(scenario)
    payload = scenario.seed_payloads[0]
    action_history = []

    for action in scenario.required_actions:
        result = engine.apply(payload, action)
        payload = result.payload
        action_history.append(action)

    response = target.send(result, action_history, scenario)
    # At least one of the hard scenarios should have a chance to bypass
    assert response.trace_id is not None

    target.close()

