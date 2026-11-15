import numpy as np

from smart_api_mutator.environment import APIFuzzerEnv


def test_reset_is_reproducible() -> None:
    first = APIFuzzerEnv()
    second = APIFuzzerEnv()
    first_observation, first_info = first.reset(seed=123)
    second_observation, second_info = second.reset(seed=123)
    assert first_info["scenario_id"] == second_info["scenario_id"]
    assert np.array_equal(first_observation, second_observation)


def test_required_sequence_reaches_finish_line() -> None:
    env = APIFuzzerEnv()
    observation, info = env.reset(
        seed=7,
        options={"scenario_id": "canonicalization_easy"},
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
    env.reset(seed=11, options={"scenario_id": "canonicalization_easy"})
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

