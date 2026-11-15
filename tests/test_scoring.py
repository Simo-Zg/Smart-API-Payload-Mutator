from smart_api_mutator.mutations import MutationAction, MutationResult
from smart_api_mutator.scoring import RewardScorer
from smart_api_mutator.target import TargetResult


def make_target(*, success: bool, blocked: bool, status: int) -> TargetResult:
    return TargetResult(
        status_code=status,
        response_length=100,
        behavior_signature=f"signature-{success}-{blocked}-{status}",
        gateway_blocked=blocked,
        gateway_score=0 if success else 5,
        verified_success=success,
        progress=1.0 if success else 0.0,
    )


def test_verified_success_scores_higher_than_a_block() -> None:
    scorer = RewardScorer()
    mutation = MutationResult("value", MutationAction.UPPERCASE, True, True)
    success = scorer.score(
        mutation=mutation,
        target=make_target(success=True, blocked=False, status=200),
        seen_signatures=set(),
        previous_progress=0.0,
        truncated=False,
    )
    blocked = scorer.score(
        mutation=mutation,
        target=make_target(success=False, blocked=True, status=403),
        seen_signatures=set(),
        previous_progress=0.0,
        truncated=False,
    )
    assert success.total > blocked.total
    assert "success" in success.components


def test_repeated_behavior_is_penalized() -> None:
    scorer = RewardScorer()
    mutation = MutationResult("value", MutationAction.UPPERCASE, True, True)
    target = make_target(success=False, blocked=True, status=403)
    result = scorer.score(
        mutation=mutation,
        target=target,
        seen_signatures={target.behavior_signature},
        previous_progress=0.0,
        truncated=False,
    )
    assert result.components["repeated_behavior"] < 0
    assert not result.novel_behavior


def test_status_200_without_oracle_is_not_a_success() -> None:
    scorer = RewardScorer()
    mutation = MutationResult("value", MutationAction.UPPERCASE, True, True)
    result = scorer.score(
        mutation=mutation,
        target=make_target(success=False, blocked=False, status=200),
        seen_signatures=set(),
        previous_progress=0.0,
        truncated=False,
    )
    assert "success" not in result.components
    assert result.total < scorer.config.success_reward

