from smart_api_mutator.mutations import MutationAction, MutationEngine


def test_mutations_are_deterministic() -> None:
    engine = MutationEngine()
    first = engine.apply("Training Marker", MutationAction.MIXED_CASE)
    second = engine.apply("Training Marker", MutationAction.MIXED_CASE)
    assert first == second
    assert first.changed
    assert first.valid


def test_no_op_is_reported_as_unchanged() -> None:
    result = MutationEngine().apply("marker", MutationAction.NO_OP)
    assert result.payload == "marker"
    assert not result.changed

