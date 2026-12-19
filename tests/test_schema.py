from aice.data.schema import (
    SCHEMA_VERSION,
    TrajectoryRecord,
    TrajectoryStep,
    schema_json,
)


def test_schema_roundtrip_and_validate():
    rec = TrajectoryRecord(
        schema_version=SCHEMA_VERSION,
        env_name="tmaze",
        episode_id="tmaze-00001",
        seed=1,
        source="synthetic:tmaze:random",
        steps=[
            TrajectoryStep(t=0, observation=0, action=1, reward=0.0, done=False),
            TrajectoryStep(t=1, observation=1, action=2, reward=1.0, done=True),
        ],
        success=True,
        return_sum=1.0,
        hidden_context=0,
    )
    rec.validate()
    again = TrajectoryRecord.from_dict(rec.to_dict())
    again.validate()
    assert again.episode_id == rec.episode_id
    assert again.steps[1].observation == 1
    spec = schema_json()
    assert spec["schema_version"] == SCHEMA_VERSION
