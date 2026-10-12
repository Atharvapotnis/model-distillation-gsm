import pytest
from pathlib import Path

from model_distillation_gsm.config import (
    CoordinatePartition,
    CoordinatePartitionPolicy,
    ModelClass,
    SeedBundle,
    StudyConfig,
    DistillationConfig,
    load_measurement_grid_config,
    load_production_config,
)


def test_complete_measurement_grid_is_required_for_nf() -> None:
    with pytest.raises(ValueError, match="complete selected measurement grid"):
        CoordinatePartition(
            measurement_points=832,
            gp_observation_points=582,
            nf_query_points=581,
        )


def test_gp_observation_partition_preserves_complete_nf_grid() -> None:
    split = CoordinatePartition(1202, 840, 1202)
    assert split.gp_observation_fraction == pytest.approx(840 / 1202)
    assert split.nf_query_points == split.measurement_points


def test_study_schema_accepts_reduced_candidates() -> None:
    seeds = SeedBundle(1729, 42000, 52000, 1729)
    partition = CoordinatePartitionPolicy()
    study = StudyConfig("reduced", ModelClass.VEVP, ModelClass.VEVP_NO_ETA, partition, seeds)
    assert study.candidate_class is ModelClass.VEVP_NO_ETA


def test_paper_optimizer_contract_is_encoded_in_study_schema() -> None:
    config = DistillationConfig()
    assert config.flow_optimizer == "RMSprop"
    assert config.flow_learning_rate == pytest.approx(5e-4)
    assert config.flow_learning_rate_decay == pytest.approx(.9999)
    assert config.critic_optimizer == "AdamW"
    assert config.critic_learning_rate == pytest.approx(1e-4)
    assert config.critic_betas == (0.0, .9)


def test_paper_yaml_files_drive_executable_configuration() -> None:
    root = Path(__file__).resolve().parents[1]
    production = load_production_config(root / "configs/production/vevp_balanced_reference.yaml")
    measurement, integration, noise, selection, fraction = load_measurement_grid_config(
        Path(production["_measurement_grid_source"])
    )
    assert production["distillation"]["iterations"] == 20_000
    assert production["runtime"]["dtype"] == "float64"
    assert integration.history_intervals == measurement["integration_grid"]["history_intervals"]
    assert noise.relative_stddev == pytest.approx(.05)
    assert selection.smoothing_factor == pytest.approx(1.1)
    assert fraction == pytest.approx(.70)
