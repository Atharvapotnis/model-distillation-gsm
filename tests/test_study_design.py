from model_distillation_gsm.workflows import build_fixed_truth_design, build_model_discovery_design


def test_vevp_50_trial_design_is_unique_and_balanced() -> None:
    design = build_fixed_truth_design(
        study_name="vevp_fixedtruth_50seeds",
        truth_class="VEVP",
        trial_count=50,
        worker_count=4,
    )
    trials = design["trials"]
    assert len(trials) == 50
    assert all(trial["run_sobol"] for trial in trials)
    assert len({trial["seeds"]["observation_noise"] for trial in trials}) == 50
    assert len({trial["seeds"]["gp_optimization"] for trial in trials}) == 50
    assert len({trial["seeds"]["nf"] for trial in trials}) == 50
    assert {trial["seeds"]["calibration"] for trial in trials} == {1}
    loads = [sum(trial["worker_index"] == worker for trial in trials) for worker in range(4)]
    assert loads == [13, 13, 12, 12]


def test_model_discovery_design_has_40_unique_tasks_and_explicit_override() -> None:
    design = build_model_discovery_design(
        study_name="model_discovery_4x10",
        truth_classes=("E", "VE", "EVP", "VEEP"),
        trials_per_truth=10,
        worker_count=4,
        reduced_overrides=(
            {"truth_class": "VEEP", "trial_index": 0, "candidate_class": "VEVP_NO_ETA"},
        ),
    )
    trials = design["trials"]
    assert len(trials) == 40
    assert {trial["task_index"] for trial in trials} == set(range(40))
    assert [sum(trial["worker_index"] == worker for trial in trials) for worker in range(4)] == [10] * 4
    assert [trial["truth_class"] for trial in trials[:4]] == ["E", "VE", "EVP", "VEEP"]
    assert len({trial["seeds"]["nf"] for trial in trials[:4]}) == 1
    override = [trial for trial in trials if trial["truth_class"] == "VEEP" and trial["trial_index"] == 0]
    assert override[0]["final_candidate_class"] == "VEVP_NO_ETA"
    assert all(trial["run_sobol"] for trial in trials)


def test_fixed_truth_sobol_can_be_disabled_explicitly() -> None:
    design = build_fixed_truth_design(
        study_name="no_sobol", truth_class="VEVP", trial_count=2,
        worker_count=1, run_sobol=False,
    )
    assert all(trial["run_sobol"] is False for trial in design["trials"])


def test_yaml_design_enables_sobol_by_default_and_respects_override() -> None:
    import importlib.util
    from pathlib import Path
    import yaml

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("study_generator", root / "scripts/generate_study_design.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    config = yaml.safe_load((root / "configs/studies/vevp_fixedtruth_50seeds.yaml").read_text())
    assert "run_sobol" not in config
    design = generator._build(config, workers=4)
    assert len(design["trials"]) == 50
    assert all(trial["run_sobol"] for trial in design["trials"])
    config["run_sobol"] = False
    disabled = generator._build(config, workers=4)
    assert all(trial["run_sobol"] is False for trial in disabled["trials"])
