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
