import numpy as np

from model_distillation_gsm.protocols import IntegrationGridConfig, build_integration_grid, build_protocol_grids, build_t1_t5_virgin_protocol, evaluate_strain_path


def test_protocol_has_exact_nine_named_curves():
    protocol = build_t1_t5_virgin_protocol()
    assert [t.key for t in protocol.tests] == ["T1", "T2", "T3", "T4", "T5_virgin_R1_0p05s", "T5_virgin_R2_0p2s", "T5_virgin_R3_0p75s", "T5_virgin_R4_3s", "T5_virgin_R5_12s"]
    assert [t.mode for t in protocol.tests] == ["PS", "PS", "UT", "PS", "UT", "UT", "UT", "UT", "UT"]


def test_every_phase_boundary_is_retained_exactly_once():
    for source in build_t1_t5_virgin_protocol().tests:
        grid = build_integration_grid(source)
        assert np.all(np.diff(grid.time) > 0)
        for event in source.event_times:
            assert np.count_nonzero(np.isclose(grid.time, event, atol=1e-12)) == 1
        np.testing.assert_allclose(grid.strain, evaluate_strain_path(source, grid.time))


def test_t1_to_t4_ramps_use_smooth_half_cosine():
    t1 = build_t1_t5_virgin_protocol().tests[0]
    quarter = evaluate_strain_path(t1, np.array([0.25 * t1.phases[0].t_stop]))[0]
    assert quarter < 0.25 * t1.phases[0].value_stop


def test_paper_integration_point_counts_are_reproduced():
    grids = build_protocol_grids(build_t1_t5_virgin_protocol())
    assert [len(test.time) for test in grids.tests] == [204, 992, 417, 179, 341, 101, 43, 71, 129]


def test_grid_is_deterministic_and_holds_are_coarser():
    protocol = build_t1_t5_virgin_protocol()
    first, second = build_protocol_grids(protocol), build_protocol_grids(protocol)
    for a, b in zip(first.tests, second.tests, strict=True):
        np.testing.assert_array_equal(a.time, b.time)
    t5 = first.tests[4]; ramp_end = t5.phases[0].t_stop
    assert np.median(np.diff(t5.time[t5.time >= ramp_end])) > np.median(np.diff(t5.time[t5.time <= ramp_end]))


def test_grid_size_is_curve_specific_not_fixed_832():
    protocol = build_t1_t5_virgin_protocol()
    default = build_protocol_grids(protocol)
    finer = build_protocol_grids(protocol, IntegrationGridConfig(history_intervals=400))
    assert all(len(b.time) >= len(a.time) for a, b in zip(default.tests, finer.tests, strict=True))
    assert len({len(t.time) for t in default.tests}) > 1
