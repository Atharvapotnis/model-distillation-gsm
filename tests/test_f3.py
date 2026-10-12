import numpy as np
from model_distillation_gsm.features import F3_FEATURE_NAMES, extract_f3_features


def test_f3_matches_the_documented_coordinates():
    time = np.array([2., 2.25, 3., 5.])
    stress = np.array([0., 1., .5, .25])
    rate = np.gradient(stress, time, edge_order=1)
    cumulative = np.r_[0., np.cumsum(.5 * (np.abs(rate[1:]) + np.abs(rate[:-1])) * np.diff(time))]
    expected = np.column_stack(((time-time[0])/(time[-1]-time[0]), stress, rate, cumulative))
    actual = extract_f3_features(time, stress)
    assert actual.shape == (4, 4) and len(F3_FEATURE_NAMES) == 4
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_f3_cumulative_variation_is_monotone_and_starts_zero():
    values = extract_f3_features(np.array([0., 1., 3.]), np.array([0., 2., 1.]))
    assert values[0, 3] == 0 and np.all(np.diff(values[:, 3]) >= 0)
    np.testing.assert_allclose(values[[0, -1], 0], [0., 1.])
