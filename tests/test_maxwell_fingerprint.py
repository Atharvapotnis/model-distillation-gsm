import numpy as np

from model_distillation_gsm.workflows import DEFAULT_HOLD_TIMES, maxwell_fingerprint


def test_four_time_maxwell_fingerprint_and_truth_coverage():
    names=("G","G_mw_0","g_mw_0")
    truth={"G":.7,"G_mw_0":.28,"g_mw_0":80.}
    samples=np.tile(np.asarray([.7,.28,80.]),(32,1))
    result=maxwell_fingerprint(samples,names,truth)
    expected=.7+.28*np.exp(-np.asarray(DEFAULT_HOLD_TIMES)/80.)
    np.testing.assert_allclose(result["truth"],expected)
    np.testing.assert_allclose(result["median"],expected)
    assert result["covered_95"] == [True]*4
