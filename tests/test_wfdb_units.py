import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from utils.wfdb_units import adc_to_mv


def test_uses_gain_of_cpsc_header():
    header = [
        "A0001 2 500 2\n",
        "A0001.mat 16x1+24 1000.0(0)/mV 16 0 28 -1716 0 I\n",
        "A0001.mat 16x1+24 1000.0(0)/mV 16 0 7 2029 0 II\n",
        "# Dx: 59118001\n",
    ]
    result = adc_to_mv(np.array([[28, 7], [-500, 1000]]), header)
    assert result.dtype == np.float32
    assert np.allclose(result, [[0.028, 0.007], [-0.5, 1.0]])


def test_gain_and_baseline_are_per_lead():
    header = ["r 2 500 1", "r.mat 16 200(100)/mV 16 0", "r.mat 16 1000 16 50"]
    result = adc_to_mv(np.array([[300, 1050]]), header)
    assert np.allclose(result, [[1.0, 1.0]])


@pytest.mark.parametrize("signal_line", [
    "r.mat 16 0/mV 16 0",       # gain 0 means uncalibrated
    "r.mat 16 1000(0)/uV 16 0",  # not mV
    "r.mat 16",                  # no gain
])
def test_rejects_unknown_calibration(signal_line):
    with pytest.raises(ValueError):
        adc_to_mv(np.array([[1]]), ["r 1 500 1", signal_line])


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        adc_to_mv(np.zeros((2, 5)), ["r 2 500 5", "r 16 1000/mV", "r 16 1000/mV"])
