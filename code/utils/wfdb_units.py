"""Convert raw WFDB integer samples to millivolts using the record header."""
import re

import numpy as np

# WFDB gain field: gain[(baseline)][/units], e.g. "1000.0(0)/mV"
_GAIN_FIELD = re.compile(r"^([0-9.eE+-]+)(?:\((-?\d+)\))?(?:/(\S+))?$")


def adc_to_mv(sig, header_lines):
    """Return `sig` (samples, leads) in mV.

    `header_lines` are the lines of the matching .hea file. Each lead uses its
    own gain and baseline: mV = (raw - baseline) / gain.
    """
    lines = [l.strip() for l in header_lines if l.strip() and not l.startswith("#")]
    n_leads = int(lines[0].split()[1])
    if sig.ndim != 2 or sig.shape[1] != n_leads:
        raise ValueError(f"expected (samples, {n_leads}), got {sig.shape}")

    gains, baselines = [], []
    for line in lines[1:1 + n_leads]:
        fields = line.split()
        match = _GAIN_FIELD.match(fields[2]) if len(fields) > 2 else None
        if match is None or float(match.group(1)) <= 0:
            raise ValueError(f"missing or invalid gain: {line!r}")
        if (match.group(3) or "mV") != "mV":
            raise ValueError(f"unsupported unit: {line!r}")
        gains.append(float(match.group(1)))
        # WFDB: without an explicit baseline, the ADC zero (field 5) is used
        if match.group(2) is not None:
            baselines.append(float(match.group(2)))
        else:
            baselines.append(float(fields[4]) if len(fields) > 4 else 0.0)

    if len(gains) != n_leads:
        raise ValueError(f"header describes {len(gains)} of {n_leads} leads")
    return ((sig - np.array(baselines)) / np.array(gains)).astype(np.float32)
