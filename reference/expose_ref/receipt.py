"""Verification Receipt JSON reference model (slice 15).

`receipt_json(send, ret, sr, chain_name, process=None)` gathers the numbers
the other reference modules already measure into one plain, JSON-able dict.
It computes nothing new itself; every figure comes from the module that owns it:

* latency and polarity: `match.estimate_alignment` (per channel)
* gain offset, octave response delta, correlation, nonlinear residual:
  `residual.residual_report`
* THD of a 1 kHz sine at -1 dBFS and the inharmonic foldback floor of the
  16.5 / 19.1 kHz probes at 44.1 / 48 kHz: `verify.verify_report`

VERIFY drives its own test tones, so it needs the chain as a callable
`process(x) -> y`. A recorded Send / Return pair cannot be re-driven, so when
`process` is None the receipt carries `verify.status = "not_measured"` and no
THD / foldback numbers (never made-up values).

Every number is a `{"value": v, "unit": u}` pair. Non-finite values (an
unmeasured octave band, a THD of exactly zero) become null, because JSON
has no NaN or infinity. Key names and order are fixed by `SCHEMA_VERSION`.

The PNG card is out of scope here (C++ UI, later slice).
"""
from __future__ import annotations

import math

import numpy as np

from .match import estimate_alignment
from .residual import residual_report
from .verify import PROBE_FREQS_HZ, PROBE_RATES_HZ, THD_FREQ_HZ, verify_report

SCHEMA_VERSION = "1.0"
STAMP = "MEASURED WITH MDMACHINE EXPOSE v1.0"
THD_LEVEL_DBFS = -1.0
PROBE_LEVEL_DBFS = -1.0

TOP_KEYS = ("schema_version", "stamp", "chain_name", "signal", "match", "residual", "verify")
SIGNAL_KEYS = ("sample_rate", "channels", "frames", "duration")
MATCH_KEYS = ("channel", "latency_samples", "latency_ms", "polarity")
RESIDUAL_KEYS = ("channel", "gain_offset", "ls_gain", "response_delta", "correlation",
                 "nonlinear_residual", "nonlinear_residual_rel")
RESPONSE_KEYS = ("band_centers", "delta", "max_abs_delta")
VERIFY_KEYS = ("status", "thd", "aliasing_floor")
THD_KEYS = ("input_level", "frequency", "sample_rate", "thd_pct", "thd_db")
ALIAS_KEYS = ("input_level", "worst_total", "worst_peak", "probes")
PROBE_KEYS = ("sample_rate", "frequency", "floor_total", "floor_peak", "floor_peak_frequency")


def _num(v):
    """Python float (or int), None for non-finite."""
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    v = float(v)
    return v if math.isfinite(v) else None


def q(value, unit):
    """One number (or list of numbers) with its unit."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return {"value": [_num(e) for e in value], "unit": unit}
    return {"value": _num(value), "unit": unit}


def _as_channels(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError("send and ret must be (N,) or (N, C) arrays")
    return a


def _verify_block(process):
    if process is None:
        return {"status": "not_measured", "thd": None, "aliasing_floor": None}
    v = verify_report(process, levels_dbfs=(THD_LEVEL_DBFS,), probe_level_dbfs=PROBE_LEVEL_DBFS)
    step = v["thd_steps"][0]
    probes = v["foldback_probes"]
    worst_total = max(p["floor_total_dbfs"] for p in probes)
    worst_peak = max(p["floor_peak_dbfs"] for p in probes)
    return {
        "status": "measured",
        "thd": {
            "input_level": q(step["input_dbfs"], "dBFS"),
            "frequency": q(THD_FREQ_HZ, "Hz"),
            "sample_rate": q(48000, "Hz"),
            "thd_pct": q(step["thd_pct"], "%"),
            "thd_db": q(step["thd_db"], "dB"),
        },
        "aliasing_floor": {
            "input_level": q(PROBE_LEVEL_DBFS, "dBFS"),
            "worst_total": q(worst_total, "dBFS"),
            "worst_peak": q(worst_peak, "dBFS"),
            "probes": [{
                "sample_rate": q(p["fs"], "Hz"),
                "frequency": q(p["f0"], "Hz"),
                "floor_total": q(p["floor_total_dbfs"], "dBFS"),
                "floor_peak": q(p["floor_peak_dbfs"], "dBFS"),
                "floor_peak_frequency": q(p["floor_peak_hz"], "Hz"),
            } for p in probes],
        },
    }


def receipt_json(send, ret, sr, chain_name, process=None, max_lag=4800):
    """Verification Receipt as one plain dict (json.dumps-safe with allow_nan=False)."""
    if not isinstance(chain_name, str) or not chain_name.strip():
        raise ValueError("chain_name must be a non-empty string")
    sr = int(sr)
    if sr <= 0:
        raise ValueError("sample rate must be positive")
    x = _as_channels(send)
    y = _as_channels(ret)
    if x.shape != y.shape:
        raise ValueError(f"send / ret shape mismatch: {x.shape} vs {y.shape}")
    n, nch = x.shape

    match = []
    for c in range(nch):
        al = estimate_alignment(x[:, c], y[:, c], max_lag=max_lag)
        match.append({
            "channel": c,
            "latency_samples": q(al.delay_samples, "samples"),
            "latency_ms": q(1000.0 * al.delay_samples / sr, "ms"),
            "polarity": q(al.polarity, "sign"),
        })

    rep = residual_report(x, y, sr, max_lag=max_lag)
    residual = []
    for c, ch in enumerate(rep.channels):
        eq = np.asarray(ch.eq_db, dtype=np.float64)
        finite = eq[np.isfinite(eq)]
        residual.append({
            "channel": c,
            "gain_offset": q(ch.gain_db, "dB"),
            "ls_gain": q(ch.ls_gain_db, "dB"),
            "response_delta": {
                "band_centers": q(rep.band_centers_hz, "Hz"),
                "delta": q(ch.eq_db, "dB"),
                "max_abs_delta": q(float(np.max(np.abs(finite))) if len(finite) else None, "dB"),
            },
            "correlation": q(ch.correlation, "ratio"),
            "nonlinear_residual": q(ch.nonlinear_dbfs, "dBFS"),
            "nonlinear_residual_rel": q(ch.nonlinear_rel_db, "dB"),
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "stamp": STAMP,
        "chain_name": chain_name,
        "signal": {
            "sample_rate": q(sr, "Hz"),
            "channels": q(nch, "count"),
            "frames": q(n, "samples"),
            "duration": q(n / sr, "s"),
        },
        "match": match,
        "residual": residual,
        "verify": _verify_block(process),
    }


__all__ = ["receipt_json", "SCHEMA_VERSION", "STAMP", "PROBE_FREQS_HZ", "PROBE_RATES_HZ"]
