"""Slice 15: Verification Receipt JSON.

Runs `receipt_json` on the slice 12 fixtures (trim, delay, tanh) with the
chain's own process callable, then checks:

* every field equals what the module that owns it reports (match, residual,
  verify) to 1e-9, and lands near the value the fixture was built with;
* every number carries a unit; JSON round-trips strictly (no NaN / inf);
* the key layout is exactly the published schema (names and order);
* without a process, VERIFY is reported as not measured;
* the command line writes the receipt file and exits 2 on bad input.
"""
import json
import os
import subprocess
import sys
import wave

import numpy as np
import pytest

REF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference"))
sys.path.insert(0, REF_DIR)
from expose_ref import receipt as R  # noqa: E402
from expose_ref.fixtures import DELAY_SAMPLES, TANH_DRIVE, TRIM_DB, make_fixture  # noqa: E402
from expose_ref.match import estimate_alignment, fractional_delay  # noqa: E402
from expose_ref.residual import residual_report  # noqa: E402
from expose_ref.verify import verify_report  # noqa: E402

TOL = 1e-9
CHAINS = {
    "trim": lambda x: np.asarray(x) * 10.0 ** (TRIM_DB / 20.0),
    "delay": lambda x: fractional_delay(np.asarray(x), DELAY_SAMPLES),
    "tanh": lambda x: np.tanh(TANH_DRIVE * np.asarray(x)) / TANH_DRIVE,
}


@pytest.fixture(scope="module")
def receipts():
    out = {}
    for nm, proc in CHAINS.items():
        fx = make_fixture(nm)
        out[nm] = (fx, R.receipt_json(fx.send, fx.ret, fx.fs, f"fixture {nm}", process=proc))
    return out


def _v(node):
    return node["value"]


def test_stamp_version_and_top_keys(receipts):
    for nm, (_, r) in receipts.items():
        assert r["stamp"] == "MEASURED WITH MDMACHINE EXPOSE v1.0"
        assert r["schema_version"] == "1.0"
        assert r["chain_name"] == f"fixture {nm}"
        assert tuple(r) == R.TOP_KEYS


def test_schema_keys_stable(receipts):
    expected = {
        "top": ("schema_version", "stamp", "chain_name", "signal", "match", "residual", "verify"),
        "signal": ("sample_rate", "channels", "frames", "duration"),
        "match": ("channel", "latency_samples", "latency_ms", "polarity"),
        "residual": ("channel", "gain_offset", "ls_gain", "response_delta", "correlation",
                     "nonlinear_residual", "nonlinear_residual_rel"),
        "response": ("band_centers", "delta", "max_abs_delta"),
        "verify": ("status", "thd", "aliasing_floor"),
        "thd": ("input_level", "frequency", "sample_rate", "thd_pct", "thd_db"),
        "alias": ("input_level", "worst_total", "worst_peak", "probes"),
        "probe": ("sample_rate", "frequency", "floor_total", "floor_peak", "floor_peak_frequency"),
    }
    for _, r in receipts.values():
        assert tuple(r) == expected["top"]
        assert tuple(r["signal"]) == expected["signal"]
        assert [tuple(m) for m in r["match"]] == [expected["match"]]
        assert [tuple(m) for m in r["residual"]] == [expected["residual"]]
        assert tuple(r["residual"][0]["response_delta"]) == expected["response"]
        v = r["verify"]
        assert tuple(v) == expected["verify"]
        assert tuple(v["thd"]) == expected["thd"]
        assert tuple(v["aliasing_floor"]) == expected["alias"]
        assert len(v["aliasing_floor"]["probes"]) == 4
        assert all(tuple(p) == expected["probe"] for p in v["aliasing_floor"]["probes"])


def _walk_numbers(node, path="", under_unit=False):
    """Yield (path, ok) for every numeric leaf; ok = it sits in a {value, unit} pair."""
    if isinstance(node, dict):
        is_q = set(node) == {"value", "unit"}
        if is_q:
            assert isinstance(node["unit"], str) and node["unit"], path
        for k, v in node.items():
            if k == "channel":  # index, not a measurement
                continue
            yield from _walk_numbers(v, f"{path}.{k}", is_q and k == "value")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk_numbers(v, f"{path}[{i}]", under_unit)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield path, under_unit


def test_every_number_has_a_unit(receipts):
    for _, r in receipts.values():
        leaves = list(_walk_numbers(r))
        assert len(leaves) > 30
        bad = [p for p, ok in leaves if not ok]
        assert not bad, bad


def test_json_round_trip(receipts):
    for _, r in receipts.values():
        s = json.dumps(r, allow_nan=False)
        assert json.loads(s) == r


def test_match_fields_owned_by_match(receipts):
    for nm, (fx, r) in receipts.items():
        al = estimate_alignment(fx.send, fx.ret)
        m = r["match"][0]
        assert m["latency_samples"]["unit"] == "samples" and m["latency_ms"]["unit"] == "ms"
        assert abs(_v(m["latency_samples"]) - al.delay_samples) < TOL
        assert abs(_v(m["latency_ms"]) - 1000.0 * al.delay_samples / fx.fs) < TOL
        assert _v(m["polarity"]) == al.polarity == 1
        truth = DELAY_SAMPLES if nm == "delay" else 0.0
        print(f"{nm}: latency {_v(m['latency_samples']):.4f} samples "
              f"({_v(m['latency_ms']):.5f} ms), truth {truth}")
        assert abs(_v(m["latency_samples"]) - truth) < 0.05


def test_residual_fields_owned_by_residual(receipts):
    for nm, (fx, r) in receipts.items():
        ch = residual_report(fx.send, fx.ret, fx.fs).channels[0]
        rr = r["residual"][0]
        assert abs(_v(rr["gain_offset"]) - ch.gain_db) < TOL
        assert abs(_v(rr["ls_gain"]) - ch.ls_gain_db) < TOL
        assert abs(_v(rr["correlation"]) - ch.correlation) < TOL
        assert abs(_v(rr["nonlinear_residual"]) - ch.nonlinear_dbfs) < TOL
        assert abs(_v(rr["nonlinear_residual_rel"]) - ch.nonlinear_rel_db) < TOL
        delta = rr["response_delta"]["delta"]["value"]
        for got, want in zip(delta, ch.eq_db):
            assert (got is None and not np.isfinite(want)) or abs(got - want) < TOL
        print(f"{nm}: gain {_v(rr['gain_offset']):+.4f} dB, max |dEQ| "
              f"{_v(rr['response_delta']['max_abs_delta']):.4f} dB, corr {_v(rr['correlation']):.6f}, "
              f"NL rel {_v(rr['nonlinear_residual_rel']):+.1f} dB")
    trim = receipts["trim"][1]["residual"][0]
    assert abs(_v(trim["gain_offset"]) - TRIM_DB) < 0.05
    for nm in ("trim", "delay"):
        rr = receipts[nm][1]["residual"][0]
        assert _v(rr["response_delta"]["max_abs_delta"]) < 0.1
        assert _v(rr["correlation"]) > 0.999
    # tanh leaves a nonlinear residual far above the linear chains
    assert _v(receipts["tanh"][1]["residual"][0]["nonlinear_residual_rel"]) > \
        _v(receipts["trim"][1]["residual"][0]["nonlinear_residual_rel"]) + 40.0


def test_verify_fields_owned_by_verify(receipts):
    for nm, (fx, r) in receipts.items():
        ref = verify_report(CHAINS[nm], levels_dbfs=(-1.0,), probe_level_dbfs=-1.0)
        v = r["verify"]
        assert v["status"] == "measured"
        assert _v(v["thd"]["input_level"]) == -1.0 and v["thd"]["input_level"]["unit"] == "dBFS"
        assert _v(v["thd"]["frequency"]) == 1000
        pct = ref["thd_steps"][0]["thd_pct"]
        assert abs(_v(v["thd"]["thd_pct"]) - pct) < TOL * max(1.0, pct)
        totals = [p["floor_total_dbfs"] for p in ref["foldback_probes"]]
        assert abs(_v(v["aliasing_floor"]["worst_total"]) - max(totals)) < TOL
        for got, want in zip(v["aliasing_floor"]["probes"], ref["foldback_probes"]):
            assert _v(got["sample_rate"]) == want["fs"] and _v(got["frequency"]) == want["f0"]
            assert abs(_v(got["floor_total"]) - want["floor_total_dbfs"]) < TOL
        print(f"{nm}: THD {_v(v['thd']['thd_pct']):.6g} % ({_v(v['thd']['thd_db'])} dB), "
              f"worst foldback floor {_v(v['aliasing_floor']['worst_total']):.1f} dBFS")
    tanh = receipts["tanh"][1]["verify"]
    trim = receipts["trim"][1]["verify"]
    assert _v(tanh["thd"]["thd_pct"]) > 1.0          # tanh(2x)/2 at -1 dBFS: heavy odd harmonics
    assert _v(trim["thd"]["thd_pct"]) < 1e-4          # a gain stage is clean
    assert _v(tanh["aliasing_floor"]["worst_total"]) > _v(trim["aliasing_floor"]["worst_total"]) + 60.0


def test_verify_not_measured_without_process():
    fx = make_fixture("trim")
    r = R.receipt_json(fx.send, fx.ret, fx.fs, "no process")
    assert r["verify"] == {"status": "not_measured", "thd": None, "aliasing_floor": None}
    assert abs(_v(r["residual"][0]["gain_offset"]) - TRIM_DB) < 0.05


def test_bad_input_raises():
    fx = make_fixture("trim")
    with pytest.raises(ValueError):
        R.receipt_json(fx.send, fx.ret[:-10], fx.fs, "x")
    with pytest.raises(ValueError):
        R.receipt_json(fx.send, fx.ret, fx.fs, "  ")


# --- command line ---------------------------------------------------------

def _write_wav24(path, x, fs):
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    q = np.clip(np.round(x.T * (2 ** 23 - 1)), -(2 ** 23), 2 ** 23 - 1).astype("<i4")
    b = q.reshape(-1).tobytes()
    raw = b"".join(b[i:i + 3] for i in range(0, len(b), 4))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[0])
        w.setsampwidth(3)
        w.setframerate(fs)
        w.writeframes(raw)


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "expose_ref.receipt_cli", *map(str, args)],
                          cwd=REF_DIR, capture_output=True, text=True, timeout=120)


def test_cli_writes_receipt(tmp_path):
    fx = make_fixture("trim", rms=0.1)
    _write_wav24(tmp_path / "s.wav", fx.send, fx.fs)
    _write_wav24(tmp_path / "r.wav", fx.ret, fx.fs)
    out = tmp_path / "receipt.json"
    p = _cli(tmp_path / "s.wav", tmp_path / "r.wav", "--chain-name", "trim chain", "-o", out)
    assert p.returncode == 0, p.stderr
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["stamp"] == "MEASURED WITH MDMACHINE EXPOSE v1.0" and r["chain_name"] == "trim chain"
    assert r["verify"]["status"] == "not_measured"
    g = _v(r["residual"][0]["gain_offset"])
    print(f"cli trim gain {g:+.4f} dB")
    assert abs(g - TRIM_DB) < 0.05
    assert tuple(r) == R.TOP_KEYS


def test_cli_bad_input_exit_2(tmp_path):
    fx = make_fixture("trim", rms=0.1)
    _write_wav24(tmp_path / "s.wav", fx.send, fx.fs)
    _write_wav24(tmp_path / "r44.wav", fx.ret, 44100)
    _write_wav24(tmp_path / "r.wav", fx.ret, fx.fs)
    out = tmp_path / "o.json"
    assert _cli(tmp_path / "s.wav", tmp_path / "r44.wav", "--chain-name", "x", "-o", out).returncode == 2
    assert _cli(tmp_path / "s.wav", tmp_path / "nope.wav", "--chain-name", "x", "-o", out).returncode == 2
    assert _cli(tmp_path / "s.wav", tmp_path / "r.wav", "--chain-name", " ", "-o", out).returncode == 2
    assert not out.exists()
