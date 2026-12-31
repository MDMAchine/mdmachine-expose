"""Integration test for the slice 12 fixture generator's live entrypoint: the command line.

Drives `python -m expose_ref.fixtures_cli OUTDIR` in a real subprocess, reads
the WAVs back with the stdlib `wave` module and checks each chain against its
closed form computed here from the read-back Send (independent of the code
under test), then pipes the files through the MATCH entrypoint
(`python -m expose_ref.match_cli`) so the fixtures are proven usable end to
end from disk:

* Layout: 8 mono 24-bit 48 kHz WAVs of 3.5 s plus manifest.json; Send RMS
  -20.00 dBFS at the default --rms 0.1.
* trim:   Return = 10^(0.75/20) * Send to within 2 LSB; RMS ratio +0.75 dB.
* invert: Return = -Send to within 1 LSB.
* tanh:   Return = tanh(2 Send) / 2 to within 2 LSB.
* match_cli reads delay 13.4 samples on `delay`, polarity -1 on `invert`,
  gain +0.75 dB on `trim`.
* Same seed gives byte-identical files; another seed changes them.
* Bad input (unknown name, a level that would clip) exits 2 and writes nothing.
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np
import pytest

REF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference"))
FS = 48000
FRAMES = 168000  # 3.5 s
LSB = 1.0 / (1 << 23)
NAMES = ("trim", "delay", "invert", "tanh")


def _run(module, *args):
    env = dict(os.environ, PYTHONPATH=REF_DIR)
    return subprocess.run([sys.executable, "-m", module, *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=180)


def _read_wav24(path):
    with wave.open(str(path), "rb") as w:
        meta = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
        raw = w.readframes(w.getnframes())
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    v = np.where(v >= 1 << 23, v - (1 << 24), v)
    return v.astype(np.float64) / float(1 << 23), meta


def _rms_db(x):
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(x)))))


@pytest.fixture(scope="module")
def outdir(tmp_path_factory):
    d = tmp_path_factory.mktemp("fixtures_cli") / "suite"
    p = _run("expose_ref.fixtures_cli", d)
    assert p.returncode == 0, p.stderr
    return d, json.loads(p.stdout)


def test_layout_and_manifest(outdir):
    d, out = outdir
    assert out["sample_rate"] == FS and out["frames"] == FRAMES and out["seed"] == 1215
    with open(d / "manifest.json", encoding="utf-8") as fh:
        assert json.load(fh) == out
    assert [r["name"] for r in out["fixtures"]] == list(NAMES)
    for r in out["fixtures"]:
        for key in ("send", "return"):
            x, (nch, width, fs, n) = _read_wav24(d / r[key])
            assert (nch, width, fs, n) == (1, 3, FS, FRAMES)
            assert np.max(np.abs(x)) < 0.99
        send, _ = _read_wav24(d / r["send"])
        print(f"{r['name']}: send rms {_rms_db(send):+.4f} dBFS")
        assert abs(_rms_db(send) - (-20.0)) < 0.01


def test_chains_match_closed_form(outdir):
    d, _ = outdir
    s = {nm: _read_wav24(d / f"{nm}_send.wav")[0] for nm in NAMES}
    r = {nm: _read_wav24(d / f"{nm}_return.wav")[0] for nm in NAMES}
    g = 10.0 ** (0.75 / 20.0)
    err_trim = np.max(np.abs(r["trim"] - g * s["trim"])) / LSB
    err_inv = np.max(np.abs(r["invert"] + s["invert"])) / LSB
    err_tanh = np.max(np.abs(r["tanh"] - np.tanh(2.0 * s["tanh"]) / 2.0)) / LSB
    ratio = _rms_db(r["trim"]) - _rms_db(s["trim"])
    print(f"trim err {err_trim:.2f} LSB, ratio {ratio:+.5f} dB; invert err {err_inv:.2f} LSB; "
          f"tanh err {err_tanh:.2f} LSB")
    assert err_trim <= 2.0 and abs(ratio - 0.75) < 0.005
    assert err_inv <= 1.0
    assert err_tanh <= 2.0
    # The four Sends are the same seeded noise; the delay Return is not a copy of its Send.
    assert all(np.array_equal(s["trim"], s[nm]) for nm in NAMES)
    assert np.max(np.abs(r["delay"] - s["delay"])) > 0.05


def test_match_cli_reads_fixture_chains(outdir):
    d, _ = outdir
    res = {}
    for nm in ("delay", "invert", "trim"):
        p = _run("expose_ref.match_cli", d / f"{nm}_send.wav", d / f"{nm}_return.wav")
        assert p.returncode == 0, p.stderr
        res[nm] = json.loads(p.stdout)
        print(nm, res[nm])
    assert abs(res["delay"]["delay_samples"] - 13.4) < 0.02 and res["delay"]["polarity"] == 1
    assert abs(res["delay"]["gain_db"]) < 0.02
    assert res["invert"]["polarity"] == -1 and abs(res["invert"]["delay_samples"]) < 0.02
    assert abs(res["trim"]["gain_db"] - 0.75) < 0.01 and res["trim"]["polarity"] == 1
    assert abs(res["trim"]["delay_samples"]) < 0.02


def test_deterministic_and_seeded(tmp_path, outdir):
    d, _ = outdir
    p1 = _run("expose_ref.fixtures_cli", tmp_path / "again", "--names", "delay")
    p2 = _run("expose_ref.fixtures_cli", tmp_path / "seed7", "--names", "delay", "--seed", 7)
    assert p1.returncode == 0 and p2.returncode == 0, p1.stderr + p2.stderr
    for f in ("delay_send.wav", "delay_return.wav"):
        assert (tmp_path / "again" / f).read_bytes() == (d / f).read_bytes()
        assert (tmp_path / "seed7" / f).read_bytes() != (d / f).read_bytes()
    assert sorted(os.listdir(tmp_path / "again")) == ["delay_return.wav", "delay_send.wav", "manifest.json"]


def test_bad_input_exits_2_and_writes_nothing(tmp_path):
    p = _run("expose_ref.fixtures_cli", tmp_path / "bogus", "--names", "trim,bogus")
    assert p.returncode == 2 and "unknown fixture" in p.stderr
    assert not (tmp_path / "bogus").exists()
    # At rms 0.25 the Gaussian Send passes full scale: refuse rather than clip.
    p = _run("expose_ref.fixtures_cli", tmp_path / "hot", "--rms", 0.25)
    assert p.returncode == 2 and "clip" in p.stderr
    assert not (tmp_path / "hot").exists()
