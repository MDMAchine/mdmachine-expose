"""Slice 16: offline MCP server, driven end to end over stdio.

Starts `python -m expose_ref.mcp_server` as a child process and talks
newline-delimited JSON-RPC 2.0 to it, exactly as an MCP client does:

* handshake: initialize (version negotiation, tools capability), the
  initialized notification gets no reply, ping, tools/list with schemas;
* every tool on WAV files written from the slice 12 fixtures (trim, delay,
  invert, tanh) and from 1 kHz / 19.1 kHz test tones: numbers equal the
  reference module called directly on the same file data (1e-9), and land
  near the value each fixture was built with;
* protocol errors (-32700, -32601, -32602) and tool errors (isError) keep the
  server alive; stdout carries only protocol lines;
* offline: the server module imports nothing that can open a connection.
"""
import ast
import json
import os
import subprocess
import sys
import wave

import numpy as np
import pytest

REF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference"))
sys.path.insert(0, REF_DIR)
from expose_ref import diff as D  # noqa: E402
from expose_ref.fixtures import DELAY_SAMPLES, TRIM_DB, make_fixture  # noqa: E402
from expose_ref.loudness import integrated_loudness  # noqa: E402
from expose_ref.match import estimate_alignment  # noqa: E402
from expose_ref.match_cli import read_wav_frames  # noqa: E402
from expose_ref.receipt import receipt_json  # noqa: E402
from expose_ref.verify import measure_foldback, measure_thd  # noqa: E402

TOL = 1e-9
EDGE = 2048 + 64  # slice 12 interior, clear of the FFT delay's circular edges
SERVER_SRC = os.path.join(REF_DIR, "expose_ref", "mcp_server.py")
TOOL_NAMES = {"expose_align", "expose_loudness", "expose_null_residual",
              "expose_thd", "expose_foldback", "expose_receipt"}


def write_wav32(path, x, fs):
    q = np.clip(np.round(np.asarray(x, dtype=np.float64) * 2.0 ** 31), -2 ** 31, 2 ** 31 - 1).astype("<i4")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(4)
        w.setframerate(int(fs))
        w.writeframes(q.tobytes())
    return str(path)


def tone(fs, f0, dbfs, seconds=1.0):
    n = int(round(fs * seconds))
    return 10.0 ** (dbfs / 20.0) * np.sin(2 * np.pi * f0 * np.arange(n) / fs)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("mcp16")
    out = {}
    for name in ("trim", "delay", "invert", "tanh"):
        fx = make_fixture(name, rms=0.1)
        out[name] = (write_wav32(d / f"{name}_send.wav", fx.send, fx.fs),
                     write_wav32(d / f"{name}_ret.wav", fx.ret, fx.fs))
    t = tone(48000, 1000.0, -1.0)
    out["sine_clean"] = write_wav32(d / "sine_clean.wav", t, 48000)
    out["sine_tanh"] = write_wav32(d / "sine_tanh.wav", np.tanh(2.0 * t) / 2.0, 48000)
    h = tone(44100, 19100.0, -1.0)
    out["hf_clean"] = write_wav32(d / "hf_clean.wav", h, 44100)
    out["hf_clip"] = write_wav32(d / "hf_clip.wav", np.clip(h, -0.3, 0.3), 44100)
    out["sr44"] = write_wav32(d / "sr44.wav", tone(44100, 1000.0, -6.0), 44100)
    return out


class Client:
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, "-m", "expose_ref.mcp_server"], cwd=REF_DIR,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, encoding="utf-8", bufsize=1)
        self.next_id = 0

    def send_raw(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self):
        line = self.p.stdout.readline()
        assert line, f"server closed stdout; rc={self.p.poll()} stderr={self.p.stderr.read()[-400:]!r}"
        return json.loads(line)

    def rpc(self, method, params=None):
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send_raw(json.dumps(msg))
        resp = self.read()
        assert resp.get("id") == self.next_id, resp
        return resp

    def tool(self, name, **args):
        r = self.rpc("tools/call", {"name": name, "arguments": args})["result"]
        if not r["isError"]:
            assert json.loads(r["content"][0]["text"]) == r["structuredContent"]
        return r


@pytest.fixture(scope="module")
def mcp():
    c = Client()
    init = c.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                "clientInfo": {"name": "pytest", "version": "0"}})
    c.init = init
    c.send_raw(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
    yield c
    c.p.stdin.close()
    c.p.wait(timeout=20)
    assert c.p.returncode == 0


def ch0(path):
    x, fs = read_wav_frames(path)
    return x[:, 0], fs


def test_handshake_and_list(mcp):
    r = mcp.init["result"]
    assert r["protocolVersion"] == "2025-06-18"
    assert "tools" in r["capabilities"] and r["serverInfo"]["name"] == "mdmachine-expose"
    # the initialized notification got no reply: the next reply is ping's own
    assert mcp.rpc("ping")["result"] == {}
    tools = mcp.rpc("tools/list")["result"]["tools"]
    assert {t["name"] for t in tools} == TOOL_NAMES
    for t in tools:
        assert t["description"] and t["inputSchema"]["type"] == "object" and t["inputSchema"]["required"]


def test_version_negotiation():
    c = Client()
    try:
        assert c.rpc("initialize", {"protocolVersion": "2099-01-01"})["result"]["protocolVersion"] == "2025-06-18"
        assert c.rpc("initialize", {"protocolVersion": "2024-11-05"})["result"]["protocolVersion"] == "2024-11-05"
    finally:
        c.p.stdin.close()
        c.p.wait(timeout=20)


@pytest.mark.parametrize("name", ["trim", "delay", "invert", "tanh"])
def test_align(mcp, files, name):
    s, r = files[name]
    out = mcp.tool("expose_align", send_path=s, return_path=r)["structuredContent"]["channels"][0]
    x, fs = ch0(s)
    y, _ = ch0(r)
    al = estimate_alignment(x, y)
    assert abs(out["delay_samples"] - al.delay_samples) < TOL and out["polarity"] == al.polarity
    assert abs(out["gain_db"] - al.gain_db) < TOL
    print(f"{name}: delay {out['delay_samples']:.4f} pol {out['polarity']} gain {out['gain_db']:.4f} dB")
    want = {"trim": (0.0, 1, TRIM_DB), "delay": (DELAY_SAMPLES, 1, 0.0), "invert": (0.0, -1, 0.0)}
    if name in want:
        d, p, g = want[name]
        assert abs(out["delay_samples"] - d) < 0.01 and out["polarity"] == p and abs(out["gain_db"] - g) < 0.01
        assert abs(out["delay_ms"] - d * 1000.0 / fs) < 1e-6


def test_loudness(mcp, files):
    s, r = files["trim"]
    a = mcp.tool("expose_loudness", path=s)["structuredContent"]["integrated_lufs"]
    b = mcp.tool("expose_loudness", path=r)["structuredContent"]["integrated_lufs"]
    x, fs = read_wav_frames(s)
    assert abs(a - integrated_loudness(x.T, fs)) < TOL
    print(f"send {a:.4f} LUFS, return {b:.4f} LUFS, delta {b - a:.5f} dB")
    assert abs((b - a) - TRIM_DB) < 0.005


@pytest.mark.parametrize("name", ["trim", "delay", "invert", "tanh"])
def test_null_residual(mcp, files, name):
    s, r = files[name]
    out = mcp.tool("expose_null_residual", send_path=s, return_path=r)["structuredContent"]["channels"][0]
    x, fs = ch0(s)
    y, _ = ch0(r)
    ref = D.difference(x, y, fs)
    assert abs(out["residual_rms_dbfs"] - D.rms_dbfs(ref.delta)) < TOL
    assert abs(out["residual_peak_dbfs"] - D.peak_dbfs(ref.delta)) < TOL
    depth = out["null_depth_db"]
    print(f"{name}: residual {out['residual_rms_dbfs']:.3f} dBFS, null depth {depth:.3f} dB")
    assert abs(depth - (D.rms_dbfs(ref.delta) - D.rms_dbfs(x))) < TOL
    if name == "trim":  # gain stays in the delta: 20 log10(10^(0.75/20) - 1)
        assert abs(depth - 20 * np.log10(10 ** (TRIM_DB / 20) - 1)) < 0.05
    elif name == "invert":
        assert depth < -80.0
    elif name == "delay":  # whole file holds the FFT delay's circular edges; slice 12 nulls the interior
        assert -60.0 < depth < -20.0
        inner = mcp.tool("expose_null_residual", send_path=s, return_path=r,
                         edge_samples=EDGE)["structuredContent"]["channels"][0]
        sl = slice(EDGE, len(x) - EDGE)
        assert abs(inner["null_depth_db"] - (D.rms_dbfs(ref.delta[sl]) - D.rms_dbfs(x[sl]))) < TOL
        print(f"delay interior null depth {inner['null_depth_db']:.3f} dB")
        assert inner["null_depth_db"] < -60.0
    else:
        assert -60.0 < depth < -10.0


def test_thd(mcp, files):
    clean = mcp.tool("expose_thd", path=files["sine_clean"])["structuredContent"]
    hot = mcp.tool("expose_thd", path=files["sine_tanh"])["structuredContent"]
    x, fs = ch0(files["sine_tanh"])
    ref = measure_thd(x, fs, 1000.0)
    assert abs(hot["thd_pct"] - ref.thd_pct) < TOL and abs(hot["thd_db"] - ref.thd_db) < TOL
    assert abs(hot["fundamental_dbfs"] - ref.fundamental_dbfs) < TOL
    print(f"THD clean {clean['thd_pct']:.2e} %, tanh {hot['thd_pct']:.3f} % ({hot['thd_db']:.2f} dB)")
    assert clean["thd_pct"] < 1e-3 and hot["thd_pct"] > 5.0


def test_foldback(mcp, files):
    clean = mcp.tool("expose_foldback", path=files["hf_clean"])["structuredContent"]
    hot = mcp.tool("expose_foldback", path=files["hf_clip"])["structuredContent"]
    x, fs = ch0(files["hf_clip"])
    ref = measure_foldback(x, fs, 19100.0)
    assert abs(hot["floor_total_dbfs"] - ref.floor_total_dbfs) < TOL
    assert abs(hot["floor_peak_dbfs"] - ref.floor_peak_dbfs) < TOL and hot["floor_peak_hz"] == ref.floor_peak_hz
    assert len(hot["alias_dbfs"]) == len(ref.alias_dbfs)
    print(f"floor clean {clean['floor_total_dbfs']:.2f} dBFS, clip {hot['floor_total_dbfs']:.2f} dBFS")
    assert clean["floor_total_dbfs"] < -120.0 and hot["floor_total_dbfs"] > -40.0


@pytest.mark.parametrize("name", ["trim", "tanh"])
def test_receipt(mcp, files, name):
    s, r = files[name]
    out = mcp.tool("expose_receipt", send_path=s, return_path=r, chain_name=f"fx {name}")["structuredContent"]
    x, fs = read_wav_frames(s)
    y, _ = read_wav_frames(r)
    ref = json.loads(json.dumps(receipt_json(x, y, fs, f"fx {name}"), allow_nan=False))
    assert list(out) == list(ref)
    assert out == ref
    assert out["verify"]["status"] == "not_measured"


def test_errors_keep_server_alive(mcp, files):
    mcp.send_raw("{not json")
    assert mcp.read()["error"]["code"] == -32700
    assert mcp.rpc("does/not/exist")["error"]["code"] == -32601
    assert mcp.rpc("tools/call", {"name": "nope", "arguments": {}})["error"]["code"] == -32602
    bad = [mcp.tool("expose_loudness", path=os.path.join(REF_DIR, "missing.wav")),
           mcp.tool("expose_loudness"),
           mcp.tool("expose_loudness", path=files["sine_clean"], bogus=1),
           mcp.tool("expose_align", send_path=files["sine_clean"], return_path=files["sr44"]),
           mcp.tool("expose_receipt", send_path=files["trim"][0], return_path=files["trim"][1], chain_name=" "),
           mcp.tool("expose_null_residual", send_path=files["trim"][0], return_path=files["trim"][1],
                    edge_samples=10 ** 7)]
    assert [b["isError"] for b in bad] == [True] * 6
    assert "sample rate mismatch" in bad[3]["content"][0]["text"]
    assert mcp.rpc("ping")["result"] == {}


def test_offline_imports():
    tree = ast.parse(open(SERVER_SRC, encoding="utf-8").read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mods.add(node.module.split(".")[0])
    assert mods <= {"json", "math", "os", "sys", "wave", "numpy"}, mods
