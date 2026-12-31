"""Slice 16 wire: the MCP server as a real MCP client launches it.

MCP clients (Claude Code and others) launch a stdio server from the
project's `.mcp.json`: `command` + `args` with `env` merged into the
inherited environment, cwd = the project root. This test reads that file
and launches exactly what it declares, from the repository root, then runs
the protocol handshake and two measurement tools end to end. The only
substitution: a bare `python` command runs as `sys.executable`, the same
interpreter (with numpy) that runs this test.
"""
import json
import os
import subprocess
import sys
import wave

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG = os.path.join(ROOT, ".mcp.json")
sys.path.insert(0, os.path.join(ROOT, "reference"))
from expose_ref.fixtures import DELAY_SAMPLES, TRIM_DB, make_fixture  # noqa: E402

NAME = "mdmachine-expose"
TOOLS = {"expose_align", "expose_loudness", "expose_null_residual",
         "expose_thd", "expose_foldback", "expose_receipt"}


def load_entry():
    assert os.path.isfile(CONFIG), f"no MCP client config at {CONFIG}"
    with open(CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    entry = cfg["mcpServers"][NAME]
    assert entry.get("type", "stdio") == "stdio" and "url" not in entry  # offline: stdio only
    return entry


def launch(entry, with_env=True):
    cmd = entry["command"]
    assert cmd in ("python", "python3"), cmd
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if with_env:
        env.update(entry.get("env", {}))
    return subprocess.Popen([sys.executable] + list(entry.get("args", [])), cwd=ROOT, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", bufsize=1)


def write_wav32(path, x, fs):
    q = np.clip(np.round(np.asarray(x, dtype=np.float64) * 2.0 ** 31), -2 ** 31, 2 ** 31 - 1).astype("<i4")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(4)
        w.setframerate(int(fs))
        w.writeframes(q.tobytes())
    return str(path)


def test_config_registers_server():
    entry = load_entry()
    print(f"{NAME}: {entry['command']} {' '.join(entry.get('args', []))} env={entry.get('env', {})}")
    assert entry.get("args", [])[:2] == ["-m", "expose_ref.mcp_server"]


def test_config_launch_end_to_end(tmp_path):
    entry = load_entry()
    files = {}
    for name in ("delay", "trim"):
        fx = make_fixture(name, rms=0.1)
        files[name] = (write_wav32(tmp_path / f"{name}_s.wav", fx.send, fx.fs),
                       write_wav32(tmp_path / f"{name}_r.wav", fx.ret, fx.fs))
    p = launch(entry)
    ids = iter(range(1, 100))

    def rpc(method, params=None):
        mid = next(ids)
        msg = {"jsonrpc": "2.0", "id": mid, "method": method}
        if params is not None:
            msg["params"] = params
        p.stdin.write(json.dumps(msg) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        assert line, f"server closed stdout; rc={p.poll()} stderr={p.stderr.read()[-400:]!r}"
        resp = json.loads(line)
        assert resp["id"] == mid, resp
        return resp["result"]

    def tool(name, **args):
        r = rpc("tools/call", {"name": name, "arguments": args})
        assert r["isError"] is False, r
        return r["structuredContent"]

    try:
        init = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "mcp-json-client", "version": "0"}})
        assert init["serverInfo"]["name"] == NAME and init["protocolVersion"] == "2025-06-18"
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        p.stdin.flush()
        listed = {t["name"] for t in rpc("tools/list")["tools"]}
        assert listed == TOOLS, listed
        al = tool("expose_align", send_path=files["delay"][0], return_path=files["delay"][1])["channels"][0]
        la = tool("expose_loudness", path=files["trim"][0])["integrated_lufs"]
        lb = tool("expose_loudness", path=files["trim"][1])["integrated_lufs"]
        print(f"align delay {al['delay_samples']:.4f} samples (want {DELAY_SAMPLES}), pol {al['polarity']}; "
              f"loudness {la:.4f} -> {lb:.4f} LUFS, delta {lb - la:.4f} dB (want {TRIM_DB})")
        assert abs(al["delay_samples"] - DELAY_SAMPLES) < 0.01 and al["polarity"] == 1
        assert abs((lb - la) - TRIM_DB) < 0.005
    finally:
        p.stdin.close()
        p.wait(timeout=20)
    assert p.returncode == 0, p.stderr.read()[-400:]


def test_config_env_is_load_bearing():
    # Without the env the config declares, the same command from the repo root
    # cannot find the package: the registration, not ambient state, wires it.
    p = launch(load_entry(), with_env=False)
    out, err = p.communicate("", timeout=30)
    print(f"without config env: rc={p.returncode}, {err.strip().splitlines()[-1] if err.strip() else ''}")
    assert p.returncode != 0 and "expose_ref" in err
