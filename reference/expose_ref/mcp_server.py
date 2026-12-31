"""Slice 16: offline MCP server (stdio) over the EXPOSE reference measurements.

    python -m expose_ref.mcp_server            (run from the `reference` folder)

Speaks the Model Context Protocol stdio transport: one JSON-RPC 2.0 message
per line on stdin / stdout, UTF-8, no embedded newlines. Logs go to stderr
only; stdout carries protocol messages and nothing else.

The MCP Python SDK is deliberately not used: it pulls in HTTP / ASGI packages
(httpx, starlette, uvicorn) this server has no use for. The protocol subset an
MCP client needs for tools is small and implemented here by hand:
`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`.

Offline only: no network listener, no sockets, no telemetry, no downloads.
The tools read local PCM WAV files (16 / 24 / 32 bit integer) and return the
reference numbers as JSON (`structuredContent` plus the same JSON as text):

* expose_align         latency, polarity, gain of Return vs Send (slice 1)
* expose_loudness      BS.1770 gated integrated loudness (slice 2)
* expose_null_residual Return minus aligned Send, RMS / peak / null depth (slice 10)
* expose_thd           THD of a recorded steady tone (slice 13)
* expose_foldback      inharmonic Nyquist foldback floor of a recorded tone (slice 13)
* expose_receipt       Verification Receipt JSON for a recorded pair (slice 15)

Tool failures (unreadable file, rate mismatch, silent input) come back as a
normal result with `isError: true`, as the MCP spec asks; protocol failures
use JSON-RPC error codes (-32700 parse, -32600 request, -32601 method,
-32602 params).
"""
import json
import math
import os
import sys
import wave

import numpy as np

from . import diff as _diff
from .loudness import integrated_loudness
from .match import estimate_alignment
from .match_cli import read_wav_frames
from .receipt import receipt_json
from .verify import measure_foldback, measure_thd

SERVER_NAME = "mdmachine-expose"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602


class ToolInputError(ValueError):
    pass


def _clean(v):
    """JSON-safe copy: numpy scalars to Python, non-finite floats to None."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    return v


def _read(path):
    if not isinstance(path, str) or not path:
        raise ToolInputError("path must be a non-empty string")
    if not os.path.isfile(path):
        raise ToolInputError(f"no such file: {path}")
    x, fs = read_wav_frames(path)
    if x.shape[0] == 0:
        raise ToolInputError(f"empty file: {path}")
    return x, int(fs)


def _pair(a):
    x, fs_x = _read(a.get("send_path"))
    y, fs_y = _read(a.get("return_path"))
    if fs_x != fs_y:
        raise ToolInputError(f"sample rate mismatch: Send {fs_x} Hz, Return {fs_y} Hz")
    if x.shape[1] != y.shape[1]:
        raise ToolInputError(f"channel count mismatch: Send {x.shape[1]}, Return {y.shape[1]}")
    n = min(x.shape[0], y.shape[0])
    return x[:n], y[:n], fs_x


def _rms_db(x):
    return _diff.rms_dbfs(np.asarray(x, dtype=np.float64))


def _channel(x, a):
    c = int(a.get("channel", 0))
    if not 0 <= c < x.shape[1]:
        raise ToolInputError(f"channel {c} out of range (file has {x.shape[1]})")
    return x[:, c]


def tool_align(a):
    x, y, fs = _pair(a)
    max_lag = int(a.get("max_lag", 4800))
    chans = []
    for c in range(x.shape[1]):
        al = estimate_alignment(x[:, c], y[:, c], max_lag=max_lag)
        chans.append({"channel": c, "delay_samples": al.delay_samples,
                      "delay_ms": al.delay_samples * 1000.0 / fs,
                      "polarity": al.polarity, "gain_db": al.gain_db})
    return {"sample_rate": fs, "frames": int(x.shape[0]), "channels": chans}


def tool_loudness(a):
    x, fs = _read(a.get("path"))
    return {"sample_rate": fs, "frames": int(x.shape[0]), "channels": int(x.shape[1]),
            "integrated_lufs": integrated_loudness(x.T, fs)}


def tool_null_residual(a):
    x, y, fs = _pair(a)
    max_lag = int(a.get("max_lag", 4800))
    edge = int(a.get("edge_samples", 0))
    if edge < 0 or 2 * edge >= x.shape[0]:
        raise ToolInputError(f"edge_samples {edge} leaves no interior in {x.shape[0]} frames")
    sl = slice(edge, x.shape[0] - edge)
    chans = []
    for c in range(x.shape[1]):
        r = _diff.difference(x[:, c], y[:, c], fs, max_lag=max_lag)
        delta = r.delta[sl]
        send_db, res_db = _rms_db(x[sl, c]), _rms_db(delta)
        chans.append({"channel": c, "delay_used_samples": r.delay_used,
                      "polarity": r.alignment.polarity,
                      "send_rms_dbfs": send_db, "residual_rms_dbfs": res_db,
                      "residual_peak_dbfs": _diff.peak_dbfs(delta),
                      "null_depth_db": res_db - send_db})
    return {"sample_rate": fs, "frames": int(x.shape[0]), "edge_samples": edge, "channels": chans}


def tool_thd(a):
    x, fs = _read(a.get("path"))
    r = measure_thd(_channel(x, a), fs, float(a.get("f0_hz", 1000.0)))
    return {"sample_rate": fs, "f0_hz": r.f0, "fundamental_dbfs": r.fundamental_dbfs,
            "harmonic_db": r.harmonic_db, "thd_ratio": r.thd_ratio,
            "thd_pct": r.thd_pct, "thd_db": r.thd_db}


def tool_foldback(a):
    x, fs = _read(a.get("path"))
    r = measure_foldback(_channel(x, a), fs, float(a.get("f0_hz", 19100.0)))
    return {"sample_rate": fs, "f0_hz": r.f0, "fundamental_dbfs": r.fundamental_dbfs,
            "floor_total_dbfs": r.floor_total_dbfs, "floor_peak_dbfs": r.floor_peak_dbfs,
            "floor_peak_hz": r.floor_peak_hz,
            "alias_dbfs": {str(k): {"hz": hz, "dbfs": db} for k, (hz, db) in r.alias_dbfs.items()},
            "thd_pct": r.thd.thd_pct}


def tool_receipt(a):
    name = a.get("chain_name")
    if not isinstance(name, str) or not name.strip():
        raise ToolInputError("chain_name must be a non-empty string")
    x, y, fs = _pair(a)
    return receipt_json(x, y, fs, name, max_lag=int(a.get("max_lag", 4800)))


_PATH = {"type": "string", "description": "Local PCM WAV file (16, 24 or 32 bit integer)."}
_PAIR = {"send_path": dict(_PATH, description="Send (dry) WAV file."),
         "return_path": dict(_PATH, description="Return (processed) WAV file, same rate and channels."),
         "max_lag": {"type": "integer", "minimum": 1, "default": 4800,
                     "description": "Largest latency searched, samples."}}
_TONE = {"path": _PATH, "channel": {"type": "integer", "minimum": 0, "default": 0}}


def _schema(props, required):
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


TOOLS = [
    ("expose_align", "Latency (samples / ms), polarity and static gain of Return relative to Send, per channel.",
     _schema(_PAIR, ["send_path", "return_path"]), tool_align),
    ("expose_loudness", "BS.1770 gated integrated loudness (LUFS) of a WAV file.",
     _schema({"path": _PATH}, ["path"]), tool_loudness),
    ("expose_null_residual", "Null test: Return minus delay / polarity aligned Send, residual RMS / peak dBFS and null depth dB, per channel.",
     _schema(dict(_PAIR, edge_samples={"type": "integer", "minimum": 0, "default": 0,
                                       "description": "Samples left out of the RMS / peak at each end."}),
             ["send_path", "return_path"]), tool_null_residual),
    ("expose_thd", "THD (ratio, %, dB) of a recorded steady tone, harmonics 2 to 10 below Nyquist.",
     _schema(dict(_TONE, f0_hz={"type": "number", "exclusiveMinimum": 0, "default": 1000.0}), ["path"]), tool_thd),
    ("expose_foldback", "Inharmonic Nyquist foldback floor (total / peak dBFS) of a recorded high tone, plus levels at predicted fold bins.",
     _schema(dict(_TONE, f0_hz={"type": "number", "exclusiveMinimum": 0, "default": 19100.0}), ["path"]), tool_foldback),
    ("expose_receipt", "Verification Receipt JSON for a recorded Send / Return pair (VERIFY reported as not_measured).",
     _schema(dict(_PAIR, chain_name={"type": "string", "minLength": 1}), ["send_path", "return_path", "chain_name"]),
     tool_receipt),
]
_BY_NAME = {t[0]: t for t in TOOLS}


def _check_args(schema, args):
    if not isinstance(args, dict):
        raise ToolInputError("arguments must be an object")
    missing = [k for k in schema["required"] if k not in args]
    if missing:
        raise ToolInputError(f"missing argument(s): {', '.join(missing)}")
    extra = [k for k in args if k not in schema["properties"]]
    if extra:
        raise ToolInputError(f"unknown argument(s): {', '.join(extra)}")


def call_tool(name, args):
    """Run one tool; returns the MCP CallToolResult dict."""
    _, _, schema, fn = _BY_NAME[name]
    try:
        _check_args(schema, args)
        out = _clean(fn(args))
        text = json.dumps(out, allow_nan=False)
        return {"content": [{"type": "text", "text": text}], "structuredContent": out, "isError": False}
    except (ToolInputError, OSError, EOFError, wave.Error, ValueError, TypeError) as e:
        return {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}


def _error(mid, code, msg):
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": msg}}


def handle(msg):
    """Handle one decoded JSON-RPC message; returns the response dict or None."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        mid = msg.get("id") if isinstance(msg, dict) else None
        if isinstance(msg, dict) and "method" not in msg and ("result" in msg or "error" in msg):
            return None  # a response to nothing we sent; ignore
        return _error(mid, INVALID_REQUEST, "invalid request")
    method, params = msg["method"], msg.get("params") or {}
    if "id" not in msg:
        return None  # notification (notifications/initialized, cancelled, ...): never answered
    mid = msg["id"]
    if not isinstance(params, dict):
        return _error(mid, INVALID_PARAMS, "params must be an object")
    if method == "initialize":
        asked = params.get("protocolVersion")
        ver = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        result = {"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}},
                  "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                  "instructions": "Offline EXPOSE reference measurements on local WAV files."}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [{"name": n, "description": d, "inputSchema": s} for n, d, s, _ in TOOLS]}
    elif method == "tools/call":
        name = params.get("name")
        if name not in _BY_NAME:
            return _error(mid, INVALID_PARAMS, f"unknown tool: {name}")
        result = call_tool(name, params.get("arguments") or {})
    else:
        return _error(mid, METHOD_NOT_FOUND, f"method not found: {method}")
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve(stdin, stdout):
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            resp = _error(None, PARSE_ERROR, "parse error")
        else:
            try:
                resp = handle(msg)
            except Exception as e:  # keep the server alive; never write tracebacks to stdout
                print(f"internal error: {e!r}", file=sys.stderr)
                mid = msg.get("id") if isinstance(msg, dict) else None
                resp = _error(mid, -32603, "internal error")
        if resp is not None:
            stdout.write(json.dumps(resp, allow_nan=False, separators=(",", ":")) + "\n")
            stdout.flush()


def main():
    stdin = open(sys.stdin.fileno(), "r", encoding="utf-8", closefd=False)
    stdout = open(sys.stdout.fileno(), "w", encoding="utf-8", newline="\n", closefd=False)
    serve(stdin, stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
