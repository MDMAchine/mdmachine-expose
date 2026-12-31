"""Command-line entrypoint for the slice 8 loudness reference model.

    python -m expose_ref.loudness_cli measure FILE.wav [--start S] [--end S] [--weights G,G,..]
    python -m expose_ref.loudness_cli trim SEND.wav RETURN.wav --start S --length L [--weights ..]

Reads PCM WAV files (16, 24 or 32 bit integer, all channels) and prints one
JSON object on stdout.

measure: {"integrated_lufs": .., "channels": .., "sample_rate": .., "frames": ..}
    BS.1770-4 gated integrated loudness over [start, end) (whole file by
    default); null when nothing passes the gates.

trim: {"trim_db": .., "send_lufs": .., "return_lufs": .., "return_trimmed_lufs": ..,
       "start_s": .., "length_s": .., "sample_rate": .., "frames": ..}
    The static trim latched from one 3 to 5 s window (0.01 dB steps), and the
    Return loudness over the same window after the latched trim is applied.
    Send and Return are cropped to their common length.

--weights gives one BS.1770 channel weight per channel (default 1.0 each;
1.41 for surround Ls/Rs).

Exit codes: 0 ok, 2 bad input (unreadable file, sample-rate or channel-count
mismatch, window outside 3 to 5 s, window below the absolute gate).
"""
import argparse
import json
import math
import sys
import wave

from .loudness import LatchedTrim, integrated_loudness, measure_static_trim
from .match_cli import read_wav_frames


def _channels(path):
    frames, fs = read_wav_frames(path)
    return frames.T, fs  # (channels, n)


def _weights(text, nch):
    if text is None:
        return None
    g = [float(v) for v in text.split(",")]
    if len(g) != nch:
        raise ValueError(f"--weights has {len(g)} values, file has {nch} channels")
    return g


def _lufs(v):
    return round(v, 6) if math.isfinite(v) else None


def _measure(a):
    x, fs = _channels(a.file)
    g = _weights(a.weights, x.shape[0])
    lufs = integrated_loudness(x, fs, a.start, a.end, g)
    return {"integrated_lufs": _lufs(lufs), "channels": x.shape[0],
            "sample_rate": fs, "frames": x.shape[1]}


def _trim(a):
    x, fs_x = _channels(a.send)
    y, fs_y = _channels(a.ret)
    if fs_x != fs_y:
        raise ValueError(f"sample rate mismatch: send {fs_x} Hz, return {fs_y} Hz")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"channel count mismatch: send {x.shape[0]}, return {y.shape[0]}")
    n = min(x.shape[1], y.shape[1])
    x, y = x[:, :n], y[:, :n]
    g = _weights(a.weights, x.shape[0])
    trim = LatchedTrim()
    trim.latch(measure_static_trim(x, y, fs_x, a.start, a.length, g))
    end = a.start + a.length
    return {
        "trim_db": trim.trim_db,
        "send_lufs": _lufs(integrated_loudness(x, fs_x, a.start, end, g)),
        "return_lufs": _lufs(integrated_loudness(y, fs_x, a.start, end, g)),
        "return_trimmed_lufs": _lufs(integrated_loudness(trim.apply(y), fs_x, a.start, end, g)),
        "start_s": a.start,
        "length_s": a.length,
        "sample_rate": fs_x,
        "frames": n,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="expose_ref.loudness_cli",
                                 description="BS.1770-4 gated loudness and latched static trim.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="integrated loudness of one file")
    m.add_argument("file")
    m.add_argument("--start", type=float, default=None, help="window start, s")
    m.add_argument("--end", type=float, default=None, help="window end, s")
    m.add_argument("--weights", default=None, help="comma-separated channel weights")
    t = sub.add_parser("trim", help="latch the static trim of RETURN vs SEND over one window")
    t.add_argument("send")
    t.add_argument("ret", metavar="return")
    t.add_argument("--start", type=float, required=True, help="window start, s")
    t.add_argument("--length", type=float, required=True, help="window length, 3 to 5 s")
    t.add_argument("--weights", default=None, help="comma-separated channel weights")
    a = ap.parse_args(argv)
    try:
        out = _measure(a) if a.cmd == "measure" else _trim(a)
    except (OSError, EOFError, wave.Error, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
