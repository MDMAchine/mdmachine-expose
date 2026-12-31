"""Command-line entrypoint for the MATCH reference model.

    python -m expose_ref.match_cli SEND.wav RETURN.wav [--channel N] [--max-lag N]

Reads two PCM WAV files (16, 24 or 32 bit integer; any channel count, one
channel is analysed), crops them to their common length and prints the
alignment as one JSON object on stdout:

    {"delay_samples": .., "delay_ms": .., "polarity": +1|-1, "gain_db": ..,
     "sample_rate": .., "frames": ..}

Exit codes: 0 ok, 2 bad input (unreadable file, sample-rate mismatch, silent or
too-short signal).
"""
import argparse
import json
import sys
import wave

import numpy as np

from .match import estimate_alignment


def read_wav(path, channel=0):
    """Return (samples as float64 in [-1, 1), sample_rate) for one channel."""
    frames, fs = read_wav_frames(path)
    nch = frames.shape[1]
    if channel >= nch:
        raise ValueError(f"{path}: channel {channel} requested, file has {nch}")
    return frames[:, channel], fs


def read_wav_frames(path):
    """Return (frames as float64 in [-1, 1) with shape (n, channels), sample_rate)."""
    with wave.open(str(path), "rb") as w:
        nch, width, fs, nframes = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(nframes)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float64) / float(1 << 23)
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)
    else:
        raise ValueError(f"{path}: unsupported sample width {width * 8} bit")
    return x.reshape(-1, nch), fs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="expose_ref.match_cli",
                                 description="Estimate latency, polarity and gain of RETURN vs SEND.")
    ap.add_argument("send")
    ap.add_argument("ret", metavar="return")
    ap.add_argument("--channel", type=int, default=0, help="channel to analyse (default 0)")
    ap.add_argument("--max-lag", type=int, default=4800, help="largest lag searched, samples")
    a = ap.parse_args(argv)
    try:
        x, fs_x = read_wav(a.send, a.channel)
        y, fs_y = read_wav(a.ret, a.channel)
        if fs_x != fs_y:
            raise ValueError(f"sample rate mismatch: send {fs_x} Hz, return {fs_y} Hz")
        n = min(len(x), len(y))
        al = estimate_alignment(x[:n], y[:n], max_lag=a.max_lag)
    except (OSError, EOFError, wave.Error, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({
        "delay_samples": round(al.delay_samples, 6),
        "delay_ms": round(al.delay_samples / fs_x * 1000.0, 6),
        "polarity": al.polarity,
        "gain_db": round(al.gain_db, 6),
        "sample_rate": fs_x,
        "frames": n,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
