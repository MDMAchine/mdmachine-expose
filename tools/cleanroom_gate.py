#!/usr/bin/env python3
"""Clean-room gate: fail closed if a blocklisted term appears in the repo.

Two subcommands:

  check  Walks every tracked and untracked-but-not-ignored file (path and
         contents), every commit message in history and, optionally, a pending
         commit message file. Exit 0 only when the blocklist loaded and no
         blocklisted term was found. Any hit, an unreadable or empty blocklist,
         or any git error gives exit 1.

  build  Turns a plain term list kept OUTSIDE the repo into the hash file kept
         inside it. Refuses a term list that lives inside the repo.

Matching. Text is normalised to lowercase ASCII alphanumeric tokens (so
`Foo_Bar`, `foo-bar`, `FOO bar` and `foo/bar` all become `foo bar`). A term is
stored as SHA-256(salt || 0x0A || normalised term), FIPS 180-4, hex encoded,
with a fresh 128-bit random salt per build (Python `secrets`). The scanner
hashes every token n-gram of every line up to the longest term and looks it up.
The hash file therefore never holds a plain term; a reader learns only how many
terms there are and the longest token count. Terms that span a line break, and
terms glued to other letters inside one token (camelCase prefixes), are not
matched; list such variants explicitly.

Hook: `git config core.hooksPath tools/hooks` runs `check` before every commit
(pre-commit) and on the new message (commit-msg). pre-commit reads the working
tree, not the index.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys

TOKEN_RE = re.compile(r"[a-z0-9]+")
MAX_FILE_BYTES = 8 * 1024 * 1024
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.dirname(HERE)
DEFAULT_HASHES = os.path.join(HERE, "cleanroom_blocklist.json")


class GateError(Exception):
    pass


def tokens(text):
    return TOKEN_RE.findall(text.lower())


def term_hash(salt, normalised):
    return hashlib.sha256((salt + "\n" + normalised).encode("utf-8")).hexdigest()


def load_blocklist(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        salt = data["salt"]
        hashes = set(data["hashes"])
        max_n = int(data["max_ngram"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise GateError(f"blocklist unreadable: {path}: {e}")
    if not isinstance(salt, str) or len(salt) < 32:
        raise GateError("blocklist salt missing or shorter than 128 bits")
    if not hashes or max_n < 1:
        raise GateError("blocklist is empty; refusing to pass an unchecked tree")
    return salt, hashes, max_n


def scan_text(text, salt, hashes, max_n):
    """Yield (line_no, n, hash) for each blocklisted n-gram in text."""
    for line_no, line in enumerate(text.splitlines(), 1):
        toks = tokens(line)
        for n in range(1, max_n + 1):
            for i in range(len(toks) - n + 1):
                h = term_hash(salt, " ".join(toks[i:i + n]))
                if h in hashes:
                    yield line_no, n, h


def git(repo, *args):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True)
    if r.returncode != 0:
        raise GateError(f"git {' '.join(args)} failed: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout


def repo_files(repo):
    out = git(repo, "ls-files", "-z", "-co", "--exclude-standard")
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def commit_messages(repo):
    head = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "-q", "HEAD"],
                          capture_output=True)
    if head.returncode != 0:
        return []  # no commits yet
    out = git(repo, "log", "--all", "--format=%H%x00%B%x1e").decode("utf-8", "replace")
    msgs = []
    for rec in out.split("\x1e"):
        rec = rec.strip("\n")
        if rec:
            sha, _, body = rec.partition("\0")
            msgs.append((sha, body))
    return msgs


def check(repo, hashes_path, message_file=None):
    salt, hashes, max_n = load_blocklist(hashes_path)
    hits = []

    def report(where, n, h):
        hits.append(f"{where}: blocked term ({n} token(s), id {h[:10]})")

    files = repo_files(repo)
    for rel in files:
        for _, n, h in scan_text(rel, salt, hashes, max_n):
            report(f"path {rel}", n, h)
        full = os.path.join(repo, rel)
        if not os.path.isfile(full):
            continue  # deleted in the working tree
        with open(full, "rb") as f:
            raw = f.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise GateError(f"{rel} is over {MAX_FILE_BYTES} bytes; refusing to skip it")
        text = raw.decode("utf-8", "replace")
        for line_no, n, h in scan_text(text, salt, hashes, max_n):
            report(f"{rel}:{line_no}", n, h)
    msgs = commit_messages(repo)
    for sha, body in msgs:
        for line_no, n, h in scan_text(body, salt, hashes, max_n):
            report(f"commit {sha[:12]} message line {line_no}", n, h)
    if message_file:
        with open(message_file, "r", encoding="utf-8", errors="replace") as f:
            for line_no, n, h in scan_text(f.read(), salt, hashes, max_n):
                report(f"pending message line {line_no}", n, h)
    for line in hits:
        print(line)
    print(f"cleanroom gate: {len(files)} files, {len(msgs)} commit messages, "
          f"{len(hashes)} blocked terms, {len(hits)} hits")
    return 0 if not hits else 1


def build(terms_path, out_path, repo):
    repo_real = os.path.realpath(repo)
    terms_real = os.path.realpath(terms_path)
    if os.path.commonpath([repo_real, terms_real]) == repo_real:
        raise GateError("the term list must live outside the repo")
    with open(terms_path, "r", encoding="utf-8") as f:
        normalised = set()
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            norm = " ".join(tokens(line))
            if norm:
                normalised.add(norm)
    if not normalised:
        raise GateError("term list is empty")
    salt = secrets.token_hex(16)
    data = {
        "comment": "Clean-room gate blocklist: salted SHA-256 of normalised terms. "
                   "Rebuild with tools/cleanroom_gate.py build --terms <file outside repo>.",
        "salt": salt,
        "max_ngram": max(len(t.split()) for t in normalised),
        "hashes": sorted(term_hash(salt, t) for t in normalised),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    print(f"wrote {len(normalised)} hashed terms to {out_path}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--repo", default=DEFAULT_REPO)
    c.add_argument("--hashes", default=DEFAULT_HASHES)
    c.add_argument("--message-file")
    b = sub.add_parser("build")
    b.add_argument("--terms", required=True)
    b.add_argument("--out", default=DEFAULT_HASHES)
    b.add_argument("--repo", default=DEFAULT_REPO)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            return check(a.repo, a.hashes, a.message_file)
        return build(a.terms, a.out, a.repo)
    except Exception as e:  # fail closed on anything unexpected
        print(f"cleanroom gate: FAIL CLOSED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
