"""Scan a repo for denylisted terms in file contents and file names.

Usage: python -B scripts/privacy_check.py DENYLIST_FILE [REPO_ROOT]

The denylist is supplied by the caller (one term per line, blank lines and
lines starting with '#' ignored); none is stored in the repo. Matching is
case-insensitive. A term that begins or ends with a letter or digit must not be
embedded inside a longer alphanumeric word at that end (so a short term does
not hit unrelated longer words). Skips the .git directory. Exit 0 if clean,
1 on any hit, 2 on usage error. Hits are printed without the file text.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def build_patterns(terms):
    pats = []
    for t in terms:
        left = r"(?<![A-Za-z0-9])" if t[0].isalnum() else ""
        right = r"(?![A-Za-z0-9])" if t[-1].isalnum() else ""
        pats.append((t, re.compile(left + re.escape(t) + right, re.IGNORECASE)))
    return pats


def scan(root, terms):
    pats = build_patterns(terms)
    hits = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if ".git" in rel.parts:
            continue
        for t, p in pats:
            if p.search(str(rel)):
                hits.append((str(rel), "filename", t))
        if path.is_file():
            try:
                text = path.read_bytes().decode("utf-8", errors="ignore")
            except OSError:
                continue
            for t, p in pats:
                m = p.search(text)
                if m:
                    line = text.count("\n", 0, m.start()) + 1
                    hits.append((str(rel), f"content line {line}", t))
    return hits


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    deny = Path(argv[1])
    root = Path(argv[2]) if len(argv) > 2 else Path(__file__).resolve().parent.parent
    terms = [ln.strip() for ln in deny.read_text(encoding="utf-8").splitlines()]
    terms = [t for t in terms if t and not t.startswith("#")]
    hits = scan(root, terms)
    for rel, where, term in hits:
        print(f"HIT {rel} [{where}] term-index={terms.index(term)}")
    print(f"{len(hits)} hit(s) across {len(terms)} terms")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
