"""Input-exclusion register: a quarantine list of source names or paths.

Empty by default. It checks only the entries you add, and only where a caller passes it to
``check``; nothing consults it implicitly.

Entries are case-insensitive substrings matched against the
source name or path; a match raises ExclusionError.
"""

from __future__ import annotations

import json


class ExclusionError(RuntimeError):
    pass


class ExclusionRegister:
    def __init__(self, entries=None):
        self.entries = {}
        for key, reason in (entries or {}).items():
            self.add(key, reason)

    def add(self, pattern, reason):
        if not pattern or not reason:
            raise ValueError("pattern and reason are required")
        self.entries[pattern.lower()] = reason

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def check(self, source):
        s = str(source).lower()
        for pat, reason in self.entries.items():
            if pat in s:
                raise ExclusionError(f"source {source!r} is quarantined ({reason})")

    def guarded_load(self, source, loader):
        """Check the source against the register, then call loader(source)."""
        self.check(source)
        return loader(source)
