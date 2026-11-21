"""Evidence-state ledger and reproducibility ladder."""

from __future__ import annotations

import enum

from .grid import EVIDENCE_STATES


class ReproLevel(enum.Enum):
    """Reproducibility ladder."""

    R0 = "unrecoverable"
    R1 = "described in prose only"
    R2 = "inputs and code available, results may differ"
    R3 = "re-run gives equivalent results within tolerance"
    R4 = "exact reproduction (identical checksums)"


class LedgerError(ValueError):
    pass


class Ledger:
    """Every layer and metric carries one of verified|reported|assumed|unknown."""

    def __init__(self):
        self._items = {}

    def add(self, name, state=None, kind="metric", note=""):
        if state is not None and state not in EVIDENCE_STATES:
            raise LedgerError(f"{name}: invalid state {state!r}")
        self._items[name] = {"kind": kind, "state": state, "note": note}

    def missing(self):
        return sorted(k for k, v in self._items.items() if v["state"] is None)

    def assert_complete(self):
        miss = self.missing()
        if miss:
            raise LedgerError(f"ledger items without an evidence state: {miss}")

    def names(self):
        return sorted(self._items)

    def to_dict(self):
        return {k: dict(self._items[k]) for k in sorted(self._items)}


def write_report(path, title, ledger, sections):
    """Write a Markdown report; refuses if the ledger is incomplete.

    sections: list of (heading, body_text).
    """
    ledger.assert_complete()
    lines = [f"# {title}", ""]
    for heading, body in sections:
        lines += [f"## {heading}", "", body, ""]
    lines += ["## Evidence ledger", "", "| item | kind | state | note |", "|---|---|---|---|"]
    for name, v in ledger.to_dict().items():
        lines.append(f"| {name} | {v['kind']} | {v['state']} | {v['note']} |")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
