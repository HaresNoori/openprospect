"""Self-validating run manifest. Written only if its own checks pass."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from . import __version__
from .evidence import Ledger, LedgerError, ReproLevel


class ManifestError(ValueError):
    pass


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def config_hash(config):
    return hashlib.sha256(_canon(config).encode("utf-8")).hexdigest()


def array_checksum(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def build_manifest(config, seed, layers, metrics, ledger, repro=ReproLevel.R4):
    """layers: dict name -> ndarray. metrics: dict name -> float."""
    return {
        "package_version": __version__,
        "seed": seed,
        "config": config,
        "config_hash": config_hash(config),
        "repro_level": repro.name,
        "layer_checksums": {k: array_checksum(v) for k, v in sorted(layers.items())},
        "metrics": {k: metrics[k] for k in sorted(metrics)},
        "ledger": ledger.to_dict(),
    }


def validate_manifest(m):
    """Raise ManifestError on any inconsistency."""
    for key in ("package_version", "seed", "config", "config_hash", "repro_level",
                "layer_checksums", "metrics", "ledger"):
        if key not in m:
            raise ManifestError(f"missing field {key!r}")
    if not isinstance(m["seed"], int):
        raise ManifestError("seed must be an integer")
    if m["config_hash"] != config_hash(m["config"]):
        raise ManifestError("config hash does not match config")
    if m["repro_level"] not in ReproLevel.__members__:
        raise ManifestError("unknown reproducibility level")
    if not m["layer_checksums"]:
        raise ManifestError("no layer checksums")
    for k, v in m["layer_checksums"].items():
        if not (isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)):
            raise ManifestError(f"bad checksum for layer {k!r}")
    for k, v in m["metrics"].items():
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ManifestError(f"metric {k!r} is not a finite number")
        if k not in m["ledger"]:
            raise ManifestError(f"metric {k!r} has no ledger entry")
    for k in m["layer_checksums"]:
        if k not in m["ledger"]:
            raise ManifestError(f"layer {k!r} has no ledger entry")
    for k, v in m["ledger"].items():
        if v.get("state") is None:
            raise ManifestError(f"ledger item {k!r} lacks an evidence state")


def write_manifest(path, manifest):
    """Validate, then write. On failure nothing is written."""
    validate_manifest(manifest)
    text = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


__all__ = ["ManifestError", "LedgerError", "Ledger", "build_manifest",
           "validate_manifest", "write_manifest", "array_checksum", "config_hash"]
