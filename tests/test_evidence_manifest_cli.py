import hashlib
import json

import numpy as np
import pytest

from openprospect import cli
from openprospect.evidence import Ledger, LedgerError, ReproLevel, write_report
from openprospect.exclusions import ExclusionError, ExclusionRegister
from openprospect.grid import Grid, Layer
from openprospect.manifest import (ManifestError, build_manifest, validate_manifest,
                                   write_manifest)
from openprospect import synthetic


def test_ledger_missing_state_raises(tmp_path):
    led = Ledger()
    led.add("a", "verified")
    led.add("b")
    with pytest.raises(LedgerError):
        led.assert_complete()
    with pytest.raises(LedgerError):
        write_report(tmp_path / "r.md", "t", led, [])
    assert not (tmp_path / "r.md").exists()
    with pytest.raises(LedgerError):
        led.add("c", "maybe")
    led.add("b", "unknown")
    led.assert_complete()
    assert [m.name for m in ReproLevel] == ["R0", "R1", "R2", "R3", "R4"]


def test_layer_validation():
    with pytest.raises(ValueError):
        Layer("x", np.zeros(3))
    with pytest.raises(ValueError):
        Layer("x", np.zeros((2, 2)), evidence_state="guess")
    with pytest.raises(ValueError):
        Layer("x", np.array([[np.inf, 1.0]]))
    with pytest.raises(ValueError):
        Layer("x", np.zeros((2, 2))).check_grid(Grid(3, 3))


def _good():
    led = Ledger()
    led.add("L", "assumed", "layer")
    led.add("m", "verified")
    return build_manifest({"k": 1}, 3, {"L": np.arange(4.0)}, {"m": 0.5}, led)


def test_manifest_not_written_on_failed_check(tmp_path):
    ok = _good()
    write_manifest(tmp_path / "ok.json", ok)
    assert (tmp_path / "ok.json").exists()
    bad = _good()
    bad["config"]["k"] = 2  # hash no longer matches
    with pytest.raises(ManifestError):
        write_manifest(tmp_path / "bad.json", bad)
    assert not (tmp_path / "bad.json").exists()
    nan = _good()
    nan["metrics"]["m"] = float("nan")
    with pytest.raises(ManifestError):
        validate_manifest(nan)
    nostate = _good()
    nostate["ledger"]["m"]["state"] = None
    with pytest.raises(ManifestError):
        validate_manifest(nostate)


def test_exclusion_register():
    ExclusionRegister().check("anything.tif")  # empty by default
    reg = ExclusionRegister({"Quarantined": "test reason"})
    with pytest.raises(ExclusionError):
        reg.check("data/QUARANTINED_layer.tif")
    with pytest.raises(ExclusionError):
        reg.guarded_load("quarantined.tif", lambda s: pytest.fail("loader ran"))
    assert reg.guarded_load("fine.tif", lambda s: 5) == 5


def test_synthetic_deterministic_and_valid():
    a, b = synthetic.generate(3), synthetic.generate(3)
    assert np.array_equal(a.truth, b.truth) and np.array_equal(a.deposits, b.deposits)
    assert not np.array_equal(a.truth, synthetic.generate(4).truth)
    assert a.deposits.shape == (15, 2) and np.isfinite(a.truth).all()
    # deposits favour high truth cells
    assert a.truth[tuple(a.deposits.T)].mean() > a.truth.mean()


def _digest(d):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


def test_cli_demo_byte_reproducible(tmp_path):
    cli.main(["demo", "--seed", "2", "--out", str(tmp_path / "a")])
    cli.main(["demo", "--seed", "2", "--out", str(tmp_path / "b")])
    da, db = _digest(tmp_path / "a"), _digest(tmp_path / "b")
    assert da == db
    for name in ("manifest.json", "metrics.json", "REPORT.md"):
        assert name in da
    m = json.loads((tmp_path / "a" / "manifest.json").read_text())
    validate_manifest(m)
    assert "synthetic data only" in (tmp_path / "a" / "REPORT.md").read_text()
    cli.main(["demo", "--seed", "3", "--out", str(tmp_path / "c")])
    assert _digest(tmp_path / "c")["manifest.json"] != da["manifest.json"]
