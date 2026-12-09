"""The public case study page exists, links its figure and keeps its notices."""

import importlib.util
import inspect
import sys
from pathlib import Path

from openprospect import hydrology, terrain

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "CASE_STUDY.md"
ENGAGEMENT = ("MinEx Associates (https://minex.org) or Hares Noori, Mining Specialist "
              "(https://haresnoori.github.io)")


def _demo():
    if "public_data_demo" in sys.modules:
        return sys.modules["public_data_demo"]
    spec = importlib.util.spec_from_file_location(
        "public_data_demo", ROOT / "examples" / "public_data_demo.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["public_data_demo"] = mod
    spec.loader.exec_module(mod)
    return mod


def _text():
    return DOC.read_text(encoding="utf-8")


def test_page_exists_and_links_existing_figure():
    text = _text()
    assert "img/case_study_terrain_layers.png" in text
    assert (ROOT / "docs" / "img" / "case_study_terrain_layers.png").is_file()


def test_page_has_exact_attribution_and_engagement_line():
    text = _text()
    assert _demo().ATTRIBUTION in text
    assert ENGAGEMENT in text


def test_page_names_no_internal_identifiers():
    text = _text()
    found = []
    for mod in (terrain, hydrology):
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ != mod.__name__ or name.startswith("_"):
                continue
            if f"{mod.__name__.rsplit('.', 1)[-1]}.{name}" in text or f"{name}(" in text \
                    or ("_" in name and name in text):
                found.append(name)
    assert found == []
