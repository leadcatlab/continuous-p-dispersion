"""Smoke test: the package installs and imports from src/."""

from importlib.metadata import version
from pathlib import Path

import tsgo


def test_imports_from_src():
    assert Path(tsgo.__file__).parent.parent.name == 'src'


def test_version_is_v3():
    assert version('tsgo').startswith('3.')
