"""The synthetic studies in `examples/` run from start to finish. Both once died partway, on a model added later."""

import importlib
from pathlib import Path

import pytest

SECTION = "21. Examples"


@pytest.mark.parametrize("name", ["model_selection", "identifiability"])
def test_a_synthetic_study_runs_to_its_ranking(name, monkeypatch, capsys):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
  study = importlib.import_module(name)
  monkeypatch.setattr(study, "GRID_COUNT", 3)  # the corners of each box, where a law fails first, and one point between
  study.main()
  assert "solves in" in capsys.readouterr().out
