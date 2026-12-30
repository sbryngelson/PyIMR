"""The heat the medium gains must be the work its own stress takes in."""

import numpy as np
import pytest

import pyimr
from pyimr._integrate import shares_one_program
from pyimr._thermal import _dissipation
from _validation_support import R0, REQ

# collapsing and rebounding, away from the reference radius: both heating terms are active
STATES = ((0.4, -8.0), (0.4, 8.0), (0.7, 2.0))


def _prepared(material, mt=9):
  return pyimr.prepare(pyimr.SimulationConfig(R0, REQ, material, bubtherm=1, medtherm=1, Nt=5, Mt=mt))


def _heating(material, problem, radius, velocity):
  grid = problem.medium
  return _dissipation(material, problem.parameters, radius, velocity, grid.yT, grid.yT2, grid.yT3, grid.iyT3, grid.iyT4, grid.iyT6)


_ONE_PROGRAM = [
  (pyimr.InstantaneousMaterial(pyimr.NeoHookean(20000.0), pyimr.Newtonian(0.5)),
   pyimr.InstantaneousMaterial(pyimr.NeoHookean(2500.0), pyimr.Newtonian(0.1))),
  (pyimr.InstantaneousMaterial(pyimr.Gent(9000.0, 900.0), pyimr.CarreauYasuda(0.9, 0.1, 2e-6, 1.5, 0.8)),
   pyimr.InstantaneousMaterial(pyimr.Gent(2500.0, 250.0), pyimr.CarreauYasuda(0.5, 0.02, 2e-5, 2.0, 0.45))),
]


@pytest.mark.parametrize("first,second", _ONE_PROGRAM, ids=["neo-Hookean", "Gent and Carreau"])
def test_a_shared_program_heats_with_the_material_it_is_given(first, second):
  """One compiled program serves every material of these types, so the first one solved must leave no number in it."""
  assert shares_one_program(first) and shares_one_program(second)
  problem = _prepared(second)
  for radius, velocity in STATES:
    np.testing.assert_allclose(_heating(first, problem, radius, velocity), _heating(second, problem, radius, velocity), rtol=1e-14)
