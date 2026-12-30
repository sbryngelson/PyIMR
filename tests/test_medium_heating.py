"""The heat the medium gains must be the work its own stress takes in."""

import numpy as np
import pytest

import pyimr
from pyimr._integrate import shares_one_program
from pyimr._stress import _stress
from pyimr._thermal import _dissipation
from _validation_support import R0, REQ

# collapsing and rebounding, away from the reference radius: both heating terms are active
STATES = ((0.4, -8.0), (0.4, 8.0), (0.7, 2.0))


def _prepared(material):
  return pyimr.prepare(pyimr.SimulationConfig(R0, REQ, material, bubtherm=1, medtherm=1, Nt=5, Mt=9))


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


_KV = (2500.0, 0.1)
_FAST = (*_KV, 1e-9)  # a memory this short sits at its quasi-steady value, which is what the closed forms heat with
_WORK = {
  "neo-Hookean Kelvin-Voigt": pyimr.NeoHookeanKelvinVoigt(*_KV),
  "quadratic Kelvin-Voigt": pyimr.QuadraticKelvinVoigt(*_KV, stiffening=0.4),
  "Zener": pyimr.Zener(*_FAST),
  "quadratic Zener": pyimr.QuadraticZener(*_FAST, stiffening=0.4),
  "cubic Zener": pyimr.CubicZener(*_FAST, stiffening=0.4, cubic=0.05),
  "two-mode Zener": pyimr.TwoModeQuadraticZener(*_FAST, stiffening=0.4, second_relaxation_time_s=2e-9, second_share=0.3),
  "Carreau Zener": pyimr.CarreauZener(*_FAST, stiffening=0.4, thinning_time_s=1e-6, power_index=0.5),
  "relaxing Gent": pyimr.RelaxingMaterial(pyimr.Gent(2500.0, 250.0), *_FAST[1:]),
  "instantaneous": pyimr.InstantaneousMaterial(pyimr.Gent(2500.0, 250.0), pyimr.Newtonian(0.1)),
}


def _quasi_steady_stress(material, problem, radius, velocity):
  """The stress integral with the memory at rest, `dZ/dt = 0`. Every memory here is linear in its state."""
  def at(memory): return _stress(material, problem.parameters, radius, velocity, memory, problem.instantaneous_material, False)
  count = problem.layout.stress.stop - problem.layout.stress.start
  if count == 0: return at(None)[0]
  drift = np.asarray(at(np.zeros(count))[2])
  response = np.stack([np.asarray(at(unit)[2]) - drift for unit in np.eye(count)], axis=1)
  return at(np.linalg.solve(response, -drift))[0]


@pytest.mark.parametrize("name", _WORK)
def test_the_heat_is_the_work_of_the_stress(name):
  """`int tau:grad(u) dV` over the liquid is `-4 pi R^2 Rdot S`, so the heating has to integrate to it."""
  material = _WORK[name]
  problem = _prepared(material)
  p = problem.parameters
  node, weight = np.polynomial.legendre.leggauss(80)
  distance = 2.0 / (node + 1.0)  # r/R, from the wall to infinity
  measure = weight * distance**2 * 2.0 / (node + 1.0) ** 2
  y = np.append(distance, np.inf)  # the heating treats its last node as the far field
  for radius, velocity in STATES:
    heating = _dissipation(material, p, radius, velocity, y, y**2, y**3, y**-3, y**-4, y**-6)[:-1] / p["Br"]
    work = -(radius**2) * velocity * _quasi_steady_stress(material, problem, radius, velocity)
    assert radius**3 * np.dot(measure, heating) == pytest.approx(work, rel=1e-6)
