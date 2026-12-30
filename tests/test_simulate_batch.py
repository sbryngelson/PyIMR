"""Solving several configurations through one compiled program.

The promise is that a member's answer is the one `simulate` gives it alone -- including when
that answer is a failure -- so every test here compares against `simulate` rather than against
a stored number.
"""

import numpy as np
import pytest

import pyimr
from pyimr import SimulationError, SimulationResult
from _validation_support import R0, REQ

SECTION = "13. Parameter sweeps"

_TIMES = np.linspace(0.0, 4e-5, 40)
_TIGHT = {"dynamics": "keller-miksis", "rtol": 1e-8, "atol": 1e-10}


def _config(material, *, equilibrium=REQ, **overrides):
  return pyimr.SimulationConfig(R0, equilibrium, material, **(_TIGHT | overrides))


def _zener(modulus): return pyimr.QuadraticZener(modulus, 0.05, 2e-6, 0.0, 1.0)


def _carreau(index):
  return pyimr.InstantaneousMaterial(elastic=pyimr.NeoHookean(2e3), viscous=pyimr.CarreauYasuda(0.05, 0.0, 2e-6, 2.0, index))


def _alone(config):
  try: return pyimr.simulate(_TIMES, config)
  except SimulationError as error: return error


def _batched_widths(monkeypatch):
  """How many members each call to the compiled batch carried."""
  from pyimr import _solver

  widths, original = [], _solver._integrate_batch

  def spy(rhs, times, initials, **options):
    widths.append(len(initials))
    return original(rhs, times, initials, **options)

  monkeypatch.setattr(_solver, "_integrate_batch", spy)
  return widths


@pytest.mark.parametrize("configs", [
  [_config(_zener(g)) for g in (1e3, 2e3, 4e3)],
  [_config(_carreau(n)) for n in (0.4, 0.6, 0.9)],
  # the equilibrium radius is a fitted axis too, and it is not a material number at all
  [_config(_zener(2e3), equilibrium=REQ * scale) for scale in (0.95, 1.0, 1.05)],
], ids=["closed form", "quadrature law", "equilibrium radius"])
def test_each_member_is_the_solve_it_would_have_been_alone(configs, monkeypatch, measured):
  widths = _batched_widths(monkeypatch)
  results = pyimr.simulate_batch(_TIMES, configs)
  assert widths == [len(configs)], "one program, all members in it"
  worst = 0.0
  for config, result in zip(configs, results, strict=True):
    alone = pyimr.simulate(_TIMES, config)
    assert isinstance(result, SimulationResult)
    assert result.config is config
    assert result.stats.success and result.stats.nfev > 0
    worst = max(worst, float(np.abs(result.radius_ratio - alone.radius_ratio).max()))
    np.testing.assert_allclose(result.stress_integral_pa, alone.stress_integral_pa, rtol=1e-5, atol=1e-3)
  measured("batched vs individual solves", f"max|dR/R0|={worst:.1e}")
  assert worst < 1e-8


def test_a_failed_member_leaves_the_others_alone(monkeypatch):
  """Out of steps in the middle of the batch: the neighbours must not notice."""
  configs = [_config(_zener(g), max_steps=600) for g in (2e3, 1e9, 4e3)]
  widths = _batched_widths(monkeypatch)
  results = pyimr.simulate_batch(_TIMES, configs)
  assert widths == [3]
  expected = [_alone(config) for config in configs]
  assert [type(item) for item in expected] == [SimulationResult, SimulationError, SimulationResult], "the premise"
  assert [type(item) for item in results] == [type(item) for item in expected]
  for result, alone in zip(results, expected, strict=True):
    if isinstance(result, SimulationResult) and isinstance(alone, SimulationResult):
      np.testing.assert_allclose(result.radius_ratio, alone.radius_ratio, atol=1e-8)


def test_a_member_out_of_steps_gets_the_second_solver_a_single_solve_would():
  """At 350 steps the soft gel finishes on the first solver and the stiff one only on the second."""
  configs = [_config(_zener(g), max_steps=350) for g in (1e2, 4e3)]
  results = pyimr.simulate_batch(_TIMES, configs)
  alone = [pyimr.simulate(_TIMES, config) for config in configs]
  assert ["tsit5" in item.stats.backend for item in alone] == [True, False], "the premise"
  for result, single in zip(results, alone, strict=True):
    assert isinstance(result, SimulationResult)
    assert result.stats.backend == f"{single.stats.backend}-batch"
    np.testing.assert_allclose(result.radius_ratio, single.radius_ratio, atol=1e-8)


def test_a_stalled_member_is_named_and_leaves_the_others_alone():
  """The thinnest gel reaches the wall singularity (#270); its neighbours integrate through."""
  radius = 2087e-6
  times = np.linspace(0.0, 3.2 * radius * np.sqrt(1064.0 / 101325.0), 60)
  configs = [pyimr.SimulationConfig(radius, radius / 10.77, pyimr.QuadraticZener(2e3, viscosity, 2e-7, 0.0, 1.0), **_TIGHT)
             for viscosity in (1.0, 0.05, 5.0)]
  before, stalled, after = pyimr.simulate_batch(times, configs)
  with pytest.raises(SimulationError, match="equation is singular") as caught: pyimr.simulate(times, configs[1])
  assert isinstance(stalled, SimulationError)
  assert str(stalled) == str(caught.value), "the reason a single solve gives, not the batch's own wording"
  assert stalled.stats is not None and stalled.stats.backend == "jax-tsit5-batch", "no second solver for a singularity"
  assert stalled.stats.nfev < 2000, "stopped where it stalled, not at the end of its budget"
  for result, config in ((before, configs[0]), (after, configs[2])):
    assert isinstance(result, SimulationResult)
    np.testing.assert_allclose(result.radius_ratio, pyimr.simulate(times, config).radius_ratio, atol=1e-8)


@pytest.mark.parametrize(("guard", "limit", "moduli", "start"), [
  ("min_radius_ratio", 0.015, (4e3, 2e3), {}),
  # pushed outward, or the largest radius is the one it starts from
  ("max_radius_ratio", 1.8, (1e2, 2e3), {"initial": pyimr.InitialState(wall_velocity_m_s=20.0)}),
])
def test_a_guard_stops_only_the_member_it_is_about(guard, limit, moduli, start):
  """One guard stops the solve and the other rejects what it returns; both must stay per member."""
  configs = [_config(_zener(g), **start, **{guard: limit}) for g in moduli]
  kinds = [type(item) for item in pyimr.simulate_batch(_TIMES, configs)]
  assert kinds == [type(_alone(config)) for config in configs] == [SimulationError, SimulationResult]


def test_unlike_members_are_solved_and_returned_in_order(monkeypatch):
  configs = [_config(_zener(1e3)), _config(_carreau(0.5)), _config(_zener(2e3)), _config(pyimr.NeoHookeanKelvinVoigt(2e3, 0.05))]
  widths = _batched_widths(monkeypatch)
  results = pyimr.simulate_batch(_TIMES, configs)
  assert widths == [2], "only the two that share a program are batched"
  for config, result in zip(configs, results, strict=True):
    assert isinstance(result, SimulationResult)
    np.testing.assert_allclose(result.radius_ratio, pyimr.simulate(_TIMES, config).radius_ratio, atol=1e-8)


@pytest.mark.parametrize("configs", [
  [_config(_zener(g), bubtherm=1, thermal="spectral", Nt=7) for g in (1e3, 2e3)],
  [_config(_zener(g), bubtherm=1, thermal="fd", Nt=12) for g in (1e3, 2e3)],
  [_config(pyimr.Giesekus(0.05, 2e-6, 2e-7, m)) for m in (0.1, 0.2)],
  [_config(pyimr.InstantaneousMaterial(elastic=pyimr.Ogden((2e3,), (a,)))) for a in (1.5, 2.0)],
], ids=["spectral", "finite difference", "distributed", "ogden"])
def test_members_that_batching_would_slow_or_cannot_carry_go_one_at_a_time(configs, monkeypatch):
  widths = _batched_widths(monkeypatch)
  solved = []
  monkeypatch.setattr(pyimr.PreparedProblem, "solve", lambda self, tv: solved.append(self.config))
  pyimr.simulate_batch(_TIMES, configs)
  assert widths == []
  assert solved == configs


def test_no_members_is_no_work():
  assert pyimr.simulate_batch(_TIMES, []) == []
