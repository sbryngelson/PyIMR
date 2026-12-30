"""A solve that cannot advance says so, and says why (#270).

The first-order compressible forms divide by a wall inertia that vanishes as a rebounding
wall nears the sound speed. The trajectory reaches that point in finite time and does not
continue past it, so the step size falls below the spacing of floats and the budget is
spent on steps that go nowhere.
"""

import dataclasses

import numpy as np
import pytest

import pyimr
from pyimr import SimulationError
from pyimr._rhs import _rhs, _rhs_args
from pyimr.diagnose import diagnose

SECTION = "19. Failure diagnosis"

_MATERIAL = pyimr.QuadraticZener(2.0e3, 0.05, 2.0e-7, 0.0, 1.0)


def _case(radius_um=2087, stretch=10.77, dynamics="keller-miksis", liquid_eos=None, **overrides):
  options = {"material": _MATERIAL, "rtol": 1e-8, "atol": 1e-10} | overrides
  config = pyimr.SimulationConfig(radius_um * 1e-6, radius_um * 1e-6 / stretch, dynamics=dynamics, liquid_eos=liquid_eos, **options)
  return np.linspace(0.0, 3.5 * 0.9147 * config.R0 * np.sqrt(1064.0 / 101325.0), 151), config


@pytest.mark.parametrize("radius_um, stretch", [(2087, 10.77), (2685, 13.41)])
def test_the_singularity_is_reported_promptly_and_by_name(radius_um, stretch, measured):
  with pytest.raises(SimulationError, match="keller-miksis equation is singular") as caught:
    pyimr.simulate(*_case(radius_um, stretch))
  message, stats = str(caught.value), caught.value.stats
  assert stats is not None
  measured(f"sonic stall {radius_um} um", f"{stats.nfev} steps of a 1,000,000 budget")
  assert "R/R0 = 0.00" in message and "maximum number of solver steps" not in message
  assert stats.nfev < 2000
  # a second solver meets the same singularity, so it is not tried
  assert stats.backend == "jax-tsit5"


@pytest.mark.parametrize("dynamics, mach", [("keller-enthalpy", 1.0), ("herring", 0.5)])
def test_the_singular_wall_speed_belongs_to_the_form(dynamics, mach):
  with pytest.raises(SimulationError, match=f"{dynamics}/tait equation is singular") as caught:
    pyimr.simulate(*_case(dynamics=dynamics, liquid_eos="tait"))
  assert f"Rdot/c = {mach:.4f}" in str(caught.value)


def test_a_form_the_message_recommends_integrates_the_same_bubble():
  with pytest.raises(SimulationError, match="gilmore"):
    pyimr.simulate(*_case())
  assert pyimr.simulate(*_case(dynamics="gilmore", liquid_eos="tait")).stats.success


def test_a_viscous_wall_may_pass_the_sound_speed():
  """A solvent viscosity adds `4/(Re c)` to the inertia, so `Rdot = c` is not singular there."""
  times, config = _case(277, 7.09, material=pyimr.NeoHookeanKelvinVoigt(2.0e3, 0.5))
  problem = pyimr.prepare(config)
  start = np.array([0.004, 1.3 * problem.parameters["Cstar"]])
  assert _rhs(0.0, start, *_rhs_args(problem, problem.parameters, medium=None), inertia_only=True) > 0.3
  assert problem.solve_from(start, times).stats.success


def test_a_stall_away_from_the_singularity_is_not_blamed_on_it():
  """Gent locks up: the elastic stress diverges while the wall inertia stays finite."""
  times, config = _case(277, 7.09, material=pyimr.InstantaneousMaterial(elastic=pyimr.Gent(2500.0, 200.0)))
  with pytest.raises(SimulationError) as caught:
    pyimr.simulate(times, dataclasses.replace(config, max_steps=50_000))
  assert "singular" not in str(caught.value)


def test_a_loose_tolerance_that_chatters_across_the_singularity_is_named_too():
  """Steps too coarse to stall land on either side of the singularity and spend the budget there."""
  with pytest.raises(SimulationError, match="keller-miksis equation is singular") as caught:
    pyimr.simulate(*_case(2685, 13.41, rtol=1e-5, atol=1e-7, max_steps=20_000))
  assert caught.value.stats is not None and caught.value.stats.backend == "jax-tsit5"


def test_a_short_budget_is_still_a_budget_failure():
  times, config = _case(277, 7.09, max_steps=50)
  with pytest.raises(SimulationError, match="maximum number of solver steps"):
    pyimr.simulate(times, config)


def test_diagnose_names_the_singularity_from_one_solve(monkeypatch):
  import pyimr.diagnose as module

  calls = []
  monkeypatch.setattr(module, "simulate", lambda *a: calls.append(a) or pyimr.simulate(*a))
  times, config = _case()
  found = diagnose(config, times)
  assert found.outcome == "singular", found.summary
  assert "keller-miksis" in found.summary
  assert len(calls) == 1


def test_a_batch_reports_the_stalled_member_and_keeps_the_rest():
  times, config = _case(max_steps=20_000)
  problem = pyimr.prepare(config)
  healthy = problem.initial_state * np.array([0.3, 1.0, 1.0])
  states, ok = problem.solve_ensemble(np.stack([problem.initial_state, healthy]), times, drop_failures=True)
  assert ok.tolist() == [False, True] and np.isfinite(states).all()


@pytest.mark.parametrize("solve", [
  lambda problem, times: problem.solve_with_sensitivities(times, ["material.viscosity_pa_s"]),
  lambda problem, times: problem.solve_sweep(times, ["material.viscosity_pa_s"], [[0.05]]),
  lambda problem, times: problem.state_tangents(times),
])
def test_the_differentiated_and_batched_solves_stop_early_too(solve):
  """The budget is far beyond what a test could wait for, so finishing at all is the assertion."""
  times, config = _case(max_steps=2_000_000_000)
  with pytest.raises(RuntimeError, match="cannot advance"):
    solve(pyimr.prepare(config), times)
