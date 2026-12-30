"""The traced path solves the configured problem, with every option `simulate` honours.

It took the starting pressure, the step ceiling and the two guards as if they had not been set.
"""

import numpy as np
import pytest

import pyimr
from _validation_support import NHKV, R0, REQ

SECTION = "13. Parameter sweeps"

_TIMES = np.linspace(0.0, 6e-5, 61)
_TIGHT = {"dynamics": "keller-miksis", "rtol": 1e-10, "atol": 1e-12}


def _config(**overrides):
  return pyimr.SimulationConfig(R0, REQ, NHKV, **(_TIGHT | overrides))


def _pressurised(pressure, **overrides):
  return _config(initial=pyimr.InitialState(internal_pressure_pa=pressure), **overrides)


@pytest.mark.parametrize("thermal", [{}, {"bubtherm": 1, "Nt": 9, "thermal": "fd", "rtol": 1e-8, "atol": 1e-10}], ids=["polytropic", "thermal"])
def test_the_starting_pressure_reaches_the_traced_solve(thermal, measured):
  pressure, step = 3e4, 3.0
  config = _pressurised(pressure, **thermal)
  problem, expected = pyimr.prepare(config), pyimr.simulate(_TIMES, config).radius_ratio
  path = "initial.internal_pressure_pa"
  traced = problem.solve_with_sensitivities(_TIMES, [path])
  worst = np.abs(traced.simulation.radius_ratio - expected).max()
  measured("starting pressure, traced against plain", f"max|dR/R0|={worst:.1e}")
  assert worst < 1e-6
  np.testing.assert_allclose(problem.solve_sweep(_TIMES, ["R0"], [[R0]]).radius_ratio[0], expected, atol=1e-6)
  above, below = (pyimr.simulate(_TIMES, _pressurised(pressure + sign * step, **thermal)).radius_ratio for sign in (1.0, -1.0))
  centered = (above - below) / (2.0 * step)
  assert np.abs(traced.radius_ratio[:, 0] - centered).max() < 1e-3 * np.abs(centered).max()


def test_the_step_ceiling_reaches_the_traced_solve():
  """A pulse narrower than the steps is only seen if they are capped."""
  forcing = {"wave_type": 1, "pA": 2e6, "TW": 2e-7, "DT": 3e-5}
  still = pyimr.SimulationConfig(REQ, REQ, NHKV, **(_TIGHT | forcing), max_step_s=5e-8)
  expected = pyimr.simulate(_TIMES, still).radius_ratio
  assert np.ptp(expected) > 1e-3
  sweep = pyimr.prepare(still).solve_sweep(_TIMES, ["material.viscosity_pa_s"], [[NHKV.viscosity_pa_s]])
  np.testing.assert_allclose(sweep.radius_ratio[0], expected, atol=1e-6)
  assert np.all(sweep.steps >= _TIMES[-1] / 5e-8)


@pytest.mark.parametrize("guard", [{"min_radius_ratio": 0.3}, {"max_wall_mach": 0.001}], ids=["floor", "mach"])
def test_a_guard_that_stops_simulate_stops_the_traced_solve(guard):
  config, name = _config(**guard), next(iter(guard))
  with pytest.raises(pyimr.SimulationError, match=name): pyimr.simulate(_TIMES, config)
  problem = pyimr.prepare(config)
  with pytest.raises(pyimr.SimulationError, match=name): problem.solve_with_sensitivities(_TIMES, ["R0"])
  with pytest.raises(pyimr.SimulationError, match=name): problem.solve_sweep(_TIMES, ["R0"], [[R0], [1.01 * R0]])


def test_a_guard_that_does_not_fire_changes_nothing():
  guarded, plain = _config(min_radius_ratio=1e-3, max_wall_mach=50.0), _config()
  one, other = (pyimr.prepare(config).solve_with_sensitivities(_TIMES, ["R0"]) for config in (guarded, plain))
  np.testing.assert_array_equal(one.simulation.radius_ratio, other.simulation.radius_ratio)
  np.testing.assert_allclose(one.radius_ratio, other.radius_ratio, rtol=1e-12)


_WARM = {"bubtherm": 1, "medtherm": 1, "Nt": 9, "Mt": 12, "thermal": "fd", "rtol": 1e-8, "atol": 1e-10}


@pytest.mark.parametrize("path, change", [("T8", 3.0), ("physics.medium_grid_length", 0.5)], ids=["T8", "grid length"])
def test_a_swept_reference_moves_everything_built_from_it(path, change, measured):
  """A set starting temperature was scaled by the unswept T8, and the medium grid kept its unswept length."""
  initial = pyimr.InitialState(bubble_temperature_k=310.0, medium_temperature_k=300.0)

  def config(value):
    if path == "T8": return _config(**_WARM, initial=initial, T8=value)
    return _config(**_WARM, initial=initial, physics=pyimr.PhysicalParameters(medium_grid_length=value))

  base = 298.15 if path == "T8" else pyimr.PhysicalParameters().medium_grid_length
  problem = pyimr.prepare(config(base))
  expected = pyimr.simulate(_TIMES, config(base + change))
  swept = problem.solve_sweep(_TIMES, [path], [[base + change]])
  worst = np.abs(swept.radius_ratio[0] - expected.radius_ratio).max()
  measured(f"sweep over {path}", f"max|dR/R0|={worst:.1e}")
  assert worst < 1e-6
  step = 1e-3 * change
  above, below = (pyimr.simulate(_TIMES, config(base + sign * step)).medium_temperature_k for sign in (1.0, -1.0))
  centered = (np.asarray(above) - np.asarray(below)) / (2.0 * step)
  traced = np.asarray(problem.solve_with_sensitivities(_TIMES, [path]).medium_temperature_k)[..., 0]
  if traced.shape != centered.shape: traced = traced.T
  # with both temperatures set, T8 truly moves nothing, so there is a floor in K per unit as well
  assert np.abs(traced - centered).max() < max(2e-2 * np.abs(centered).max(), 1e-4)
