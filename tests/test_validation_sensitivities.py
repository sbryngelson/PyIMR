"""Unified forward sensitivities against centered differences."""

from dataclasses import replace

import numpy as np
import pytest

import pyimr
from _validation_support import NHKV, R0, REQ

SECTION = "3. Unified forward sensitivities"

_TIMES = np.linspace(0.0, 20e-6, 80)


def _material_offset(config, field, amount):
  return replace(config, material=replace(config.material, **{field: getattr(config.material, field) + amount}))


def _centered_output(times, config, field, step, output):
  ahead = output(pyimr.simulate(times, _material_offset(config, field, step)))
  behind = output(pyimr.simulate(times, _material_offset(config, field, -step)))
  return (ahead - behind) / (2.0 * step)


@pytest.mark.parametrize(("dynamics", "liquid_eos"), pyimr.OPERATORS)
def test_material_tangent_matches_centered_difference(dynamics, liquid_eos, measured):
  config = pyimr.SimulationConfig(R0, REQ, NHKV, dynamics=dynamics, liquid_eos=liquid_eos, rtol=1e-10, atol=1e-12)
  tangent = pyimr.simulate_with_sensitivities(_TIMES, config, ["material.shear_modulus_pa"]).radius_ratio[:, 0]
  difference = _centered_output(_TIMES, config, "shear_modulus_pa", 25.0, lambda result: result.radius_ratio)
  error = float(np.linalg.norm(tangent - difference) / np.linalg.norm(difference))
  measured(f"{pyimr.operator_name(dynamics, liquid_eos)} material tangent", f"rel={error:.2e}")
  assert error < 2e-4


def test_coupled_heat_mass_transfer_output_tangent(measured):
  """Two orders looser than the mechanical tangents above. The cause is time"""
  config = pyimr.SimulationConfig(R0, REQ, NHKV, bubtherm=1, medtherm=1, masstrans=1, vapor=1, Nt=7, Mt=7, rtol=1e-9, atol=1e-11)
  times = np.linspace(0.0, 2e-6, 8)
  sensitivity = pyimr.simulate_with_sensitivities(times, config, ["material.shear_modulus_pa"])
  difference = _centered_output(times, config, "shear_modulus_pa", 0.025, lambda result: result.medium_temperature_k)
  assert sensitivity.medium_temperature_k is not None
  error = float(np.linalg.norm(sensitivity.medium_temperature_k[..., 0] - difference) / np.linalg.norm(difference))
  measured("medium temperature tangent", f"rel={error:.2e}")
  assert error < 2e-3


def test_collapse_shooting_tangent(measured):
  config = pyimr.SimulationConfig(R0, REQ, pyimr.Zener(2500.0, 0.1, 40e-6, 8e-6), dynamics="keller-miksis", collapse=pyimr.CollapseInitialization())
  tangent = pyimr.simulate_with_sensitivities(np.array([0.0, 1e-8]), config, ["material.shear_modulus_pa"]).state[0, -1, 0]
  step = 0.025
  difference = (
    pyimr.prepare(_material_offset(config, "shear_modulus_pa", step)).initial_state[-1]
    - pyimr.prepare(_material_offset(config, "shear_modulus_pa", -step)).initial_state[-1]
  ) / (2.0 * step)
  error = abs(tangent - difference) / abs(difference)
  stats = pyimr.prepare(config).collapse_stats
  assert stats is not None  # collapse=CollapseInitialization() above is what populates it
  residual = abs(stats.maximum_radius_ratio - 1.0)
  measured("initial memory tangent", f"rel={error:.2e}  shooting residual={residual:.2e}")
  assert error < 1e-5
  assert residual < 2e-8



def _initial_offset(config, field, amount):
  return replace(config, initial=replace(config.initial, **{field: getattr(config.initial, field) + amount}))


def test_an_off_equilibrium_start_still_yields_a_tangent(measured):
  """A deliberate start off thermal equilibrium drove the solver through unphysical states (#133).

  0.804203 is saturation at T8=298.15 K, so pairing it with 300 K is out of equilibrium on
  purpose -- the state the solver used to choke on, now stated explicitly rather than inherited.
  """
  config = pyimr.SimulationConfig(
    R0, REQ, NHKV, bubtherm=1, masstrans=1, vapor=1, Nt=15, rtol=1e-9, atol=1e-11,
    initial=pyimr.InitialState(bubble_temperature_k=300.0, vapor_mass_fraction=0.804203),
  )
  times = np.linspace(0.0, 2e-7, 6)
  tangent = pyimr.simulate_with_sensitivities(times, config, ["material.shear_modulus_pa"]).radius_ratio[:, 0]
  assert np.all(np.isfinite(tangent))
  difference = _centered_output(times, config, "shear_modulus_pa", 25.0, lambda result: result.radius_ratio)
  error = float(np.linalg.norm(tangent - difference) / np.linalg.norm(difference))
  measured("off-equilibrium start tangent", f"rel={error:.2e}")
  assert error < 1e-4


@pytest.mark.parametrize("quadrature", ["gauss", "trapezoid"])
@pytest.mark.parametrize(("build", "knob"), [(pyimr.Giesekus, "mobility"), (pyimr.LinearPTT, "extensibility")], ids=["giesekus", "linear-ptt"])
def test_distributed_memory_sensitivities_match_centered_differences(build, knob, quadrature, measured):
  """Radius and stress, both: these crashed forming the stress, after the solve had succeeded."""
  times = np.linspace(0.0, 40e-6, 40)

  def configured(value):
    material = build(0.1, 80e-6, 16e-6, value, points=12, quadrature=quadrature)
    return pyimr.SimulationConfig(R0=225e-6, Req=37.5e-6, material=material, dynamics="keller-miksis", rtol=1e-10, atol=1e-12)

  traced = pyimr.simulate_with_sensitivities(times, configured(0.2), [f"material.{knob}"])
  forward = pyimr.simulate(times, configured(0.2))
  step = 1e-4
  above, below = (pyimr.simulate(times, configured(0.2 + sign * step)) for sign in (1.0, -1.0))
  for field in ("radius_ratio", "stress_integral_pa"):
    assert np.allclose(getattr(traced.simulation, field), getattr(forward, field), rtol=1e-6)
    centered = (np.asarray(getattr(above, field)) - np.asarray(getattr(below, field))) / (2.0 * step)
    error = np.abs(getattr(traced, field)[:, 0] - centered).max() / np.abs(centered).max()
    measured(f"{build.__name__} {quadrature} d{field}/d{knob}", f"{error:.2e}")
    assert error < 1e-4


@pytest.mark.parametrize("samples", [31, 32])
def test_composed_material_stress_is_formed_one_time_at_a_time(samples):
  """The elastic quadrature has 32 nodes: any other number of times raised, and 32 were mixed with them."""
  material = pyimr.InstantaneousMaterial(elastic=pyimr.NeoHookean(2500.0), viscous=pyimr.Newtonian(0.1))
  config = pyimr.SimulationConfig(R0=R0, Req=REQ, material=material, dynamics="keller-miksis", rtol=1e-9, atol=1e-11)
  times, step = np.linspace(0.0, 60e-6, samples), 1e-10
  problem = pyimr.prepare(config)
  stress = pyimr.simulate(times, config).stress_integral_pa
  traced = problem.solve_with_sensitivities(times, ["R0"])
  np.testing.assert_allclose(problem.solve_sweep(times, ["R0"], [[R0]]).stress_integral_pa[0], stress, rtol=1e-6, atol=1e-3)
  above, below = (pyimr.simulate(times, replace(config, R0=R0 + sign * step)).stress_integral_pa for sign in (1.0, -1.0))
  centered = (above - below) / (2.0 * step)
  assert np.abs(traced.stress_integral_pa[:, 0] - centered).max() < 1e-4 * np.abs(centered).max()


def test_a_bubble_with_no_stress_can_be_differentiated():
  """Its stress is a bare zero, which could not be stacked beside the histories."""
  config = pyimr.SimulationConfig(R0=R0, Req=REQ, material=pyimr.NoStress(), dynamics="keller-miksis", rtol=1e-9, atol=1e-11)
  times, step = np.linspace(0.0, 60e-6, 41), 1e-10
  traced = pyimr.prepare(config).solve_with_sensitivities(times, ["R0"])
  above, below = (pyimr.simulate(times, replace(config, R0=R0 + sign * step)).radius_m for sign in (1.0, -1.0))
  centered = (above - below) / (2.0 * step)
  assert np.abs(traced.radius_m[:, 0] - centered).max() < 1e-3 * np.abs(centered).max()
  assert not np.any(traced.stress_integral_pa)
