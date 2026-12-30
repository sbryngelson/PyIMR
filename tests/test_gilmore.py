"""Gilmore's equation, which IMRv2 integrates without `(1 - Rdot/C)` on the enthalpy rate."""

import numpy as np
import pytest

import _si_solver
import pyimr
from pyimr._rhs import _rhs, _rhs_args
from _validation_support import NHKV, R0, REQ, T0, deviation, reference, reference_times, zener

SECTION = "20. Gilmore"

_ZENER = dict(relaxation=2 * T0, retardation=0.4 * T0)
_MEDIA = {"Kelvin-Voigt": (NHKV, {}, "ref_radial4.csv"), "Zener": (zener(), _ZENER, "ref_radial4_zener.csv")}


def _solve(material, liquid_eos="tait", times=None):
  config = pyimr.SimulationConfig(R0, REQ, material, dynamics="gilmore", liquid_eos=liquid_eos, rtol=1e-11, atol=1e-13)
  return pyimr.simulate(reference_times() if times is None else times, config).radius_ratio


@pytest.mark.parametrize("medium", _MEDIA)
@pytest.mark.parametrize("liquid_eos", ("tait", "nasg"))
def test_gilmore_is_the_published_equation(medium, liquid_eos, measured):
  material, memory, _ = _MEDIA[medium]
  independent = _si_solver.gilmore(reference_times(), R0, REQ, 2500.0, 0.1, liquid=getattr(_si_solver, liquid_eos), **memory)
  worst = deviation(independent, _solve(material, liquid_eos))
  measured(f"gilmore/{liquid_eos} {medium} vs SI solver", f"max|dR|={worst:.2e}")
  assert worst < 1e-6


@pytest.mark.parametrize("medium", _MEDIA)
def test_the_divergence_from_imrv2_is_that_factor_alone(medium, measured):
  """Leave the factor out and the old trajectory comes back, so nothing else separates the two.

  `ref_radial4_zener.csv` is an earlier PyIMR solve rather than IMRv2's own (#174); it had the same omission.
  """
  material, memory, name = _MEDIA[medium]
  omitted = _si_solver.gilmore(reference_times(), R0, REQ, 2500.0, 0.1, rate_factor=False, **memory)
  recovered, moved = deviation(reference(name), omitted), deviation(reference(name), _solve(material))
  measured(f"gilmore/tait {medium} vs {name}", f"factor omitted={recovered:.2e}  published={moved:.2e}")
  assert recovered < 1e-4
  assert 1e-2 < moved < 1e-1


@pytest.mark.parametrize("liquid_eos", pyimr.LIQUID_EOS)
def test_the_wall_obeys_the_kirkwood_bethe_hypothesis(liquid_eos):
  """`(d/dt + (c + u) d/dr) [r (h + u^2/2)] = 0` at the wall, with the gradients from mass and momentum.

  The three equations of state share the branch, so this covers Mie-Gruneisen, which the SI solver does not.
  """
  config = pyimr.SimulationConfig(R0, REQ, NHKV, dynamics="gilmore", liquid_eos=liquid_eos)
  problem = pyimr.prepare(config)
  p = problem.parameters
  args = _rhs_args(problem, p, medium=None)

  def liquid(R, U):
    """The wall enthalpy and sound speed, from the shipped closures at a wall pressure formed here."""
    from pyimr._stress import _stress
    from pyimr._thermal import _mie_gruneisen

    P = p["Pb"] * R ** (-3.0 * p["kappa"]) - p["iWe"] / R + _stress(NHKV, p, R, U, None)[0]
    if liquid_eos == "mie-gruneisen": return _mie_gruneisen(P, p["Cstar"], p["hugoniot_slope"], p["nog"], p["mie_reference"])[1::-1]
    scale = p["Uc"] ** 2
    _, h, c = getattr(_si_solver, liquid_eos)(P * p["P8"])
    return h / scale, c / p["Uc"]

  for R, U in ((0.3, -20.0), (0.1, -90.0), (0.1, 60.0)):
    acceleration = _rhs(0.0, np.array([R, U]), *args)[1]
    step = 1e-6
    ahead, behind = (liquid(R + s * U, U + s * acceleration)[0] for s in (step, -step))
    enthalpy, sound = liquid(R, U)
    rate, total = (ahead - behind) / (2.0 * step), enthalpy + U**2 / 2.0
    enthalpy_slope, velocity_slope = -acceleration, -2.0 * U / R - rate / sound**2
    material_rate = U * total + R * (rate + U * acceleration)
    outward = sound * (total + R * (enthalpy_slope + U * velocity_slope))
    assert abs(material_rate + outward) < 1e-6 * (abs(material_rate) + abs(outward))


def _rates(config, state, **options):
  problem = pyimr.prepare(config)
  return _rhs(0.0, np.array(state), *_rhs_args(problem, problem.parameters, medium=None), **options)


def test_it_leaves_the_incompressible_limit_at_first_order_and_keller_at_second():
  base = pyimr.PhysicalParameters()

  def acceleration(dynamics, speed):
    stiffness = base.medium_density_kg_m3 * speed**2 / base.tait_exponent - base.far_field_pressure_pa
    physics = pyimr.PhysicalParameters(sound_speed_m_s=speed, tait_pressure_pa=stiffness)
    liquid_eos = None if dynamics == "rayleigh-plesset" else "tait"
    return _rates(pyimr.SimulationConfig(R0, REQ, NHKV, dynamics=dynamics, liquid_eos=liquid_eos, physics=physics), [0.2, 8.0])[1]

  for reference_dynamics, order in (("rayleigh-plesset", 1.0), ("keller-enthalpy", 2.0)):
    coarse, fine = (abs(acceleration("gilmore", c) - acceleration(reference_dynamics, c)) for c in (6e3, 2.4e4))
    assert abs(np.log(coarse / fine) / np.log(4.0) - order) < 0.05


@pytest.mark.parametrize("material", (NHKV, pyimr.NoStress()), ids=("viscous", "inviscid"))
def test_the_inertia_vanishes_at_the_local_sound_speed(material):
  """The factor multiplies the viscous share too, so viscosity does not carry a wall past `C` as it does under Keller."""
  config = pyimr.SimulationConfig(R0, REQ, material, dynamics="gilmore", liquid_eos="tait")
  parameters = pyimr.prepare(config).parameters
  radius, velocity = 0.05, 1.2 * parameters["Cstar"]
  from pyimr._stress import _stress

  pressure = parameters["Pb"] * radius ** (-3.0 * parameters["kappa"]) - parameters["iWe"] / radius
  pressure += _stress(material, parameters, radius, velocity, None)[0]
  sound = _si_solver.tait(pressure * parameters["P8"])[2] / parameters["Uc"]
  inertia = float(_rates(config, [radius, velocity], inertia_only=True))
  assert abs(inertia - (1.0 - velocity / sound)) < 1e-6


def test_a_wall_past_the_sound_speed_is_reported_as_singular():
  problem = pyimr.prepare(pyimr.SimulationConfig(R0, REQ, NHKV, dynamics="gilmore", liquid_eos="tait"))
  start = np.array([0.05, 1.3 * problem.parameters["Cstar"]])
  with pytest.raises(pyimr.SimulationError, match="the gilmore/tait equation is singular") as caught:
    problem.solve_from(start, reference_times())
  assert "dynamics='gilmore'" not in str(caught.value)
