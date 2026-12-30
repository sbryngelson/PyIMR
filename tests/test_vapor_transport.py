"""Vapour transport in the gas, checked against air-mass conservation and a model that shares no transport code."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

import _gas_model
import pyimr
from _validation_support import NHKV, R0, REQ, deviation, median_deviation, oldroyd_b, reference, reference_times, zener

SECTION = "21. Vapour transport"

_COUPLED = dict(bubtherm=1, medtherm=1, masstrans=1, vapor=1, Nt=25, Mt=25, thermal="fd")
_IMRV2_SZERO = -0.1600469117114953


def _air_drift(end_s=60e-6, **options):
  """`|m/m0 - 1|` of the air, over time. None crosses the wall, so it must be zero."""
  config = pyimr.SimulationConfig(R0, REQ, NHKV, dynamics="keller-miksis", bubtherm=1, masstrans=1, vapor=1, **options)
  problem = pyimr.prepare(config)
  result, p, y = problem.solve(np.linspace(0.0, end_s, 301)), problem.parameters, np.asarray(problem.bubble_grid)
  vapor, temperature = result.vapor_mass_fraction, result.bubble_temperature_k
  assert vapor is not None and temperature is not None and result.internal_pressure_pa is not None
  density = (1.0 - vapor) / ((vapor * p["Rv_star"] + (1.0 - vapor) * p["Rg_star"]) * temperature)
  # even about the centre, so the spline is not one-sided there
  spline = make_interp_spline(np.concatenate((-y[:0:-1], y)), np.concatenate((density[:, :0:-1], density), axis=1), k=5, axis=1)
  nodes, weights = np.polynomial.legendre.leggauss(400)
  shell = 0.5 * (nodes + 1.0)
  mass = result.internal_pressure_pa * result.radius_ratio**3 * ((spline(shell) * shell**2) @ weights)
  return np.abs(mass / mass[0] - 1.0)


_REFERENCES = {
  "ref_masstrans.csv": (NHKV, dict(medtherm=0)),
  "ref_masstrans_medtherm.csv": (NHKV, {}),
  "ref_coupled_nhkv.csv": (NHKV, {}),
  "ref_coupled_oldb.csv": (oldroyd_b(), {}),
  "ref_collapse_zener.csv": (zener(), dict(initial=pyimr.InitialState(stress_state=(_IMRV2_SZERO,)))),
}


def _reference_config(name):
  material, options = _REFERENCES[name]
  return pyimr.SimulationConfig(R0, REQ, material, **{**_COUPLED, **options})


@pytest.mark.parametrize("name", _REFERENCES)
def test_the_divergence_from_imrv2_is_its_errors_alone(name, measured):
  """Put the errors back and IMRv2's trajectory returns, on all five of its mass-transfer files.

  The cold wall leaves 3e-4: IMRv2's inverse of the Kirchhoff transform (#75), which the model does not copy.
  """
  config, upstream = _reference_config(name), reference(name)
  recovered = _gas_model.radius(reference_times(), config, pressure_error=True, gradient_error=True)
  moved = deviation(upstream, pyimr.simulate(reference_times(), config).radius_ratio)
  measured(f"{name}", f"errors restored={deviation(upstream, recovered):.2e} (median {median_deviation(upstream, recovered):.1e})  corrected={moved:.2e}")
  assert deviation(upstream, recovered) < 4e-4
  assert moved < 5e-2


def test_the_collapse_start_differs_from_imrv2_by_its_own_stress(measured):
  """With PyIMR's precursor stress instead of IMRv2's the recovery is ten times worse (docs/upstream.md)."""
  config = replace(_reference_config("ref_collapse_zener.csv"), initial=pyimr.InitialState(), collapse=pyimr.CollapseInitialization())
  recovered = _gas_model.radius(reference_times(), config, pressure_error=True, gradient_error=True)
  worst = deviation(reference("ref_collapse_zener.csv"), recovered)
  measured("ref_collapse_zener.csv, own precursor", f"errors restored={worst:.2e}")
  assert 1e-3 < worst < 2e-3


def test_the_pressure_term_accounts_for_most_of_it(measured):
  """At the wall `P = rho R T`, so the temperature cancels out of the vapour's share of `dP/dt`."""
  config = _reference_config("ref_masstrans_medtherm.csv")
  both, gradient = (_gas_model.radius(reference_times(), config, pressure_error=wrong, gradient_error=True) for wrong in (True, False))
  corrected = pyimr.simulate(reference_times(), config).radius_ratio
  measured("masstrans+medtherm", f"pressure term={deviation(both, gradient):.2e}  the rest={deviation(gradient, corrected):.2e}")
  assert deviation(both, gradient) > 2e-2
  assert deviation(gradient, corrected) < 1e-3


@pytest.mark.parametrize("backend", ("spectral", "fd"))
def test_a_warm_wall_does_not_make_air(backend, measured):
  """With the stray `1/T_wall` the bubble ended with a third more air than it started with, on any grid."""
  drift = _air_drift(medtherm=1, Nt=25 if backend == "spectral" else 100, Mt=25 if backend == "spectral" else 50, thermal=backend)
  measured(f"air mass, warm wall, {backend}", f"at the end={drift[-1]:.2e}  worst={drift.max():.2e}")
  assert drift[-1] < 3e-2
