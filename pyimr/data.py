"""Trace-side estimators ported from IMR-vanilla."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from ._config import C8, KAPPA, P8, RHO, SURF
from ._thermal import pvsat
from .resolution import _at, _deviation, _solve

__all__ = ["collapse_features", "equilibrium_radius", "natural_frequency", "resolution_convergence", "saturated_vapor_pressure"]

def _trace(time_s, radius_m):
  time = np.asarray(time_s, dtype=float)
  radius = np.asarray(radius_m, dtype=float)
  if time.ndim != 1 or radius.ndim != 1 or time.size != radius.size: raise ValueError("time_s and radius_m must be 1-D arrays of equal length")
  if time.size < 5: raise ValueError("a trace needs at least 5 samples")
  if not np.all(np.diff(time) > 0.0): raise ValueError("time_s must be strictly increasing")
  if not (np.all(np.isfinite(time)) and np.all(np.isfinite(radius))): raise ValueError("time_s and radius_m must be finite")
  return time, radius

def equilibrium_radius(
  R0_m, gas_pressure_pa, *, far_field_pressure_pa=P8, surface_tension_n_m=SURF, polytropic_exponent=KAPPA, vapor_pressure_pa=0.0
):
  """Equilibrium radius from the initial gas partial pressure."""
  if not (R0_m > 0.0 and np.isfinite(R0_m)): raise ValueError("R0_m must be finite and positive")
  if not (gas_pressure_pa > 0.0 and np.isfinite(gas_pressure_pa)): raise ValueError("gas_pressure_pa must be finite and positive")

  def residual(ratio):
    radius = ratio * R0_m
    return gas_pressure_pa * ratio ** (-3.0 * polytropic_exponent) + vapor_pressure_pa - far_field_pressure_pa - 2.0 * surface_tension_n_m / radius

  lower, upper = 1e-6, 1.0
  if residual(upper) > 0.0: raise ValueError("no equilibrium below R0: the gas pressure already exceeds the far-field pressure at R0")
  while residual(lower) < 0.0:
    lower *= 0.1
    if lower < 1e-14: raise ValueError("could not bracket an equilibrium radius")
  return brentq(residual, lower, upper, xtol=1e-15) * R0_m

def natural_frequency(
  maximum_radius_m,
  equilibrium_radius_m,
  shear_modulus_pa,
  viscosity_pa_s,
  *,
  far_field_pressure_pa=P8,
  density_kg_m3=RHO,
  sound_speed_m_s=C8,
  surface_tension_n_m=SURF,
  polytropic_exponent=KAPPA,
):
  """Linearised natural frequency and damping about equilibrium, in rad/s."""
  if not (equilibrium_radius_m > 0.0 and np.isfinite(equilibrium_radius_m)): raise ValueError("equilibrium_radius_m must be finite and positive")
  if not 0.0 < equilibrium_radius_m < maximum_radius_m: raise ValueError("equilibrium radius must lie strictly inside (0, Rmax)")
  laplace = 2.0 * surface_tension_n_m / equilibrium_radius_m
  stiffness = 3.0 * polytropic_exponent * (far_field_pressure_pa + laplace) - laplace + 4.0 * shear_modulus_pa
  if stiffness <= 0.0: raise ValueError("linearised stiffness is non-positive; no oscillation")
  inertia = density_kg_m3 * equilibrium_radius_m**2
  omega = np.sqrt(stiffness / inertia)
  damping = 2.0 * viscosity_pa_s / inertia + omega**2 * equilibrium_radius_m / (2.0 * sound_speed_m_s)
  return omega, damping

def collapse_features(time_s, radius_m, *, refine=True):
  """Collapse times, rebound peak radii and peak times from a measured trace.

  A turning point held over several equal samples is placed at the middle of them.
  """
  time, radius = _trace(time_s, radius_m)
  # a run of equal samples counts as one: a camera reads whole pixels, so turning points are often flat
  first = np.flatnonzero(np.concatenate([[True], np.diff(radius) != 0.0]))
  last = np.append(first[1:] - 1, radius.size - 1)
  slope = np.diff(radius[first])
  turning = np.flatnonzero(slope[:-1] * slope[1:] < 0.0) + 1
  minima = turning[slope[turning] > 0.0]
  maxima = turning[slope[turning] < 0.0]

  def sharpen(run):
    index = first[run]
    if last[run] > index: return 0.5 * (time[index] + time[last[run]]), radius[index]
    if not refine: return time[index], radius[index]
    # the vertex of the parabola through this sample and its neighbours, at whatever spacing they have
    before, after = time[index] - time[index - 1], time[index + 1] - time[index]
    rise, fall = (radius[index] - radius[index - 1]) / before, (radius[index + 1] - radius[index]) / after
    curvature = (fall - rise) / (before + after)
    gradient = (rise * after + fall * before) / (before + after)
    return time[index] - 0.5 * gradient / curvature, radius[index] - 0.25 * gradient**2 / curvature

  collapse = np.array([sharpen(i)[0] for i in minima])
  peaks = np.array([sharpen(i) for i in maxima]).reshape(-1, 2)
  return collapse, peaks[:, 1], peaks[:, 0]

def resolution_convergence(config, times_s, resolutions, *, field="radius_ratio"):
  """Self-convergence of a configuration under thermal grid refinement.

  A table for a ladder you supply, where `pyimr.resolution` searches for a setting; the
  two agree on the two things they could disagree about, by sharing the code. A bare `Nt`
  moves `Mt` with it only when the medium runs, since rewriting an unused medium grid is
  a silent change -- pass `(Nt, Mt)` to set both. Deviations are relative to the field's
  own peak, because observables do not converge together.

  Returned grids report what was solved, which for a bare `Nt` is the config's own `Mt`.
  """
  if len(resolutions) < 2: raise ValueError("need at least two resolutions to compare")
  grids, solved = [], []
  for entry in resolutions:
    nt, mt = entry if isinstance(entry, tuple | list) else (entry, None)
    at = _at(config, config.thermal, nt, config.rtol, config.atol)
    if mt is not None: at = replace(at, Mt=int(mt))
    grids.append((int(nt), int(at.Mt)))
    solved.append(_solve(at, times_s, (field,)))
  finest = solved[-1]
  return tuple((grid, _deviation(values, finest)) for grid, values in zip(grids, solved))

def saturated_vapor_pressure(temperature_k):
  """Saturated vapour pressure in Pa; thin wrapper over the solver's fit.

  The fit is `exp(-5200/T)`, which is finite and innocuous-looking at negative T -- 3.9e18
  Pa at -300 K. The solver's own `pvsat` runs under tracing and cannot check; this is the
  public entry point, so it does.
  """
  temperature = np.asarray(temperature_k, dtype=float)
  if np.any(~np.isfinite(temperature)) or np.any(temperature <= 0.0):
    raise ValueError("temperature_k must be finite and above absolute zero")
  return pvsat(temperature_k)
