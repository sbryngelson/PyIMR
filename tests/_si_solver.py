"""Bubble dynamics written a second time, in SI, sharing nothing with the package but the inputs.

`gilmore` is the wall equation that follows from the Kirkwood-Bethe hypothesis, that
`r (h + u^2/2)` travels outward at `c + u`:

    (1 - U/C) R dU/dt + 3/2 (1 - U/3C) U^2 = (1 + U/C) H + (1 - U/C) (R/C) dH/dt.

`rate_factor=False` drops the last `(1 - U/C)`, which is what IMRv2 integrates.
"""

import numpy as np
from scipy.integrate import solve_ivp

PRESSURE, DENSITY, SURFACE_TENSION, KAPPA = 101325.0, 1064.0, 0.07, 1.4


def tait(pressure, stiffness=3049.13e5, exponent=7.15):
  """`(rho, h - h_ambient, c)` of the liquid at `pressure`."""
  def density(p): return DENSITY * ((p + stiffness) / (PRESSURE + stiffness)) ** (1.0 / exponent)
  def enthalpy(p): return exponent / (exponent - 1.0) * (p + stiffness) / density(p)
  return density(pressure), enthalpy(pressure) - enthalpy(PRESSURE), np.sqrt(exponent * (pressure + stiffness) / density(pressure))


def nasg(pressure, stiffness=7.028e8, exponent=1.19, covolume=6.61e-4):
  def volume(p): return covolume + (1.0 / DENSITY - covolume) * ((PRESSURE + stiffness) / (p + stiffness)) ** (1.0 / exponent)
  def enthalpy(p): return covolume * p + exponent / (exponent - 1.0) * (p + stiffness) * (volume(p) - covolume)
  v = volume(pressure)
  return 1.0 / v, enthalpy(pressure) - enthalpy(PRESSURE), v * np.sqrt(exponent * (pressure + stiffness) / (v - covolume))


def gilmore(times, R0, Req, modulus, viscosity, *, relaxation=None, retardation=0.0, liquid=tait, rate_factor=True):
  """`R/R0` for a neo-Hookean Kelvin-Voigt medium, or a Zener one when `relaxation` is given."""
  gas = PRESSURE + 2.0 * SURFACE_TENSION / Req
  solvent = viscosity if relaxation is None else viscosity * retardation / relaxation

  def flow(_time, state):
    R, U, memory = state
    x = Req / R
    spring, spring_rate = -modulus / 2.0 * (5.0 - 4.0 * x - x**4), -2.0 * modulus * (x + x**4) * U / R
    if relaxation is None: elastic, elastic_rate, memory_rate = spring, spring_rate, 0.0
    else:
      memory_rate = -3.0 * U / R * memory - (memory - spring) / relaxation - 4.0 * (viscosity - solvent) / relaxation * U / R
      elastic, elastic_rate = memory, memory_rate
    pressure = gas * x ** (3.0 * KAPPA) - 2.0 * SURFACE_TENSION / R + elastic - 4.0 * solvent * U / R
    # dp/dt = known + per_acceleration dU/dt
    known = -3.0 * KAPPA * gas * x ** (3.0 * KAPPA) * U / R + 2.0 * SURFACE_TENSION * U / R**2 + elastic_rate + 4.0 * solvent * (U / R) ** 2
    per_acceleration = -4.0 * solvent / R
    density, H, C = liquid(pressure)
    mach = U / C
    weight = R / C / density * ((1.0 - mach) if rate_factor else 1.0)
    acceleration = ((1.0 + mach) * H + weight * known - 1.5 * (1.0 - mach / 3.0) * U**2) / ((1.0 - mach) * R - weight * per_acceleration)
    return [U, acceleration, memory_rate]

  with np.errstate(invalid="ignore"):  # a rejected trial step can reach a negative radius
    solution = solve_ivp(flow, (times[0], times[-1]), [R0, 0.0, 0.0], t_eval=times, method="DOP853", rtol=1e-11, atol=[1e-16, 1e-9, 1e-6])
  assert solution.success, solution.message
  return solution.y[0] / R0
