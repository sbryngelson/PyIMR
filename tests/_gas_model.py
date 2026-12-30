"""The coupled gas, vapour and liquid-heat equations written a second time, with IMRv2's two errors as switches.

With both switches off the gas is integrated in `T` itself. No Kirchhoff variable appears, so there is
no gradient of one to get wrong. With `gradient_error` the state is `theta`, handled as `f_imr_fd.m` does:
its slope is taken for the heat flux although it also varies with the vapour fraction, and the wall value is
formed with the starting vapour fraction. `pressure_error` divides the vapour term of `dP/dt` by the wall
temperature. The scalings, grids, stress and medium heating come from PyIMR; the wall moves by Rayleigh-Plesset.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import pyimr
from pyimr._stress import _stress
from pyimr._thermal import _dissipation, pvsat
from pyimr.thermal_fd import finite_diff_mat
from pyimr.thermal_spectral import chebyshev_diff_mat


def radius(times, config, *, pressure_error=False, gradient_error=False, rtol=1e-8):
  problem = pyimr.prepare(config)
  p, layout, y, medium = problem.parameters, problem.layout, np.asarray(problem.bubble_grid), problem.medium
  operator = finite_diff_mat if config.thermal == "fd" else chebyshev_diff_mat
  D1, D2 = operator(config.Nt, 1), operator(config.Nt, 2)
  kappa, chi, Fom = p["kappa"], p["chi"], p["Fom"]
  vapor_gas, gas = p["Rv_star"], p["Rg_star"]
  excess = vapor_gas - gas

  def line(k): return k * p["alpha_v"] + (1 - k) * p["alpha_g"], k * p["beta_v"] + (1 - k) * p["beta_g"]

  def transform(T, k):
    a, b = line(k)
    return a / 2 * (T**2 - 1) + b * (T - 1)

  def invert(theta, k):
    a, b = line(k)
    return (np.sqrt((a + b) ** 2 + 2 * a * theta) - b) / a

  def equilibrium(T, P): return 1 / (1 + vapor_gas / gas * (P / (pvsat(T * p["T8"]) / p["P8"]) - 1))

  def wall_temperature(field, k, Tm, P):
    """Heat out of the gas, plus the latent heat its vapour brings, is what the liquid conducts away."""
    assert medium is not None
    liquid_side = medium.grad_Tm
    def imbalance(Tw):
      kw = equilibrium(Tw, P)
      fractions = np.append(k[:-1], kw)
      if gradient_error: flux = D1[-1] @ np.append(field[:-1], transform(Tw, k[-1]))
      else: flux = (line(kw)[0] * Tw + line(kw)[1]) * (D1[-1] @ np.append(field[:-1], Tw))
      latent = Fom * p["L_heat_star"] * P * (D1[-1] @ fractions) / ((kw * excess + gas) * Tw * (1 - kw))
      return chi * flux + latent + liquid_side @ np.append(Tw, Tm[1:])

    # above the boiling point the equilibrium fraction passes one, so that is where the bracket ends
    boiling = 5200 / np.log(1.17e11 / (P * p["P8"])) / p["T8"]
    return brentq(imbalance, 0.5, boiling * (1 - 1e-12), xtol=1e-14)

  def flow(_time, state):
    R, U, P = state[0], state[1], state[layout.pressure]
    field, k = state[layout.bubble_thermal].copy(), state[layout.vapor_fraction].copy()
    Tm = state[layout.medium_thermal].copy() if medium is not None else None
    Tw = 1.0 if medium is None else wall_temperature(field, k, Tm, P)
    field[-1] = transform(Tw, k[-1]) if gradient_error else Tw
    T = invert(field, k) if gradient_error else field
    k[-1] = equilibrium(Tw, P)
    a, b = line(k)
    K = a * T + b
    slope, dk = D1 @ field, D1 @ k
    flux = slope if gradient_error else K * slope
    divergence = D2 @ field if gradient_error else K * (D2 @ field) + (a * slope + (p["alpha_v"] - p["alpha_g"]) * dk * T + (p["beta_v"] - p["beta_g"]) * dk) * slope
    mixture = k * excess + gas
    evaporation = kappa * P * Fom * vapor_gas * dk[-1] / (R * mixture[-1] * (1 - k[-1]))
    if pressure_error: evaporation /= Tw
    pressure_rate = 3 / R * (chi * (kappa - 1) * flux[-1] / R - kappa * P * U + evaporation)
    drift = excess / mixture * dk
    velocity = (chi / R * (kappa - 1) * flux - y * R * pressure_rate / 3) / (kappa * P) + Fom / R * drift
    relative = (velocity - y * U) / R
    field_rate = (chi * divergence / R**2 + pressure_rate) * p["kapover"] * K * T / P - relative * flux + Fom / R**2 * drift * flux
    if not gradient_error: field_rate = field_rate / K
    fraction_rate = Fom / R**2 * (D2 @ k - dk * (flux / (K * T) + drift)) - relative * dk
    field_rate[-1] = fraction_rate[-1] = 0.0

    memory = state[layout.stress] if layout.stress.stop > layout.stress.start else None
    stress, _, memory_rate, _ = _stress(config.material, p, R, U, memory, None, False)
    acceleration = (P - 1 - p["iWe"] / R + stress - 1.5 * U**2) / R
    rate = np.zeros_like(state)
    rate[0], rate[1], rate[layout.pressure] = U, acceleration, pressure_rate
    if memory is not None: rate[layout.stress] = memory_rate
    rate[layout.bubble_thermal], rate[layout.vapor_fraction] = field_rate, fraction_rate
    if medium is not None and Tm is not None:
      Tm[0] = Tw
      near, stretch = medium.xi[:-1] + 1, p["Lt"]
      convection = U / medium.yT2[:-1] * (1 - medium.yT3[:-1]) / 2 + p["Foh"] / R * (near / (2 * stretch) - 1 / medium.yT[:-1])
      heating = _dissipation(config.material, p, R, U, medium.yT, medium.yT2, medium.yT3, medium.iyT3, medium.iyT4, medium.iyT6)
      liquid = p["Foh"] / R**2 * (medium.xi + 1) ** 4 / stretch**2 * (medium.D2 @ Tm) / 4 + heating
      liquid[:-1] += near**2 / (stretch * R) * convection * (medium.D1 @ Tm)[:-1]
      liquid[0] = liquid[-1] = 0.0
      rate[layout.medium_thermal] = liquid
    return rate

  start = np.array(problem.initial_state, dtype=float)
  if not gradient_error: start[layout.bubble_thermal] = invert(start[layout.bubble_thermal], start[layout.vapor_fraction])
  scaled = np.asarray(times) / p["t0"]
  solution = solve_ivp(flow, (scaled[0], scaled[-1]), start, t_eval=scaled, method="LSODA", rtol=rtol, atol=rtol * 1e-2)
  assert solution.success, solution.message
  return solution.y[0]
