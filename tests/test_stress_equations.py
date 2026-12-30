"""Every constitutive branch, pinned away from the limit where rival equations agree.

A reduction test cannot see a wrong but consistent law: at the limit the wrong one is right.
Here each branch is evaluated at an ordinary state and compared with something it does not
share. Elastic laws are compared with their strain energy, viscous laws with their flow
curve over the physical radius, and the memory laws with their relaxation equation written
in SI, or with the history integral or tensor equation it comes from.
"""

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

import pyimr
from pyimr._stress import _distributed_stress, _distributed_stress_integral, _stress

R_MAX, REQ = 277e-6, 277e-6 / 7.09
# mid-collapse and moving: no term of any law is zero or saturated here
RADIUS, VELOCITY, ACCELERATION = 0.62, -1.9, 0.8
G, MU, TIME, RETARDATION = 2500.0, 0.1, 40e-6, 8e-6


def prepared(material):
  return pyimr.prepare(pyimr.SimulationConfig(R_MAX, REQ, material))


def elastic_stress(energy, radius):
  """`2 int (s_rr - s_tt)/r dr` in Pa from the strain energy of the stretches `(l^-2, l, l)`.

  With `r^3 - r0^3` fixed this is `-int_1^lw W'(l)/(l^3 - 1) dl`. `W'` is a complex step, so
  only the textbook energy is written down and never a stress derived from it.
  """
  def integrand(stretch): return energy(stretch + 1e-30j).imag / 1e-30 / (stretch**3 - 1.0)
  return -quad(integrand, 1.0, radius * R_MAX / REQ, epsabs=0.0, epsrel=1e-11)[0]


def first(stretch): return stretch**-4 + 2.0 * stretch**2 - 3.0  # I1 - 3
def second(stretch): return stretch**4 + 2.0 * stretch**-2 - 3.0  # I2 - 3


def arruda_boyce_energy(stretch):
  # term by term from the inverse Langevin series 3y + 9/5 y^3 + 297/175 y^5 + ..., y^2 = I1/3N
  langevin, invariant = (3.0, 9 / 5, 297 / 175, 1539 / 875, 126117 / 67375), first(stretch) + 3.0
  return G / 6.0 * sum(a * invariant ** (k + 1) / ((k + 1) * (3.0 * 50.0) ** k) for k, a in enumerate(langevin))


def ogden_energy(stretch):
  return sum(m / a * (stretch ** (-2.0 * a) + 2.0 * stretch**a - 3.0) for m, a in ((1800.0, 1.3), (600.0, 4.0), (-300.0, -2.0)))


def quadratic_energy(stretch, alpha=0.7): return G / 2.0 * (first(stretch) + alpha / 2.0 * first(stretch) ** 2)


ELASTIC = {
  "neo-Hookean": (pyimr.NeoHookean(G), lambda s: G / 2.0 * first(s)),
  "Mooney-Rivlin": (pyimr.MooneyRivlin(1000.0, 400.0), lambda s: 1000.0 * first(s) + 400.0 * second(s)),
  "Yeoh": (pyimr.Yeoh(1000.0, 100.0, 10.0), lambda s: 1000.0 * first(s) + 100.0 * first(s) ** 2 + 10.0 * first(s) ** 3),
  "Fung": (pyimr.Fung(G, 0.05), lambda s: G / (2.0 * 0.05) * (np.exp(0.05 * first(s)) - 1.0)),
  "Gent": (pyimr.Gent(G, 80.0), lambda s: -G * 80.0 / 2.0 * np.log(1.0 - first(s) / 80.0)),
  "Arruda-Boyce": (pyimr.ArrudaBoyce(G, 50.0), arruda_boyce_energy),
  "Ogden": (pyimr.Ogden((1800.0, 600.0, -300.0), (1.3, 4.0, -2.0)), ogden_energy),
}


@pytest.mark.parametrize("name", ELASTIC)
def test_each_elastic_law_is_the_stress_of_its_strain_energy(name):
  law, energy = ELASTIC[name]
  material = pyimr.InstantaneousMaterial(elastic=law, quadrature_points=64)
  problem = prepared(material)
  value = _stress(material, problem.parameters, RADIUS, 0.0, None, problem.instantaneous_material)[0]
  assert value * problem.parameters["P8"] == pytest.approx(elastic_stress(energy, RADIUS), rel=1e-9)


# flow curves in SI. The regularization rates are near the wall rate so the smoothing itself is tested
VISCOUS = {
  "Newtonian": (pyimr.Newtonian(MU), lambda rate: MU),
  "power law": (pyimr.PowerLaw(0.1, 0.7, 2e4), lambda rate: 0.1 * np.hypot(rate, 2e4) ** -0.3),
  "Carreau-Yasuda": (pyimr.CarreauYasuda(0.5, 0.1, 2e-5, 1.4, 0.45), lambda rate: 0.1 + 0.4 * (1.0 + (2e-5 * rate) ** 1.4) ** (-0.55 / 1.4)),
  "Cross": (pyimr.Cross(0.5, 0.1, 2e-5, 1.4), lambda rate: 0.1 + 0.4 / (1.0 + (2e-5 * rate) ** 1.4)),
  "Powell-Eyring": (pyimr.PowellEyring(0.5, 0.1, 2e-5), lambda rate: 0.1 + 0.4 * np.arcsinh(2e-5 * rate) / (2e-5 * rate)),
  "modified Powell-Eyring": (pyimr.ModifiedPowellEyring(0.5, 0.1, 2e-5), lambda rate: 0.1 + 0.4 * np.log1p(2e-5 * rate) / (2e-5 * rate)),
  "Herschel-Bulkley": (
    pyimr.HerschelBulkley(300.0, 0.1, 0.8, 2e4), lambda rate: 300.0 * (1.0 - np.exp(-rate / 2e4)) / rate + 0.1 * np.hypot(rate, 2e4) ** -0.2),
  "Bingham": (pyimr.Bingham(300.0, 0.1, 2e4), lambda rate: 300.0 * (1.0 - np.exp(-rate / 2e4)) / rate + 0.1),
}


@pytest.mark.parametrize("name", VISCOUS)
def test_each_viscous_law_is_the_stress_of_its_flow_curve(name):
  """`2 int (t_rr - t_tt)/r dr` with `t = 2 eta D`, `D = e diag(-2, 1, 1)` and `rate = sqrt(2 D:D)`."""
  law, viscosity = VISCOUS[name]
  material = pyimr.InstantaneousMaterial(viscous=law, quadrature_points=64)
  problem = prepared(material)
  p = problem.parameters
  wall_rate = VELOCITY / RADIUS / p["t0"]

  def integrand(depth):  # depth = log(r / wall radius)
    strain = wall_rate * np.exp(-3.0 * depth)
    return 2.0 * (-6.0 * viscosity(np.sqrt(12.0) * abs(strain)) * strain)

  value = _stress(material, p, RADIUS, VELOCITY, None, problem.instantaneous_material)[0]
  assert value * p["P8"] == pytest.approx(quad(integrand, 0.0, 9.0, epsabs=0.0, epsrel=1e-11)[0], rel=1e-7)


# material, strain energy, and one `(share, relaxation time)` per Maxwell arm
WALL_SHEAR = 2.0 * np.sqrt(3.0) * abs(VELOCITY / RADIUS) * np.sqrt(101325.0 / 1064.0) / R_MAX
LUMPED = {
  "Maxwell": (pyimr.LinearMaxwell(MU, TIME), None, [(1.0, TIME)]),
  "Zener": (pyimr.Zener(G, MU, TIME, RETARDATION), lambda s: G / 2.0 * first(s), [(1.0, TIME)]),
  "quadratic Zener": (pyimr.QuadraticZener(G, MU, TIME, RETARDATION, 0.7), quadratic_energy, [(1.0, TIME)]),
  "cubic Zener": (
    pyimr.CubicZener(G, MU, TIME, RETARDATION, 0.7, 0.03), lambda s: quadratic_energy(s) + 0.03 * G * first(s) ** 3, [(1.0, TIME)]),
  "two-mode Zener": (
    pyimr.TwoModeQuadraticZener(G, MU, TIME, RETARDATION, 0.7, 5e-6, 0.3), quadratic_energy, [(0.7, TIME), (0.3, 5e-6)]),
  "Carreau Zener": (
    pyimr.CarreauZener(G, MU, TIME, RETARDATION, 0.7, 2e-5, 0.45), quadratic_energy,
    [(1.0, TIME * (1.0 + (2e-5 * WALL_SHEAR) ** 2) ** (-0.55 / 2.0))]),
  **{f"relaxing {name}": (pyimr.RelaxingMaterial(ELASTIC[name][0], MU, TIME, RETARDATION, quadrature_points=64), ELASTIC[name][1], [(1.0, TIME)])
     for name in ("Yeoh", "Ogden")},
}
MEMORY = np.array([0.37, -0.21])


@pytest.mark.parametrize("name", LUMPED)
def test_each_lumped_memory_law_obeys_its_relaxation_equation(name):
  """`tau dM/dt + M = share (r/R0)^3 (S_elastic - 4 mu_p Rdot/R)` per arm, in Pa and seconds.

  `M = (R/R0)^3 S` is the arm's memory and `mu_p` the viscosity left after the solvent takes
  `retardation/relaxation` of it. The total adds the solvent's `-4 mu_s Rdot/R`.
  """
  material, energy, arms = LUMPED[name]
  problem = prepared(material)
  p = problem.parameters
  memory = MEMORY[:len(arms)]
  stress, _, rate, _ = _stress(material, p, RADIUS, VELOCITY, memory, problem.instantaneous_material)

  solvent = MU * getattr(material, "retardation_time_s", 0.0) / TIME
  strain_rate = VELOCITY / RADIUS / p["t0"]
  target = RADIUS**3 * ((0.0 if energy is None else elastic_stress(energy, RADIUS)) - 4.0 * (MU - solvent) * strain_rate)
  expected = [(share * target - m * p["P8"]) / time for (share, time), m in zip(arms, memory, strict=True)]
  assert rate is not None
  assert np.asarray(rate) * p["P8"] / p["t0"] == pytest.approx(np.array(expected), rel=1e-9)
  assert stress * p["P8"] == pytest.approx(memory.sum() * p["P8"] / RADIUS**3 - 4.0 * solvent * strain_rate, rel=1e-12)


def test_a_relaxing_law_gives_a_whole_trace_the_values_it_gives_one_radius():
  # the vectorised branch only runs when saved outputs are formed, and nothing read its values
  material = LUMPED["relaxing Yeoh"][0]
  problem = prepared(material)
  radii, velocities, memory = np.array([0.4, 0.62, 1.1]), np.array([-1.9, 0.3, 0.7]), np.array([[0.37, -0.2, 0.1]])
  whole = _stress(material, problem.parameters, radii, velocities, memory, problem.instantaneous_material)
  for i in range(radii.size):
    one = _stress(material, problem.parameters, radii[i], velocities[i], memory[:, i], problem.instantaneous_material)
    for part, single in zip(whole[:3], one[:3], strict=True):
      assert part is not None and single is not None
      assert np.asarray(part)[..., i] == pytest.approx(np.asarray(single), rel=1e-12)


def test_oldroyd_b_is_the_history_integral_of_its_network():
  """The Lodge form: chains made at `s` with modulus `mu_p/lambda` are neo-Hookean from the state at `s`.

  So the polymer stress is the neo-Hookean one for each stretch `R(t)/R(s)`, weighted by the
  chains surviving from `s`. The two memory ODEs are integrated along a prescribed radius
  and must arrive at the same number.
  """
  material = pyimr.OldroydB(MU, TIME, RETARDATION)
  p = prepared(material).parameters
  relaxation, solvent = TIME / p["t0"], MU * RETARDATION / TIME
  modulus = (MU - solvent) / TIME
  def radius(t): return 1.0 - 0.6 * np.sin(t) ** 2
  def velocity(t): return -0.6 * np.sin(2.0 * t)

  end = 2.3
  states = solve_ivp(lambda t, z: np.asarray(_stress(material, p, radius(t), velocity(t), z)[2]), (0.0, end), [0.0, 0.0], rtol=1e-11, atol=1e-13)
  value = _stress(material, p, radius(end), velocity(end), states.y[:, -1])[0]

  def network(s):
    x = radius(s) / radius(end)
    return -modulus / 2.0 * (5.0 - 4.0 * x - x**4)

  # chains formed before the motion all date from the reference radius
  polymer = quad(lambda s: np.exp((s - end) / relaxation) * network(s) / relaxation, 0.0, end, epsrel=1e-11)[0]
  polymer += np.exp(-end / relaxation) * network(0.0)
  expected = polymer - 4.0 * solvent * velocity(end) / radius(end) / p["t0"]
  assert value * p["P8"] == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("name", [*LUMPED, "Oldroyd-B"])
def test_each_memory_stress_rate_is_the_derivative_along_the_motion(name):
  """The compressible equations read `Sdot` and the `R-ddot` coefficient; Rayleigh-Plesset reads neither."""
  material = pyimr.OldroydB(MU, TIME, RETARDATION) if name == "Oldroyd-B" else LUMPED[name][0]
  problem = prepared(material)
  memory = MEMORY[:pyimr._materials._stress_state_count(material)]

  def at(step):
    shifted = RADIUS + step * VELOCITY, VELOCITY + step * ACCELERATION, memory + step * np.asarray(memory_rate)
    return _stress(material, problem.parameters, *shifted, problem.instantaneous_material)[0]

  _, rate, memory_rate, coefficient = _stress(material, problem.parameters, RADIUS, VELOCITY, memory, problem.instantaneous_material)
  difference = (at(1e-6) - at(-1e-6)) / 2e-6
  assert rate - coefficient * ACCELERATION / RADIUS == pytest.approx(difference, rel=1e-7)


DISTRIBUTED = {
  "Giesekus": (pyimr.Giesekus(MU, TIME, RETARDATION, 0.2, points=12), lambda t, g: t + 0.2 / g * t @ t),
  "linear PTT": (pyimr.LinearPTT(MU, TIME, RETARDATION, 0.2, points=12), lambda t, g: (1.0 + 0.2 / g * np.trace(t)) * t),
}


@pytest.mark.parametrize("name", DISTRIBUTED)
def test_each_distributed_law_obeys_its_tensor_equation(name):
  """`dt/dt = L t + t L^T - (f(t) - 2 mu_p D) / lambda` at each material point, as 3x3 tensors in SI.

  `f` is `t + (a lambda/mu_p) t.t` for Giesekus and `(1 + (e lambda/mu_p) tr t) t` for linear
  PTT. Both nonlinear terms scale with the polymer modulus `g = mu_p/lambda`.
  """
  material, relaxing = DISTRIBUTED[name]
  problem = prepared(material)
  p, grid = problem.parameters, problem.distributed_stress
  assert grid is not None
  polymer = MU * (1.0 - RETARDATION / TIME)
  radial, hoop = np.linspace(0.05, 0.01, 12), np.linspace(-0.02, 0.03, 12)
  _, _, rate, _ = _distributed_stress(material, grid, p, RADIUS, VELOCITY, np.concatenate((radial, hoop)), True)
  rate = np.asarray(rate) * p["P8"] / p["t0"]
  for i, reference in enumerate(grid.reference_radius):
    strain = VELOCITY * RADIUS**2 / (reference**3 + RADIUS**3 - 1.0) / p["t0"]
    gradient = np.diag([-2.0 * strain, strain, strain])
    stress = np.diag([radial[i], hoop[i], hoop[i]]) * p["P8"]
    expected = gradient @ stress + stress @ gradient.T - (relaxing(stress, polymer / TIME) - 2.0 * polymer * gradient) / TIME
    assert (rate[i], rate[12 + i]) == pytest.approx((expected[0, 0], expected[1, 1]), rel=1e-10)


@pytest.mark.parametrize("quadrature", ["gauss", "trapezoid"])
def test_the_reported_distributed_stress_is_the_one_the_solver_used(quadrature):
  material = pyimr.Giesekus(MU, TIME, RETARDATION, 0.2, points=24, quadrature=quadrature)
  problem = prepared(material)
  state = np.concatenate((np.linspace(0.05, 0.01, 24), np.linspace(-0.02, 0.03, 24)))
  used = _distributed_stress(material, problem.distributed_stress, problem.parameters, RADIUS, VELOCITY, state, False)[0]
  reported = _distributed_stress_integral(problem.distributed_stress, problem.parameters, RADIUS, VELOCITY, state)
  assert reported == pytest.approx(used, rel=1e-12)
