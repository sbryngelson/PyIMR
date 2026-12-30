"""The bubble is at its maximum radius at t = 0, whatever time is asked for first.

It used to be put there at the first requested time, so dropping the first frame of a record
shifted the whole collapse by one frame and the fitted material absorbed the difference.
"""

import numpy as np
import pytest

import pyimr
from pyimr.inference import InferenceParameter, RadiusObservation, prepare_inference
from _validation_support import NHKV, R0, REQ

SECTION = "13. Parameter sweeps"

_TIMES = np.linspace(0.0, 6e-5, 61)
_SKIP = 10


def _config(material: pyimr.MaterialModel = NHKV, **overrides):
  return pyimr.SimulationConfig(R0, REQ, material, **({"dynamics": "keller-miksis", "rtol": 1e-9, "atol": 1e-11} | overrides))


CASES = {
  "closed form": _config(),
  "memory": _config(pyimr.QuadraticZener(2e3, 0.05, 2e-6, 0.0, 1.0)),
  "distributed": _config(pyimr.Giesekus(0.1, 80e-6, 16e-6, 0.2, points=12)),
  "thermal": _config(bubtherm=1, Nt=9, thermal="fd"),
  "forced": _config(wave_type=1, pA=5e4, TW=5e-6, DT=2e-5),
}


@pytest.mark.parametrize("config", CASES.values(), ids=CASES)
def test_a_late_first_time_changes_which_samples_come_back_and_nothing_else(config, measured):
  whole, late = pyimr.simulate(_TIMES, config), pyimr.simulate(_TIMES[_SKIP:], config)
  worst = np.abs(late.radius_ratio - whole.radius_ratio[_SKIP:]).max()
  measured("late first time", f"max|dR/R0|={worst:.1e}")
  assert worst < 1e-6
  np.testing.assert_allclose(late.time_s, _TIMES[_SKIP:])


def test_every_path_from_the_configured_state_agrees():
  config, path = _config(), "material.shear_modulus_pa"
  problem, late = pyimr.prepare(config), _TIMES[_SKIP:]
  whole = problem.solve_with_sensitivities(_TIMES, [path])
  expected = whole.simulation.radius_ratio[_SKIP:]
  traced = problem.solve_with_sensitivities(late, [path])
  np.testing.assert_allclose(traced.simulation.radius_ratio, expected, atol=1e-6)
  np.testing.assert_allclose(traced.radius_ratio, whole.radius_ratio[_SKIP:], atol=1e-6 * np.abs(whole.radius_ratio).max())
  np.testing.assert_allclose(problem.solve_sweep(late, [path], [[NHKV.shear_modulus_pa]]).radius_ratio[0], expected, atol=1e-6)
  np.testing.assert_allclose(problem.solve_states(late)[:, 0], expected, atol=1e-6)
  for member in pyimr.simulate_batch(late, [config, config]):
    assert isinstance(member, pyimr.SimulationResult)
    np.testing.assert_allclose(member.radius_ratio, expected, atol=1e-6)


def test_state_tangents_are_still_taken_from_the_first_time():
  problem, late = pyimr.prepare(_config()), _TIMES[_SKIP:]
  states, jacobian = problem.state_tangents(late)
  np.testing.assert_allclose(jacobian[0], np.eye(states.shape[1]), atol=1e-12)
  np.testing.assert_allclose(states[:, 0], problem.solve_states(_TIMES)[_SKIP:, 0], atol=1e-6)


def test_a_restart_still_begins_at_the_first_time():
  problem = pyimr.prepare(_config())
  states = problem.solve_states(_TIMES)
  resumed = problem.solve_from(states[_SKIP], _TIMES[_SKIP:])
  assert resumed.radius_ratio[0] == states[_SKIP, 0]
  np.testing.assert_allclose(resumed.radius_ratio, states[_SKIP:, 0], atol=1e-6)


def test_dropping_the_first_frames_does_not_move_the_fit(measured):
  config, truth = _config(), NHKV.shear_modulus_pa
  radius = pyimr.simulate(_TIMES, config).radius_m
  parameter = InferenceParameter("material.shear_modulus_pa", 0.2 * truth, 5.0 * truth, "log")
  inference = prepare_inference(config, RadiusObservation(_TIMES[3:], radius[3:], 1e-6), (parameter,))
  best = inference.fit_multistart(starts=3, seed=0).best
  assert best is not None
  fitted = float(best.physical_parameters[0])
  measured("modulus fitted without the first three frames", f"{fitted:.1f} vs {truth:.1f} Pa")
  assert fitted == pytest.approx(truth, rel=1e-3)
