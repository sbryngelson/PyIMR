"""Failure classification: does it name the mechanism, or just restate the symptom?

Every case here is one that actually cost time. `maximum number of solver steps` is the
message several of these used to give, and they want opposite responses -- raise the budget,
lower the stiffening, accept the answer, or stop trusting it.
"""

import numpy as np
import pytest

import pyimr
from pyimr.diagnose import diagnose

SECTION = "19. Failure diagnosis"

_TIMES = np.linspace(0.0, 1.4e-4, 201)
_R0, _REQ = 277e-6, 277e-6 / 7.09


def _config(material, **overrides):
  options = {"dynamics": "keller-miksis", "rtol": 1e-6, "atol": 1e-8, "max_steps": 50_000} | overrides
  return pyimr.SimulationConfig(_R0, _REQ, material, **options)


def test_a_healthy_configuration_reports_ok_and_its_conditioning(measured):
  found = diagnose(_config(pyimr.NeoHookeanKelvinVoigt(2500.0, 0.1)), _TIMES)
  measured("healthy", f"{found.outcome}, amplification {found.amplification:.1e}")
  assert found.outcome == "ok"
  assert found.steps is not None and found.steps > 0
  assert found.amplification is not None and found.amplification < 1e3


def test_a_budget_failure_is_named_as_expensive_rather_than_ill_posed():
  """The same message as every other failure, and the only one a bigger budget fixes."""
  found = diagnose(_config(pyimr.NeoHookeanKelvinVoigt(2500.0, 0.1), max_steps=120), _TIMES)
  assert found.outcome == "budget", found.summary
  assert found.steps is not None and found.steps > 120


def test_a_material_refusing_its_state_is_named_as_such(measured):
  """Gent locks up as `I1 - 3 -> Jm`. Under tracing the guard cannot fire -- a tracer has
  no value to test -- so it reaches the caller as a step-budget failure. The diagnosis has
  to leave the tracer to recover the real reason.
  """
  found = diagnose(_config(pyimr.InstantaneousMaterial(elastic=pyimr.Gent(2500.0, 200.0))), _TIMES)
  measured("Gent", found.summary[:60])
  assert found.outcome == "domain", found.summary
  assert "lock-up" in found.summary


def test_a_runaway_is_named_as_the_model_failing_not_as_a_hard_integration(measured):
  """Rayleigh-Plesset rebounds to R/R0 = 16.06 here at rtol 1e-6 and 1e-8, so it is the
  equations growing past the bound rather than a tolerance artifact.
  """
  material = pyimr.QuadraticZener(4640.0, 1e-4, 2.78e-7, 0.0, 3.59)
  found = diagnose(_config(material, dynamics="rayleigh-plesset", max_radius_ratio=10.0), _TIMES)
  measured("runaway qSLS", f"{found.outcome}: {found.summary[:44]}")
  assert found.outcome == "runaway", found.summary
  assert "not physical" in found.summary


@pytest.mark.parametrize("rtol", [1e-4, 1e-6])
def test_a_runaway_that_began_by_crossing_the_singularity_is_named_as_singular(rtol):
  """Keller-Miksis reaches R/R0 = 2132 on the same material only by stepping over the zero of
  its wall inertia, which a tight tolerance stops at. Gilmore never leaves R/R0 = 1.
  """
  material = pyimr.QuadraticZener(4640.0, 1e-4, 2.78e-7, 0.0, 3.59)
  found = diagnose(_config(material, rtol=rtol, atol=rtol / 100), _TIMES)
  assert found.outcome == "singular", found.summary
  gilmore = pyimr.simulate(_TIMES, _config(material, dynamics="gilmore", liquid_eos="tait"))
  assert np.asarray(gilmore.radius_ratio).max() <= 1.0 + 1e-9


def test_a_sensitive_trajectory_is_not_reported_as_needing_more_steps():
  """It integrates but has shed the precision demanded of it, so a bigger budget cannot help."""
  material = pyimr.QuadraticZener(4640.0, 1e-4, 2.78e-7, 0.0, 3.59)
  found = diagnose(_config(material, dynamics="rayleigh-plesset", rtol=1e-4, atol=1e-6), _TIMES)
  assert found.outcome == "ill-conditioned", found.summary
  assert "shed" in found.summary and "one draw rather than the answer" in found.summary


def test_the_outcome_reads_as_a_sentence():
  found = diagnose(_config(pyimr.NeoHookeanKelvinVoigt(2500.0, 0.1)), _TIMES)
  assert str(found).startswith("ok: ")


@pytest.mark.parametrize("field", ["outcome", "summary"])
def test_every_diagnosis_carries_the_fields_a_caller_branches_on(field):
  found = diagnose(_config(pyimr.NeoHookeanKelvinVoigt(2500.0, 0.1)), _TIMES)
  assert getattr(found, field)
