"""The disk cache: does it return the same answer, and does it know when not to?

A cache that returns a stale answer is worse than no cache, so the tests here are mostly
about misses -- every input that changes the result must change the key.
"""

import numpy as np
import pytest

import pyimr
from pyimr.store import ResultStore

SECTION = "20. Result store"

_TIMES = np.linspace(0.0, 1.4e-4, 121)
_R0, _REQ = 277e-6, 277e-6 / 7.09


def _config(**overrides):
  options = {"dynamics": "keller-miksis", "rtol": 1e-6, "atol": 1e-8} | overrides
  return pyimr.SimulationConfig(_R0, _REQ, pyimr.NeoHookeanKelvinVoigt(2500.0, 0.1), **options)


def test_a_hit_returns_the_same_result_the_solver_would_have(tmp_path, measured):
  store = ResultStore(tmp_path)
  first = store.simulate(_TIMES, _config())
  second = store.simulate(_TIMES, _config())

  measured("cache", f"{store.hits} hit, {store.misses} miss")
  assert (store.hits, store.misses) == (1, 1)
  np.testing.assert_array_equal(first.radius_ratio, second.radius_ratio)
  np.testing.assert_array_equal(first.internal_pressure_pa, second.internal_pressure_pa)
  assert second.stats.nfev == first.stats.nfev
  # the result contract says these are read-only; a cached one must not be looser
  with pytest.raises(ValueError):
    second.radius_ratio.flat[0] = 2.0


@pytest.mark.parametrize(
  "overrides",
  [{"rtol": 1e-7}, {"atol": 1e-9}, {"dynamics": "rayleigh-plesset"}, {"max_steps": 999}, {"bubtherm": 1, "Nt": 9}],
)
def test_anything_that_changes_the_answer_changes_the_key(tmp_path, overrides):
  store = ResultStore(tmp_path)
  store.simulate(_TIMES, _config())
  store.simulate(_TIMES, _config(**overrides))
  assert store.misses == 2, f"{overrides} was served from cache"


def test_a_different_material_or_time_grid_misses(tmp_path):
  store = ResultStore(tmp_path)
  store.simulate(_TIMES, _config())
  store.simulate(_TIMES, pyimr.SimulationConfig(_R0, _REQ, pyimr.NeoHookeanKelvinVoigt(2600.0, 0.1), dynamics="keller-miksis"))
  store.simulate(np.linspace(0.0, 1.4e-4, 122), _config())
  assert store.misses == 3


def test_a_failure_is_cached_so_its_cost_is_paid_once(tmp_path):
  """The point of this: a grid point that exhausts its budget spends the whole budget
  before failing, and a study re-run pays that again for every one of them.
  """
  store = ResultStore(tmp_path)
  failing = _config(max_steps=40)
  for _ in range(2):
    with pytest.raises(pyimr.SimulationError):
      store.simulate(_TIMES, failing)
  assert (store.hits, store.misses) == (1, 1), "the second failure should have been cached"


def test_the_version_invalidates_a_directory(tmp_path):
  """The key cannot see a change to PyIMR itself, so this is the escape hatch."""
  ResultStore(tmp_path).simulate(_TIMES, _config())
  later = ResultStore(tmp_path, version="2")
  later.simulate(_TIMES, _config())
  assert later.misses == 1


def test_clear_removes_the_entries(tmp_path):
  store = ResultStore(tmp_path)
  store.simulate(_TIMES, _config())
  assert store.clear() == 1
  store.simulate(_TIMES, _config())
  assert store.misses == 2


def test_two_writers_of_one_entry_do_not_disturb_each_other(tmp_path, monkeypatch):
  """Workers on one study meet at the same key. They shared one partial file, so the second to finish raised."""
  import pyimr.store as module

  first, second = ResultStore(tmp_path), ResultStore(tmp_path)
  result, path, write = pyimr.simulate(_TIMES, _config()), first._path(_TIMES, _config()), module.np.savez_compressed

  def interrupted(target, **payload):
    write(target, **payload)
    monkeypatch.setattr(module.np, "savez_compressed", write)
    second._save(path, result)  # the other process gets in between the write and the rename

  monkeypatch.setattr(module.np, "savez_compressed", interrupted)
  first._save(path, result)
  assert [entry.name for entry in tmp_path.iterdir()] == [path.name]
  np.testing.assert_array_equal(first.simulate(_TIMES, _config()).radius_ratio, result.radius_ratio)


@pytest.mark.parametrize("damage", [lambda data: b"", lambda data: data[: len(data) // 2]], ids=["empty", "truncated"])
def test_a_damaged_entry_is_solved_again_and_replaced(tmp_path, damage):
  store = ResultStore(tmp_path)
  expected, path = store.simulate(_TIMES, _config()).radius_ratio, store._path(_TIMES, _config())
  path.write_bytes(damage(path.read_bytes()))
  for _ in range(2): np.testing.assert_array_equal(store.simulate(_TIMES, _config()).radius_ratio, expected)
  assert (store.hits, store.misses) == (1, 2)


def test_a_failure_with_no_message_is_not_a_cached_failure(tmp_path):
  """A run killed while recording a failure left an empty file, which read as a failure for good."""
  store = ResultStore(tmp_path)
  store._path(_TIMES, _config()).with_suffix(".failed").touch()
  assert store.simulate(_TIMES, _config()).stats.success


def test_a_jax_scalar_is_keyed_by_its_value(tmp_path):
  """`repr` shows eight digits, so two radii a finite-difference step apart shared one entry, here and in memory."""
  import jax.numpy as jnp

  from pyimr._jax import _content_key, _jax

  _jax()  # turns on 64-bit arrays
  assert _content_key(jnp.asarray(_R0)) != _content_key(jnp.asarray(_R0 * (1.0 + 3e-9)))
  assert _content_key(jnp.asarray(_R0)) == _content_key(jnp.asarray(_R0))
