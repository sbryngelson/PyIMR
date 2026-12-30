# Contributing

You need Python 3.12 or later. CI tests 3.12, 3.13 and 3.14.

## Install

From a clone, in a fresh virtual environment:

```bash
python -m pip install -e ".[test,inference]"
```

This is the install CI uses. `test` brings pytest, ruff and pyright. `inference`
brings PyMC, whose tests are skipped without it. PyMC also limits the NumPy
version, so leaving it out can give type errors that CI does not see.

## Before you push

```bash
python -m pytest -n auto --dist loadfile -m "not slow"   # the fast lane, run on every push
python -m ruff check .
python tools/pyright_baseline.py
```

CI runs the type check on 3.12 only. Use `tools/pyright_baseline.py`, not bare
`pyright`: it points pyright at the interpreter you run it with and checks the
same files as CI. Bare `pyright` can pick another interpreter or file set and
report missing imports, or no errors when there are some. pyright is pinned in
`pyproject.toml` because its results change between releases. The baseline is
empty, so any error fails.

Do not run `ruff format`. The code is laid out by hand: 2-space indent, lines up
to 150 columns.

The full suite adds the convergence studies marked `slow`. CI runs it nightly:

```bash
python -m pytest -n auto --dist loadfile
```

## Keep the fast lane fast

The target is about five minutes for the CI job. Its runners have few cores, so a
test that feels quick on a laptop can still be expensive. See what yours cost:

```bash
python -m pytest -m "not slow" --durations=10 tests/test_fit_candidate.py
```

Each new material type or grid size compiles a new program, which often costs
more than the solve. `tests/test_fit_candidate.py` shows how to keep the cost
down: it tests the search against a cheap analytic model with a known minimum,
and keeps one test on the real solver behind `@pytest.mark.slow`. For a
constitutive law, evaluate the stress at one state, as
`tests/test_stress_equations.py` does, rather than solve a trajectory.

## Tests that can fail

A test that cannot fail reads like one that works. Break the code on purpose,
see the test fail, then restore the code. For a new constitutive law, a test
that it reduces to a simpler law is not enough: also check its equation away
from that limit, against something the implementation does not share.
