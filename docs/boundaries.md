# Boundaries

Where PyIMR stops, and where it deliberately parts company with IMRv2.

## Conventions

- `PhysicalParameters` defaults reproduce the pinned reference trajectories. The
  default polytropic exponent is 1.4; IMRv2 itself ships with 1.47.
- `SimulationResult.stress_state` contains nondimensional internal variables.
  Public dimensional outputs carry units in their names or documentation.
- Collapse shooting covers `Zener`, `QuadraticZener`, `OldroydB`, `Giesekus` and
  `LinearPTT`, and cannot be combined with an explicit initial stress state or a
  nonzero observed wall velocity. The other memory laws are refused by name. IMRv2
  does permit collapse for memoryless materials, which PyIMR deliberately does not.
- The far-field pressure is `far_field_pressure_pa` plus the forcing, and the sign of
  `pA` follows IMRv2, which is not the same for every `wave_type`. A positive `pA`
  raises the pressure for 0 (constant) and 2 (histotripsy pulse, width $2\pi/\omega$
  about `DT`), and lowers it for 1 (Gaussian about `DT`) and 3 (held until `TW`, then
  released).
- A step in the far-field pressure moves a compressible wall by $-\Delta p/(\rho c)$ at
  once. `wave_type=3`, and a sampled forcing that starts or ends away from zero during the
  run, leave that velocity jump out. A short ramp in `SampledForcing` includes it.
- The solver chooses its own steps, so a pulse that arrives while the wall is at rest can
  fall between two of them. Set `max_step_s` below the pulse width.

## Deliberate divergences

- `gilmore` with `liquid_eos="mie-gruneisen"` (upstream `radial = 6`) **is supported here**, and is the one
  configuration IMRv2 cannot run at all -- upstream returns complex radii
  without raising. The cause is a wrong root of the Mie-Gruneisen density
  quadratic; see [upstream.md](upstream.md).
- Both Mie-Gruneisen operators (upstream `radial = 5` and `6`) **deliberately diverge from IMRv2**. Upstream's
  Mie-Gruneisen branch is physically wrong; the corrections are validated
  against the independent Tait branches and the weakly-compressible limit rather
  than against upstream. `tests/ref_radial5.csv` is retained as a record of
  upstream behaviour, not as a target.
- `gilmore` with any `liquid_eos` **diverges from IMRv2**, which leaves $(1-\dot R/C)$
  off the enthalpy rate; see [upstream.md](upstream.md). `tests/ref_radial4.csv` and
  `tests/ref_radial4_zener.csv` are kept as records of that omission, not as targets.
- `masstrans` **diverges from IMRv2**, which mistakes part of the vapour gradient for a heat
  flux and, with `medtherm`, divides the vapour's share of `Pdot` by the wall temperature; see
  [upstream.md](upstream.md). `tests/ref_masstrans.csv`, `ref_masstrans_medtherm.csv`, `ref_coupled_*.csv` and `ref_collapse_zener.csv` are
  kept as records of that, not as targets.

## Reference implementation

PyIMR reproduces IMRv2 except where upstream is wrong. One divergence is
numerical rather than a defect fix: the `Zener` acceleration coefficient, which
makes two Zener reference trajectories regression pins rather than cross-checks (#174).

Eleven defects were found at `dea31cd`. Eight were reproduced with MATLAB R2025a via
`tools/gen_imrv2_cases.m`; the Gilmore factor and the two vapour errors were read from the
source and shown to account for the saved trajectories. Each correction is validated against something other
than upstream -- a closed form, an independent equation of state, a separate solver, or
a reduction limit. The wrong Mie-Gruneisen root, the non-functional non-Newtonian viscosity
suite, the stubbed collapse initialization and the rest are in
[upstream.md](upstream.md).

Those defects are why several PyIMR models are validated by reduction limit
rather than against a pinned upstream trajectory: for those models, no working
upstream implementation exists to pin against.

## The sonic line

The first-order-in-Mach dynamics divide by

$$
\left[1-(\lambda+1)\frac{\dot R}{c}\right]R + \frac{\text{(acceleration coefficient)}}{c},
$$

which vanishes as an **outward-moving** wall reaches $c/(\lambda+1)$ -- the sound
speed for `keller-miksis` and `keller-enthalpy`, half of it for `herring`. Going
inward the same factor grows, so a supersonic collapse is nowhere near the
singularity while a supersonic rebound *is* the singularity.

A solid viscosity or retardation time makes the second term positive, and such a wall can
pass $c$ safely. Not under `gilmore`, whose factor multiplies both terms.

A stiffening law can drive a bubble there, and so can a large enough one: a
`QuadraticZener` gel at $R_0$ = 2087 um and stretch 10.77 rebounds onto the
denominator under `keller-miksis` (#270). The solution arrives in finite time, with $\dot R$
approaching $c$ like $\sqrt{t_*-t}$, and ends: both sides of the zero flow into it. In the
time variable $ds = dt/\text{(denominator)}$ the same equations integrate straight through,
and $t$ has a maximum at $t_*$ that DOP853 and Radau agree on to ten digits.

A solve that reaches it raises `SimulationError` naming the equation, the time, $R/R_0$ and
$\dot R/c$, usually within a thousand steps, because the step size falls below the spacing
of floating-point times and no later step can move. At a loose tolerance (`rtol` near
$10^{-5}$) the steps can instead land on alternate sides of the zero; that spends `max_steps`
before the same message. It can also step right over and run away, which is where the
$R/R_0 = 2132$ of a strongly stiffening qSLS comes from; `max_radius_ratio` refuses it. With
that guard off such a trajectory is returned, and it is not a solution.

`gilmore` divides by $(1-\dot R/C)[R + \text{(acceleration coefficient)}/C]$ with the local
sound speed $C$, which rises with the wall pressure, and integrates all the #270 geometries that `keller-miksis` cannot. It is a
different model rather than a repair, and other materials can stop it for other reasons.

`max_wall_mach` stops a solve earlier, at a Mach number you choose, as a solver event. It is
off by default, one-sided, and deliberately **not** the same guard as `min_radius_ratio`:
the two order runs differently. On that band a relaxation time of $10^{-3}$ integrates
cleanly through $R/R_0 = 0.010186$, while $6.81\times10^{-6}$ dies stalled at $0.010447$
-- *above* the depth the healthy one survives, so every radius floor is on the wrong
side of one of them. Peak wall Mach separates the pair cleanly, $0.312$ against
$0.99999$.

Values above one are accepted rather than rejected as typos: `rayleigh-plesset` is
incompressible, has no such denominator, and genuinely exceeds Mach one.

## Tangent equations

Forward sensitivities integrate

$$
\frac{ds_k}{dt}=J_y s_k+\frac{\partial f}{\partial c_k}.
$$

All requested parameter directions share one augmented integration. Prepared
parameter scaling keeps error control dimensionless; public derivatives are
converted back to dimensional parameter units.

[Back to the README](../README.md)
