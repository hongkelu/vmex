# Solve a free boundary with all three interface conditions

NESTOR satisfies `B . n = 0` and the jump of `|B|^2` across the boundary, but
not the direction of the field: a NESTOR free boundary may carry an edge sheet
current. `three_terms=` (or the deck's `LTHREE_TERMS = T`) solves instead for
the boundary on which `B . n = 0`, pressure balance and continuity of the
tangential field all hold, with the plasma's own field from virtual casing
(`pip install "vmex[freeb]"`). Every trial boundary is a fixed-boundary
equilibrium; a Gauss-Newton least squares with exact implicit Jacobians fits
the boundary Fourier coefficients, from the deck boundary and from this
ladder's NESTOR free boundary, keeping the lower cost:

```python
import vmex as vj

result = vj.solve_free_boundary_multigrid(
    inp, external_field=field,
    three_terms=vj.ThreeTermsConfig(quadrature=(4 * inp.nfp * 48, 96)))
res = result.three_terms.boundary_residual   # RMS B.n, pressure balance and sheet current, relative to |B|
```

`vj.solve_free_boundary(inp, external_field=field, three_terms=True)` is the
same on one radial grid, as for NESTOR; a deck with `LTHREE_TERMS = T` needs
no argument at all, and `vmex input.case` runs it from the command line.

The interface conditions leave the boundary's poloidal labelling free;
`labelling` fixes it: `"flat_arc"` (the default: the tangential hold, below),
`"equal_arc"` (equal arc length on every toroidal cut of the current surface,
weight `1e-3`), `"anchored"` (the tangential offset from the initial boundary,
weight `1e-2`) or, in the single stage, `"normal_subspace"` (alias `"hard"`:
exact 3D-normal subspace unknowns only). Use a fixed singular quadrature `(4 nfp N, 2 N)` for an `N x N`
interface grid. The edge pressure must vanish.
`vj.solve_free_boundary_three_terms` is one solve, with `previous=` to continue
after a coil change, and `vj.ThreeTermsFreeBoundaryProblem` is the
single-stage problem with its design gradients, for
`vmex.optimize.minimize(problem, method="SLSQP")`. Any function of the
equilibrium is a loss term or a constraint row (`quantities=`): at finite beta,
as in VMEC, the pressure and current are inputs, the current profile is a design
variable (`plasma_from_parameters=`) and its Redl self-consistency a constraint
row (`examples/optimization/single_stage_free_boundary_optimization_three_terms.py`,
QA at 0.5% beta).
`examples/free_boundary_three_terms.py` compares the labellings with NESTOR.

A `ThreeTermsConfig` holds two kinds of settings: the model's (labelling,
interface grid and quadrature, unknowns, bootstrap current;
`config.model_options()`) and the standalone solve's (`start`, `ftol`,
`jacobian_ftol`, `max_nfev`, `max_residual`; `config.solve_options()`). The
single-stage problem reads only the model's: its trials' fits take
`boundary_ftol`, `boundary_max_nfev` and `boundary_max_residual` (default no
cap; `boundary_max_residual=config.max_residual` caps the trials as the
standalone solve is). Progress lines go through `emit` as in the other
solvers: `verbose=True` on `vj.solve_free_boundary_three_terms`, and
`vj.ThreeTermsMethod(verbose=True)` (with `emit=` of `from_loss` or
`from_coils`) on the single stage.

## The single stage in a few lines

`ThreeTermsFreeBoundaryProblem.from_coils` builds the problem from a coil set and
a deck: the design is the coils' shapes (and, if asked, some coil currents,
PHIEDGE and the current profile), the loss is a `loss(state, runtime)` as for
fixed-boundary problems, and limits are `(quantity, band)` pairs that become the
optimizer's constraints:

```python
from vmex import optimize as opt

problem = vj.ThreeTermsFreeBoundaryProblem.from_coils(
    inp, coils, qs.total_state,
    constraints=[(opt.min_abs_iota, opt.at_least(0.41)), (opt.aspect_ratio, opt.at_most(6.0))],
    coil_limits=limits,                       # optional vmex.core.coil_design.CoilLimits rows
    config=vj.ThreeTermsConfig(labelling="normal_subspace"))
result = opt.minimize(problem)                # SLSQP under the problem's own constraints
state, runtime = problem.state_runtime(result.x)
```

## The single-stage method

`vj.ThreeTermsMethod` holds how the problem fits, polishes and differentiates
its trials, and how far SLSQP may step. Its defaults are the validated method:

- every trial's warm fit is polished to its root before its values are used
  (`polish="hybrid"`: preconditioned LSQR rounds on exact Jacobian products,
  then one exact Jacobian and finishing fits), so a trial is a function of the
  design alone and accepting a point changes none of its values;
- the design gradient is the exact implicit-function gradient of that root,
  with the fit's residual curvature on its weak subspace
  (`gradient="exact"`): 0.03-0.2 % against converged trials where the
  Gauss-Newton gradient is off by 3.6-14.6 %; the same linear algebra starts
  the next trials at their exact first-order prediction;
- a trust region on the scaled design step, and a test that rejects a trial
  whose constraint rows land beyond their linear model (`trust_region`,
  `merit`; `shaping` widens the box while a start is far from feasibility).

`vj.ThreeTermsMethod.gauss_newton()` is the earlier, simpler method.

Two scripts run the single stage. The example
`examples/optimization/single_stage_free_boundary_optimization_three_terms.py`
is the short, tested problem (QA at 0.5% beta, a few SLSQP steps). The
campaign driver
`examples/optimization/single_stage_free_boundary_optimization_three_term.py`
runs the full cases from the command line: a case table (`COIL_CASE`), flags
for the method and the labelling, restarts on other grids, saved steps and a
run record; {doc}`/project/three-term-method` lists the method's pieces.

## The tangential hold (`flat_arc` label rows)

The label rows only choose the boundary's poloidal labelling; `label_weight`
scales them against the interface rows and `label_normal_share` picks the
directions they hold.

- The interface rows leave the labelling nearly free. Without label rows a
  trial's fit drifted along the surface by an amount that depended on where its
  fit started; VMEC's truncated interior makes the Mercier rows sensitive to
  that drift, so they jumped between trials and SLSQP's line search stalled on
  values that did not follow their linear model.
- `flat_arc` holds the fit's own arc-length distribution along the fit's flat
  directions whose surface displacement has a normal share below 0.1
  (relabellings, not shape changes), at weight `3e-2`. The rows are set at the
  seed and again at every accepted point, where they vanish, so the labelling
  does not accumulate. Every trial then matched its linear prediction at
  8 x 8, 10 x 10 and 12 x 12 modes and from a tokamak start, with no bias of
  B.n.
- Weights from `1e-2` to `1e-1` work alike; `3e-3` and `1e-3` are too weak.
  Without the normal-share cutoff, rows on every weak direction (the shape
  directions too) held the fit off the free boundary: on an X-point design B.n
  fell from 5.1e-4 to 2.7e-4 once they were removed.
- `label_weight=0` gives the fit without rows. `labelling="normal_subspace"`
  (alias `"hard"`) is the exact gauge alternative: the boundary varies only in
  the exact 3D-normal complement of the tangential reparametrization modes,
  with the reference moved to the fit at every accepted point and periodic
  full-mode gauge resets (`vmex.core.freeboundary_normal_subspace`).
- For a single solve the weight changes little. W7-X in its 50 non-planar coils
  at 5.4 % beta, 10 x 10 modes: B.n/|B| rms 1.05e-3 and iota 0.842 / 0.855 /
  0.936 (axis / mid / edge) with no label rows, and with `flat_arc` at weight
  `1e-1` and at `1e-3`.
- `equal_arc` keeps its weight `1e-3`: its rows ask for an absolute target,
  equal arc length, and do not vanish at the fit.
