"""Single-stage optimization at the three-term free boundary (:class:`ThreeTermsFreeBoundaryProblem`).

The problem gives a loss and constraint rows of coils and plasma parameters, with their design gradients.  A trial is
the boundary fit of its design, polished to its root.  It is a solution when every interface residual is within
``boundary_max_residual``.  How a trial is fitted, polished and differentiated, and how far SLSQP may step, are the
settings of :class:`ThreeTermsMethod`; its defaults are the method validated on QA, QH, QI, X-point and tokamak-start
cases at 8 x 8 to 12 x 12 modes.

Terms:

- Label rows: rows that hold the boundary's poloidal labelling along the fit's nearly flat tangential directions
  (the tangential hold: ``labelling="flat_arc"``, the default, at its weight 3e-2 and normal-share cutoff 0.1; see
  :data:`~vmex.core.freeboundary_three_terms.LABEL_WEIGHTS`).  ``label_weight=0`` has none;
  ``labelling="normal_subspace"`` (alias ``"hard"``) has none either and fits normal-subspace displacements only
  (:mod:`vmex.core.freeboundary_normal_subspace`).
- Follow: the label rows are set again at every accepted point (and by the Gauss-Newton polish at every one of its
  rounds), where they vanish.  A trial's fit starts under the accepted point's rows.
- Anchor: the last linearized point, normally the last accepted one.  Its Jacobian starts the next trials' fits, and
  its first-order response predicts their boundary.
- Polish: before its values are used, every trial's warm fit is converged to its root (``polish``): the trial is
  then a function of the design alone, its Jacobian is the one at the fit, as the gradient needs, and a trial at the
  accepted design returns the accepted fit.

One optimization step:

1. Trial (``_solve``).  Reject it unsolved outside the trust box.  Predict the boundary to first order from the
   anchor, seed the equilibria from the anchor's certified state, fit under the accepted point's label rows with the
   anchor's Jacobian, and polish (``_fit_jacobian``).  Reject a trial whose constraint rows land beyond their linear
   model (:mod:`vmex.core.freeboundary_three_terms_steps`).
2. Gradient (``_linearize``).  Differentiate every row at the polished fit by the implicit function theorem
   (``gradient``) and make the point the anchor.
3. Accept (``accept_x``).  Update the trust region, set the label rows again at the accepted fit (or move the
   normal-subspace gauge's reference there), and clear the anchor.  No value of the point changes.

Without an anchor a fit starts from ``boundary_start``, or from the deck's boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re

import numpy as np

import jax
import jax.numpy as jnp

from .errors import TrialRejectedError, VmecError
from . import freeboundary_normal_subspace as _normal_subspace
from .freeboundary_three_terms import BoundaryResidual, ThreeTermsConfig, ThreeTermsModel
from .freeboundary_three_terms_gradient import exact_linearize
from .freeboundary_three_terms_polish import cold_fit_in_rounds, hybrid_polish
from .freeboundary_three_terms_steps import TrustRegion
from .printing import emit_flushed
from .problem import FunctionProblem

#: The Gauss-Newton polish (``polish="gauss_newton"``): rounds of a fresh Jacobian at the fit and the fit continued
#: from it, until a round takes no step.  It converges the fit to its root to the relative tolerance ``polish_tol``: a
#: round is converged when its Gauss-Newton step predicts a gain below it, and a step is taken only if it gains at least
#: that much.  A trial fit stops earlier (at 1 - LM_SLOW_COST, in a shallow valley along the fit's weak directions),
#: and a loose polish stops at a point that depends on the algorithm: on a QA state at 8 x 8 modes a polish to 1e-3
#: ended 0.3 % (without Broyden updates) and 4 % (with them) from the root in the objective, a polish to 1e-6 within
#: 2e-4 of a polish to 1e-9.  With ``flat_arc`` label rows each round first sets them at its start (follow).
#: GRADIENT_POLISH_ROUNDS only guards against a polish that never ends.
GRADIENT_POLISH_ROUNDS = 100
#: How a polish ends when it could not converge its fit (``ThreeTermsMethod.reject_unconverged`` rejects such a trial):
#: its rounds ran out while it still moved, or its linear algebra failed.
UNCONVERGED_POLISH = ("capped", "linear algebra failed")


@dataclass(frozen=True)
class ThreeTermsMethod:
    """How :class:`ThreeTermsFreeBoundaryProblem` fits, polishes and differentiates its trials, and steps.

    The defaults are the validated method (runs from a tokamak start at 8 x 8 modes; QA, QH, QI-W7X, X-point and pwO
    at 8 x 8 and 12 x 12 modes).  :meth:`gauss_newton` is the earlier, simpler method: a Gauss-Newton polish
    and gradient and no step control.

    Gradient and starts
        ``gradient``: ``"exact"`` (:mod:`vmex.core.freeboundary_three_terms_gradient`: the implicit-function gradient
        of the converged fit with its curvature on the weak subspace; 0.03-0.2 % against converged trials where
        Gauss-Newton is off by 3.6-14.6 %) or ``"gauss_newton"``.  ``curvature_tau``, ``curvature_kmax``,
        ``curvature_eps``: the weak subspace (scaled singular values below ``tau`` of the largest, at most ``kmax``)
        and the probes' ESS-relative step.  ``curvature_every``: the curvature is measured at every such gradient
        point and reused in between.  ``predicted_probes``: probe states are first-order predictions, no
        equilibrium solves.  ``exact_starts``: trials start at the exact first-order prediction, the mixed term
        included (1-5 polish rounds a trial against 21-31 from Gauss-Newton starts).  ``noise_from_fit``: the
        valley noise from the fit's measured distance to its root rather than the nominal gate
        (:mod:`vmex.core.freeboundary_three_terms_gradient`).
    Polish
        ``polish``: ``"hybrid"`` (:mod:`vmex.core.freeboundary_three_terms_polish`: preconditioned LSQR rounds on
        exact Jacobian products, then one exact Jacobian and finishing fits) or ``"gauss_newton"`` (fresh-Jacobian
        rounds to ``polish_tol``).  The hybrid polish ends when the boundary error ``(B.n, p, K)`` changed by less
        than the gate in ``gate_rounds`` rounds: ``seed_gate`` for the seed (or restart) point, ``trial_gate`` for
        the trials (a trial then stays at its prediction unless a real correction is needed; the gate also scales
        the valley noise).  ``hybrid_*``: its rounds, Krylov basis, preconditioner refreshes and finishing fits.
        ``reject_unconverged`` (on by default): a trial whose polish could not converge its fit (its rounds ran out
        while it still moved, or its linear algebra failed; :data:`UNCONVERGED_POLISH`) is rejected, so every
        accepted point is a converged free boundary.  This is the acceptance test of a trial; the residual cap
        ``boundary_max_residual`` of :meth:`ThreeTermsFreeBoundaryProblem.from_loss` is optional on top of it (a
        converged fit at few modes may keep a sheet current near 1e-3 of |B| from truncation alone).
    Fits
        ``cold_fit``: the fit without a Jacobian (the seed's) as rounds of Levenberg-Marquardt steps on one fresh
        Jacobian each (``"lm_rounds"``, 2-4 times fewer Jacobians) or SciPy's trust region (``"trust_region"``).
        ``refine_reuse``: the certification of a trial's equilibrium reuses the last factorization of the same
        boundary while its state moved by less than this, relative (:func:`vmex.core.implicit.set_refinement_reuse`
        for the model's config; ``None`` refactors every step).
        ``refine_reuse_across``: that reuse extends to a nearby boundary's factorization (on by default): a fit's
        evaluations then refine on the last factorization by Krylov steps (12 x 12 ns51: 0.3-0.4 s against 1.75 s),
        and the fit's Jacobians still factor at their own state.  A full 81-Jacobian fit of a 12 x 12 design took
        2.0 h against 2.9 h, to the same point (objective 1.0556e-4 against 1.0557e-4, B.n 2.37e-5 against
        2.41e-5).
        ``trial_cost_limit``: a trial's fit on the anchor's Jacobian that ends above this multiple of the anchor's
        cost is not near the anchor and continues on a fresh Jacobian.  ``trial_near_seed``: a trial's equilibria
        are seeded from the anchor's certified state; the model's own seed is its latest linearization's and the
        solver's its latest converged solve's, both possibly a rejected trial's far away (a sub-step of 0.1 % of a
        step failed "INITIAL JACOBIAN CHANGED SIGN" from a state 0.36 m off).
    Step control (:mod:`vmex.core.freeboundary_three_terms_steps`)
        ``trust_region``: the box on the scaled design step, between ``trust_min`` and ``trust_max``.
        ``shaping = (violation, box)``: the shaping phase's box while the constraint violation is at least
        ``violation`` (default ``(0.1, 3.0)``; ``None``: no shaping phase).  ``merit``, ``merit_relative``: the constraint-model test.
        ``box_bounds``: hand SLSQP the box as bounds on its step (:meth:`ThreeTermsFreeBoundaryProblem.trust_bounds`),
        restarting it after each accepted step around the new point: ``"shaping"`` during the shaping phase,
        ``"always"`` throughout, ``None`` (default) never.  Without them SLSQP proposes the step its linearized
        constraints ask for (a tokamak start's vacuum-iota floor: 3 to 80 boxes), the box rejects it unsolved, and
        SLSQP's line search cuts it tenfold until inside: the accepted step was a hundredth of the proposal, 0.03 to
        0.08 inside a 0.25 box.  A restart drops SLSQP's quasi-Newton Hessian.  From a tokamak start (8 x 8 ns51)
        the bounds took full 0.25 steps, vacuum iota 0.0002 -> 0.044 -> 0.052 -> 0.236, but lost the free boundary
        and Mercier stability by step 3 (B.n 2.9e-3, DMerc -2.7); at the default shaping box (3.0) they gained
        nothing over no bounds (0.030/0.066 against 0.021/0.067 in two steps): off by default.
    Gauge (``labelling="normal_subspace"``)
        ``relabel_every``, ``relabel_ftol``, ``relabel_max_nfev``, ``relabel_rounds``: every ``relabel_every``
        accepted steps (0: never) the accepted point is fitted in every Fourier mode to its gauge-free root and the
        gauge moved there (:func:`~vmex.core.freeboundary_normal_subspace.relabel`).  ``relabel_boundary_only``:
        with a self-consistent current the current is held during the re-label (the point is then polished).
        ``relabel_restart``: a re-label that changes any value by more than this (relative) restarts SLSQP from the
        point, whose line search would otherwise compare its trials with the values before the re-label.  The
        re-label runs to the converged checks' standard (80 rounds of 40 evaluations at most, ``relabel_ftol``): its
        values keep moving as long as its cost falls (a 12 x 12 ns51 design: the objective rose 3.7 % in the last
        2.5 h of a 3 h fit; in another run four re-labels moved it 56 %), so every accepted point is a converged
        one.
        ``relabel_values_rtol``, ``relabel_values_rounds``: the re-label also ends once its values have converged: B.n,
        p, K, the objective and every constraint value have each changed by at most ``relabel_values_rtol`` (relative)
        per round over the last ``relabel_values_rounds`` rounds (None: off; the stop reason reads ``"values converged
        at 1e-03"``). The boundary error then matches a fully converged re-label to 0.2 % (12 x 12 A/B). A warm 12 x 12
        re-label otherwise ran 35 more rounds (75 min) in the labelling valley's tail for B.n unchanged to four digits,
        values within 7.7e-6 and the objective -0.8 %; on the logs of full gauge-free fits (12 x 12 to 20 x 20, cold and
        warm) the rule at 1e-3 over 3 rounds never stopped a fit still converging (B.n or the objective moving 0.1-2 % a
        round), and where it stopped, B.n moved at most 0.3 % and the objective 0.6 % in the rounds it saved.
        ``relabel_reuse_jacobian``: the re-label's first Jacobian (every Fourier coordinate, at the accepted fit) is
        the accepted trial's Jacobian in the gauge plus the gauge's complement directions alone (the gauge is affine,
        so the two together are the full Jacobian; 12 x 12: 229 of 575 columns pushed;
        :func:`~vmex.core.freeboundary_normal_subspace._seed_relabel_jacobian`).
        ``gauge_reset_*``: the earlier threshold-triggered full-mode refit (off by default).
    ``verbose``
        Report each trial's polish, gradient and step control through the problem's ``emit``
        (:meth:`ThreeTermsFreeBoundaryProblem.from_loss`; default :func:`~vmex.core.printing.emit_flushed`).
    """

    gradient: str = "exact"
    polish: str = "hybrid"
    cold_fit: str = "lm_rounds"
    polish_tol: float = 1e-6
    reject_unconverged: bool = True
    seed_gate: float = 1e-3
    trial_gate: float = 1e-2
    gate_rounds: int = 2
    curvature_tau: float = 0.3
    curvature_kmax: int = 128
    curvature_eps: float = 1e-4
    curvature_every: int = 5
    predicted_probes: bool = True
    exact_starts: bool = True
    noise_from_fit: bool = True
    hybrid_rounds: int = 150
    hybrid_krylov_iterations: int = 30
    hybrid_krylov_min: int = 10
    hybrid_krylov_stop: float = 1e-2
    hybrid_svd_cut: float = 1e-8
    hybrid_refresh: float = 0.5
    hybrid_max_refresh: int = 4
    hybrid_finish_rounds: int = 2
    hybrid_finish_nfev: int = 40
    trial_cost_limit: float = 4.0
    trial_near_seed: bool = True
    refine_reuse: float | None = 1e-2
    refine_reuse_across: bool = True
    trust_region: bool = True
    trust_min: float = 1e-2
    trust_max: float = 0.25
    shaping: tuple[float, float] | None = (0.1, 3.0)
    merit: float = 0.1
    merit_relative: bool = True
    gauge_reset_residual: float | None = None
    gauge_reset_label_ratio: float | None = None
    gauge_reset_cooldown: int = 5
    relabel_every: int = 0
    relabel_ftol: float = 1e-8
    relabel_max_nfev: int = 40
    relabel_rounds: int = 80
    relabel_boundary_only: bool = True
    relabel_restart: float = 1e-5
    relabel_values_rtol: float | None = 1e-3
    relabel_values_rounds: int = 3
    relabel_reuse_jacobian: bool = True
    box_bounds: str | None = None
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.gradient not in ("exact", "gauss_newton"):
            raise ValueError(f"gradient must be 'exact' or 'gauss_newton', got {self.gradient!r}")
        if self.polish not in ("hybrid", "gauss_newton"):
            raise ValueError(f"polish must be 'hybrid' or 'gauss_newton', got {self.polish!r}")
        if self.cold_fit not in ("lm_rounds", "trust_region"):
            raise ValueError(f"cold_fit must be 'lm_rounds' or 'trust_region', got {self.cold_fit!r}")
        if not 0.0 < self.trust_min <= self.trust_max:
            raise ValueError("0 < trust_min <= trust_max required")
        if self.shaping is not None and not (len(self.shaping) == 2 and min(self.shaping) > 0.0):
            raise ValueError("shaping must be None or (violation, box), both positive")
        if self.box_bounds not in (None, "shaping", "always"):
            raise ValueError(f"box_bounds must be None, 'shaping' or 'always', got {self.box_bounds!r}")
        if self.relabel_values_rtol is not None and not (self.relabel_values_rtol > 0.0
                                                          and self.relabel_values_rounds >= 1):
            raise ValueError("relabel_values_rtol must be None or positive, with relabel_values_rounds >= 1")

    @classmethod
    def gauss_newton(cls, **changes) -> "ThreeTermsMethod":
        """The earlier method: Gauss-Newton polish and gradient, SciPy's cold fit, no step control, no reuse of the
        certification's factorizations."""
        return replace(cls(gradient="gauss_newton", polish="gauss_newton", cold_fit="trust_region",
                           trial_near_seed=False, refine_reuse=None, refine_reuse_across=False,
                           trust_region=False, merit=0.0), **changes)


def _nonlinear_constraint(values, jacobian, lower, upper, scales):
    """A SciPy ``NonlinearConstraint`` of ``lower <= values(x) <= upper``, rows divided by ``scales``."""
    from scipy.optimize import NonlinearConstraint

    lo, hi, scale = np.broadcast_arrays(np.asarray(lower, dtype=float), np.asarray(upper, dtype=float),
                                        np.asarray(scales, dtype=float))
    if np.any(np.isnan(lo) | np.isnan(hi) | (lo > hi)) or np.any(~np.isfinite(scale) | (scale <= 0)):
        raise ValueError("ordered bounds and finite positive constraint scales required")
    return NonlinearConstraint(lambda x: np.asarray(values(x)) / scale, lo / scale, hi / scale,
                               jac=lambda x: np.asarray(jacobian(x)) / scale[..., None])


class ThreeTermsFreeBoundaryProblem(FunctionProblem):
    """A scalar loss and constraint rows of a design ``x`` at its three-term free boundary, for SLSQP.

    Build with :meth:`from_loss` and pass it to :func:`vmex.core.optimize.minimize` (SLSQP).

    A design ``x`` sets:

    - the external field, through ``field_from_parameters(x)``.  It can be coils, currents or any differentiable
      field.  Coil charts live with the caller, for example in ESSOS.
    - optionally plasma parameters such as PHIEDGE or the current profile, through
      ``plasma_from_parameters(params, x)``, an :class:`~vmex.core.implicit.ImplicitParams` map.

    The rows, in order:

    - row 0, ``loss(state, runtime, x)``;
    - the ``quantities(state, runtime)``;
    - the ``parameter_quantities(state, runtime, x)``;
    - the ``boundary_quantities(rbc, zbs, x)``.  These are functions of the trial's fitted boundary itself, given as
      INDATA arrays (the model's boundary coordinates), such as a coil-plasma clearance.

    Every trial is the K = 0 boundary of the field and plasma parameters of ``x`` (:class:`ThreeTermsModel`).  Its fit
    is warm-started from the first-order prediction of the latest linearized solution.  A trial without a solution
    raises :class:`~vmex.core.errors.TrialRejectedError`.

    A row ``h`` (loss or quantity) has the design gradient of the implicit function theorem of the boundary least
    squares,

        dh/dx = dh/dx|_b - mu^T F_x,   H mu = dh/db,   F = J_b^T r.

    Here ``r`` are the interface rows and ``J_b`` is their Jacobian in the model's coordinates ``b``: the boundary,
    and with ``bootstrap`` the bootstrap current.  ``F_x`` goes through the plasma parameters and the field.  Every
    row's ``dh/db`` and plasma term come from one reverse pass through the equilibrium.  With ``gradient="exact"``
    (the default) ``H`` and ``F_x`` include the rows' curvature times the fit's residual on the fit's weak subspace
    (:mod:`~vmex.core.freeboundary_three_terms_gradient`); the Gauss-Newton form ``H = J_b^T J_b`` leaves it out.
    Nothing recompiles when ``x`` changes.  ``method`` (:class:`ThreeTermsMethod`) holds the settings.

    ``model`` is the :class:`ThreeTermsModel`.  :meth:`boundary_residual` and ``stats`` report progress.  The keys of
    ``stats``:

    - ``trials``: designs tried.  ``failed``: those without a solution.  ``rejection_reasons``: their
      reasons without the numbers, each with its count.
    - ``boundary_evaluations``: equilibrium evaluations of the boundary fits.
    - ``linearizations``: Jacobians taken, for the gradients (their polish rounds included) and inside the fits.
    - ``fit_ftol``, ``fit_stalled``, ``fit_radius``, ``fit_max_nfev``: how the solved trials' fits ended (the
      ``reason`` of the model's fit).  ``fit_as_saved``: a restart's saved boundary taken as it is (saved at the
      model's resolution); ``fit_saved``: one saved at another resolution, polished there.
    - ``label_directions``: directions the label rows hold since they were last set at an accepted point.
      ``label_sets``: times they were set at an accepted point, the seed included (the polish also sets them at the
      start of every round).
    - ``polish_rounds``: polish rounds that moved the fit.  ``polish_capped``: Gauss-Newton polishes still moving
      after ``GRADIENT_POLISH_ROUNDS``.  ``polish_gain``: the last moving Gauss-Newton round's relative cost
      reduction.  ``polish_finish_rounds``, ``polish_preconditioner_refreshes``: the hybrid polish's.
    - ``curvature_evaluations``, ``curvature_directions``: the exact gradient's probes and weak directions.
    """

    @classmethod
    def from_loss(cls, inp, loss, x0, *, field_from_parameters, plasma_from_parameters=None, scales=None, names=None,
                  quantities=(), parameter_quantities=(), boundary_quantities=(), config=None, method=None,
                  boundary_ftol=1e-3, boundary_max_nfev=40, boundary_max_residual=None, boundary_start=None,
                  boundary_start_max_residual=None, emit=emit_flushed):
        """Solve the seed design's free boundary (that of ``x0`` on the deck ``inp``).

        ``config``
            A :class:`~vmex.core.freeboundary_three_terms.ThreeTermsConfig`.  The problem reads its model settings
            (:meth:`~vmex.core.freeboundary_three_terms.ThreeTermsConfig.model_options`: labelling, grid, quadrature,
            bootstrap current), not its standalone solve's (``start``, ``ftol``, ``jacobian_ftol``, ``max_nfev``,
            ``max_residual``): a trial's fit takes the ``boundary_*`` arguments below.
        ``method``
            A :class:`ThreeTermsMethod` (default: its defaults, the validated method).
        ``boundary_ftol``, ``boundary_max_nfev``
            A trial's boundary fit stops at a relative cost change of ``boundary_ftol`` or after ``boundary_max_nfev``
            evaluations.  Each gradient first polishes its trial's fit with its own Jacobian.
        ``boundary_max_residual``
            An optional cap on the trials (``None``, no cap, is the usual choice: a trial is accepted when its fit
            converges, ``ThreeTermsMethod.reject_unconverged``).  When set, a warm fit that ends with any
            :class:`BoundaryResidual` term above it is no solution: the trial tries its next start, or is rejected.
            ``config.max_residual`` caps the trials as the standalone solve's ``success`` is.
        ``boundary_start``
            A run's final WOUT, or a deck.  It gives a fitted boundary and, with ``bootstrap``, its current.  Saved at
            the model's resolution (modes and radial grid), it is the seed design's boundary as it is; saved at
            another (a ladder's next rung), it is polished there and, under the normal-subspace gauge with
            ``relabel_every``, re-labelled to the gauge-free root, as every accepted point is.  It is re-fitted only
            if it misses ``boundary_start_max_residual`` (default ``boundary_max_residual``; a restart on a finer
            grid starts above a trial's cap, and its polish, not a cold fit, brings it down: a 20 x 20 cold fit does
            not fit a 32 GB GPU).  It is also
            the start of the fits before the first gradient.  A WOUT's equilibrium also seeds the seed design's solve,
            because the interior state is not unique to the force tolerance.
        ``emit``
            Where the progress lines of a ``method`` with ``verbose`` go (``print`` that flushes, by default).

        A restart keeps its first run's deck ``inp`` and resumes at its final WOUT.  The deck holds the anchored
        labelling's reference and the quadrature plan's boundary.

        With the labelling ``"flat_arc"`` the label rows are set at the seed's fit and the fit follows the design.
        The label rows are set again at every accepted fit (:meth:`accept_x`), where they vanish, so the labelling
        does not accumulate and accepting a trial changes none of its values.  A trial is its fit under the label
        rows.  With ``"normal_subspace"`` the unknowns are normal displacements of the seed's own fit (or of
        ``boundary_start``'s boundary), the reference moved to the fit at every accepted point.
        """
        functions = (loss, field_from_parameters, *quantities, *parameter_quantities, *boundary_quantities)
        if not all(callable(f) for f in functions) or not (plasma_from_parameters is None
                                                           or callable(plasma_from_parameters)):
            raise TypeError("loss, parameter maps and quantities must be callable")
        if not jax.config.x64_enabled:
            raise ValueError("free-boundary optimization requires JAX_ENABLE_X64=1")
        model = ThreeTermsModel(inp, **(ThreeTermsConfig() if config is None else config).model_options())
        return cls(model, loss, x0, field_from_parameters=field_from_parameters,
                   plasma_from_parameters=plasma_from_parameters, scales=scales, names=names,
                   quantities=tuple(quantities), parameter_quantities=tuple(parameter_quantities),
                   boundary_quantities=tuple(boundary_quantities), method=method, boundary_ftol=boundary_ftol,
                   boundary_max_nfev=boundary_max_nfev, boundary_max_residual=boundary_max_residual,
                   boundary_start_max_residual=boundary_start_max_residual,
                   boundary_start=boundary_start, emit=emit)

    @classmethod
    def from_coils(cls, inp, coils, loss, *, constraints=(), coil_limits=None, current_dofs=(), vary_phiedge=False,
                   plasma_current=None, plasma_current_spline=False, scales=None, config=None, method=None,
                   **solver_options):
        """The single stage of a coil set and the deck ``inp``: the simple entry point.

        ``coils`` (ESSOS coils) and ``inp`` (the plasma) are the seed design.  The design vector is that of a
        :class:`~vmex.core.coil_design.CoilDesign` (``current_dofs``, ``vary_phiedge``, ``plasma_current``,
        ``plasma_current_spline`` and ``scales`` as there): coil shapes, the chosen coil currents and, optionally,
        PHIEDGE and the plasma current profile.  ``problem.design`` is that design (``problem.design.coils_from_x``).

        ``loss(state, runtime)`` is the objective on the trial's free-boundary equilibrium, as in
        :meth:`vmex.core.problem.VmecProblem.from_loss` (a loss with three required positional parameters,
        ``(state, runtime, x)``, also sees the design).
        ``constraints`` are ``(quantity, band)`` pairs, ``quantity(state, runtime)`` a scalar and ``band`` from
        :func:`vmex.optimize.at_least`, :func:`~vmex.optimize.at_most` or :func:`~vmex.optimize.between`; they are
        hard constraints of the optimizer, each scaled by its bound.  ``coil_limits`` (a
        :class:`~vmex.core.coil_design.CoilLimits`) adds its coil rows as a constraint.  :func:`vmex.optimize.minimize`
        then needs only the problem: ``opt.minimize(problem)`` runs SLSQP under these constraints
        (:meth:`default_constraints`).

        ``config``, ``method`` and ``solver_options`` (``boundary_ftol``, ``boundary_max_nfev``,
        ``boundary_max_residual``, ``boundary_start``, ``boundary_start_max_residual``, ``emit``) are those of
        :meth:`from_loss`.
        """
        import inspect

        from .coil_design import CoilDesign, coil_constraint

        design = CoilDesign(coils, current_dofs=current_dofs, scales=scales,
                            phiedge=float(inp.phiedge) if vary_phiedge else None, plasma_current=plasma_current,
                            plasma_current_spline=plasma_current_spline)
        try:  # three required positional parameters: (state, runtime, x)
            required = [p for p in inspect.signature(loss).parameters.values()
                        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
            takes_x = len(required) >= 3
        except (TypeError, ValueError):
            takes_x = False
        objective = loss if takes_x else (lambda state, runtime, x: loss(state, runtime))
        quantities, lower, upper, row_scales = [], [], [], []
        for item in constraints:
            quantity, band = item
            lo = -np.inf if band.lower is None else band.lower
            hi = np.inf if band.upper is None else band.upper
            if np.ndim(lo) or np.ndim(hi):
                raise TypeError("from_coils constraints bound scalar quantities: one (quantity, band) per row")
            finite = [abs(float(v)) for v in (lo, hi) if np.isfinite(v) and v != 0]
            quantities.append(quantity)
            lower.append(float(lo))
            upper.append(float(hi))
            row_scales.append(max(finite) if finite else 1.0)
        problem = cls.from_loss(inp, objective, design.x0, field_from_parameters=design,
                                plasma_from_parameters=design.plasma_from_parameters, scales=design.scales,
                                names=design.dof_names, quantities=tuple(quantities), config=config, method=method,
                                **solver_options)
        problem.design = design
        problem._default_constraints = []
        if quantities:
            problem._default_constraints.append(problem.nonlinear_constraint(lower, upper, scales=row_scales))
        if coil_limits is not None:
            problem._default_constraints.append(
                coil_constraint(lambda x: coil_limits.rows(design.coils_from_x(x))))
        return problem

    def default_constraints(self):
        """The constraints :meth:`from_coils` was given, for :func:`vmex.optimize.minimize` (empty otherwise)."""
        return list(getattr(self, "_default_constraints", []))

    def __init__(self, model, loss, x0, *, field_from_parameters, plasma_from_parameters, scales, names, quantities,
                 parameter_quantities, boundary_quantities=(), method=None, boundary_ftol, boundary_max_nfev,
                 boundary_max_residual=None, boundary_start=None, boundary_start_max_residual=None,
                 emit=emit_flushed):
        im = model._im
        self.model = model
        self.emit = emit
        self.method = ThreeTermsMethod() if method is None else method
        im.set_refinement_reuse(model.cfg, self.method.refine_reuse,
                                across_boundaries=bool(self.method.refine_reuse_across))
        self._gate = self.method.seed_gate  # the hybrid polish's boundary-error gate: the seed's, then the trials'
        self._trust = TrustRegion(self.method) if self.method.trust_region else None
        self._linear = None  # the last linearization: x, values, scaled gradients, valley noise
        self._curvature_memo, self._curvature_count = None, 0
        self._last_exact_jacobian = None  # the hybrid polish's preconditioner
        self._rows_pullback = self._hybrid_pullback = None
        self.field = lambda x: model.labelled(field_from_parameters(x))
        self.boundary_ftol, self.boundary_max_nfev = float(boundary_ftol), int(boundary_max_nfev)
        self.boundary_max_residual = None if boundary_max_residual is None else float(boundary_max_residual)
        self.boundary_start_max_residual = (self.boundary_max_residual if boundary_start_max_residual is None
                                            else float(boundary_start_max_residual))
        x0 = np.asarray(x0, dtype=float)
        params_at = (lambda params, x: params) if plasma_from_parameters is None else plasma_from_parameters
        self._params_at = jax.jit(lambda x: params_at(model.params0, x))
        self._params_at_raw = params_at

        def part(f, with_x):
            def value(state, params, x):
                runtime = im.runtime_from_params(params, model.cfg)
                return jnp.ravel(jnp.asarray(f(state, runtime, x) if with_x else f(state, runtime)))
            return value

        def on_boundary(f):
            return lambda state, params, x: jnp.ravel(jnp.asarray(f(params.rbc, params.zbs, x)))

        parts = (part(loss, True), *(part(f, False) for f in quantities),
                 *(part(f, True) for f in parameter_quantities), *(on_boundary(f) for f in boundary_quantities))

        def rows(state, params, x):
            return jnp.concatenate([f(state, params, x) for f in parts])

        self._rows = jax.jit(rows)
        # The coordinates of x that move plasma parameters: their columns of the interface rows enter the gradient.
        # Structural dependence (a NaN tangent reaches every output that depends on the coordinate, even where its
        # derivative is zero, as x^2 at 0), not a numerical Jacobian at x0.
        base = model.params0
        probes = jnp.where(jnp.eye(x0.size, dtype=bool), jnp.nan, 0.0)
        tangent = jax.vmap(lambda e: jax.jvp(lambda x: params_at(base, x), (jnp.asarray(x0),), (e,))[1])(probes)
        moved = sum(np.any(np.asarray(a).reshape(x0.size, -1) != 0, axis=1) for a in jax.tree.leaves(tangent)
                    if jnp.issubdtype(a.dtype, jnp.inexact))
        self._plasma = np.flatnonzero(moved)
        eye = jnp.eye(x0.size)[self._plasma]
        # The derivatives are those of the forward map, params_at(params0, x), at every x.
        self._plasma_directions = jax.jit(lambda params, x: jax.vmap(lambda e: jax.jvp(
            lambda z: params_at(base, z), (x,), (e,))[1])(eye))
        def pullback(state, mask, params, x, bands):
            """Every row's ``ImplicitParams`` gradient, each through its own function's reverse pass only."""
            sizes = [jax.eval_shape(f, state, params, x).size for f in parts]
            return model.pullback(parts, state, mask, params, tuple(jnp.eye(k) for k in sizes), x, bands=bands)

        self._pullback = jax.jit(pullback)

        self._build_coordinates()
        def direct_jac(state, params, x):
            n_rows = jax.eval_shape(rows, state, params, x).size
            _, vjp_fn = jax.vjp(lambda z: rows(state, params, z), x)
            return jax.lax.map(lambda e: vjp_fn(e)[0], jnp.eye(n_rows), batch_size=model.chunk)
        self._direct = jax.jit(direct_jac)
        self._field_vjp = jax.jit(lambda state, params, x, lam, labels: jax.vjp(
            lambda z: model.rows(state, params, model.labelled(field_from_parameters(z), labels)), x)[1](lam)[0])
        self._field_jvp = jax.jit(lambda state, params, x, dx, labels: jax.jvp(
            lambda z: model.rows(state, params, model.labelled(field_from_parameters(z), labels)), (x,), (dx,))[1])
        self._cache, self._rejections, self._anchor = {}, {}, {}
        self._start, self._start_state, self._start_as_saved = None, None, False
        if boundary_start is not None:
            from .input import VmecInput

            deck = boundary_start
            if not isinstance(boundary_start, VmecInput):  # a WOUT: its state seeds the first solve too
                from .restart import state_from_wout
                from .wout import read_wout

                wout = read_wout(boundary_start) if isinstance(boundary_start, (str, Path)) else boundary_start
                deck, self._start_state = VmecInput.from_wout(wout), state_from_wout(wout, inp=model.fixed)
                saved_ns = int(wout.ns)
            else:
                saved_ns = int(np.asarray(deck.ns_array)[-1])
            fixed = model.fixed
            modes = (int(deck.mpol), int(deck.ntor)) == (int(fixed.mpol), int(fixed.ntor))
            # the saved boundary is a converged free boundary of its own resolution only: at another one (a ladder's
            # next rung) it is fitted like any start (and re-labelled, see below), not taken as it is
            self._start_as_saved = modes and saved_ns == int(np.asarray(fixed.ns_array)[-1])
            if not modes:  # saved at another resolution
                deck = deck.change_resolution(mpol=int(fixed.mpol), ntor=int(fixed.ntor))
            self._start = model.coordinates(deck)
        self._start_key = x0.tobytes()
        if model.normal_subspace and self._start is not None:
            # the reference at the start's own boundary: the saved fit is d = 0, exactly representable
            self._start = _normal_subspace.gauge_at_start(model, self._start)
            self._build_coordinates()
        # Every key the class writes (the class docstring describes them).
        self.stats = dict(trials=0, failed=0, rejection_reasons={}, boundary_evaluations=0, linearizations=0,
                          fit_ftol=0, fit_stalled=0, fit_radius=0, fit_max_nfev=0, fit_as_saved=0,
                          label_directions=0, label_sets=0, gauge_resets=0, relabels=0,
                          polish_rounds=0, polish_capped=0, polish_gain=0.0)
        self.accepted = None  # no accepted point during the seed solve
        if self._solve(x0) is None:
            raise VmecError(f"the seed design has no three-term free boundary: {self._rejections[x0.tobytes()]}")
        self._gate = self.method.trial_gate
        if model.labelling == "flat_arc":  # the seed fit's rows, as at an accepted step (its polish set the same)
            self._set_label_rows(x0)
        if model.normal_subspace and getattr(model, "_normal_subspace", None) is None:
            # the seed was solved and polished without labels: its gauge is frozen here
            _normal_subspace.gauge_at_fit(self, x0)
        self.accepted, self.accepted_step = _AcceptedPoint(x0.copy()), 0
        super().__init__(x0, names=names, scales=scales, fun=self._value, value_and_grad=self._value_gradient,
                         metadata={"holder": {"failed_trials": 0}})
        if (model.normal_subspace and self._start is not None and not self._start_as_saved
                and int(self.method.relabel_every) > 0):
            # a restart at another resolution (a ladder's next rung) starts at the gauge-free root there, as every
            # re-labelled accepted point is: its saved boundary was the root of the other resolution
            _normal_subspace.relabel(self, x0)

    def _count(self, name, amount=1):
        self.stats[name] = self.stats.get(name, 0) + amount

    def _log(self, message):
        if self.method.verbose:
            self.emit(message)

    def _build_coordinates(self):
        """Compile the map of ``ImplicitParams`` cotangents onto the model coordinates and the design.

        Under the normal-subspace gauge, ``(bj, Tj)`` are passed as dynamic JAX array arguments to a single compiled
        function so :func:`~vmex.core.freeboundary_normal_subspace.rebase` never recompiles or leaks XLA executables."""
        model, params_at = self.model, self._params_at_raw
        ns = getattr(model, "_normal_subspace", None)
        if ns is None:
            @jax.jit
            def coordinates(params, b, x, params_bar):
                _, b_vjp = jax.vjp(lambda z: model.with_boundary(params, z), b)
                _, x_vjp = jax.vjp(lambda z: params_at(model.params0, z), x)
                return jax.lax.map(lambda bar: (b_vjp(bar)[0], x_vjp(bar)[0]), params_bar, batch_size=4)

            self._coordinates = coordinates
        else:
            if getattr(self, "_coordinates_ns_jit", None) is None:
                base_wb = ns["base_with_boundary"]

                @jax.jit
                def _coords_ns(params, b, x, params_bar, bj, Tj):
                    nd = Tj.shape[1]
                    _, b_vjp = jax.vjp(lambda z: base_wb(params, jnp.concatenate([bj + Tj @ z[:nd], z[nd:]])), b)
                    _, x_vjp = jax.vjp(lambda z: params_at(model.params0, z), x)
                    return jax.lax.map(lambda bar: (b_vjp(bar)[0], x_vjp(bar)[0]), params_bar, batch_size=4)

                self._coordinates_ns_jit = _coords_ns
            st = ns["state"]
            self._coordinates = lambda params, b, x, params_bar: self._coordinates_ns_jit(
                params, b, x, params_bar, st["bj"], st["Tj"])

    def _record_linearization(self, x, sol, gradients, noise):
        """The linearization at ``x`` the step control reads: values, gradients in scaled coordinates, noise."""
        scales = np.asarray(self.scales, dtype=float) if hasattr(self, "scales") else 1.0
        self._linear = dict(x=np.asarray(x, dtype=float).copy(), values=np.asarray(sol["values"], dtype=float),
                            jacobian=np.asarray(gradients, dtype=float) * scales, noise=noise)

    def _set_label_rows(self, x):
        """Set the model's label rows at ``x``'s fit (cached) and re-solve ``x`` from that fit under it."""
        model, key, xj = self.model, np.asarray(x, dtype=float).tobytes(), jnp.asarray(x)
        sol = self._cache[key]
        # with the plasma columns: the gradient at x reuses this linearization, its label rows swapped
        extra = self._plasma_directions(sol["params"], xj) if self._plasma.size else None
        J = model.linearize(sol["x"], sol["aux"], self.field(xj), extra=extra)[0]  # reused by the gradient
        self.stats["label_directions"] = model.set_label_rows(sol["x"], J)
        self._count("label_sets")
        # x's fit as it is (flat arc's rows vanish there), under the new rows
        sol.pop("gradients", None)
        sol.pop("J", None)
        self._cache, self._rejections, self._anchor = {key: sol}, {}, {}

    def _solve(self, x):
        """The trial at ``x`` (cached): boundary fit, state and values, or ``None`` (the reason in
        ``_rejections``)."""
        key = np.asarray(x, dtype=float).tobytes()
        if key in self._cache:
            return self._cache[key]
        x = np.asarray(x, dtype=float)
        if self._trust is not None and self.accepted is not None:  # outside the trust box: rejected unsolved
            reason = self._trust.outside(x, self.accepted.parameters, np.asarray(self.scales, dtype=float),
                                         self._linear, self._log)
            if reason is not None:
                return self._reject(key, reason)
        self.stats["trials"] += 1
        params, field = self._params_at(jnp.asarray(x)), self.field(jnp.asarray(x))
        if (self.model.labelling == "flat_arc" or self.model.normal_subspace) and not self._anchor and self.accepted is not None:
            # follow: the accepted point's Jacobian starts every trial's fit, whatever the caller asked first
            at = self.accepted.parameters
            self._linearize(at, self._cache[at.tobytes()])
        anchor, starts, J = self._anchor, [self._start], None
        if anchor:  # the anchor's first-order boundary prediction, then the anchor's own boundary
            dx = x - anchor["x"]
            dr = anchor["J_p"] @ dx[self._plasma] + np.asarray(self._field_jvp(
                anchor["state"], anchor["params"], jnp.asarray(anchor["x"]), jnp.asarray(dx), self.model._labels))
            pred = anchor["b"] - anchor["response"] @ dr
            if anchor.get("mixed") is not None:  # the exact gradient's mixed term: it moves the start only
                pred = pred - anchor["mixed"] @ dx
            self._log(f"[trial] predicted boundary change {float(np.max(np.abs(pred - anchor['b']))):.3e}")
            starts, J = [pred, anchor["b"]], anchor["J_b"]
            if self.method.trial_near_seed:
                self._seed_near(anchor["b"], anchor["state"])
        fit, why = None, []  # why: each start's failure, for the rejection reason
        if self._start is not None and key == self._start_key:  # a restart: the saved boundary
            # the model's own cold solve of this boundary must not answer for the saved state (a converged
            # fixed-boundary state keeps the m=1 angle its path left it with, so the two differ at finite resolution)
            for memo in (self.model._im._LAST_SOLVE, self.model._im._LAST_REFINED):
                memo.pop(self.model.cfg, None)
            evaluated = self.model.evaluate(self._start, params, field, seed=self._start_state)
            if evaluated is None:
                why.append("the saved boundary has no certified equilibrium")
            else:
                # as it is at its own resolution; at another one its polish below converges it there
                fit = dict(x=self._start, rows=evaluated[0], aux=evaluated[1], nfev=1,
                           **({"_as_saved": True} if self._start_as_saved else {}))
                if not self._fits(fit, field, self.boundary_start_max_residual):
                    self.stats["boundary_evaluations"] += 1
                    fit = None
                    why.append("the saved boundary is outside boundary_start_max_residual")
        if fit is None:
            for start in starts:
                if anchor:  # the radius the anchor's last polish started with: a trial at the anchor's design
                    self.model._radius = anchor["radius"]  # takes that round's steps again, and stays at its fit
                try:
                    if J is None and self.method.cold_fit == "lm_rounds":
                        fit = cold_fit_in_rounds(self.model, params, field, x0=start, ftol=self.boundary_ftol,
                                                 max_nfev=self.boundary_max_nfev, log=self._log)
                    else:
                        fit = self.model.solve_boundary(
                            params, field, x0=start, jacobian=J, ftol=self.boundary_ftol,
                            max_nfev=self.boundary_max_nfev,
                            target_cost=self.method.trial_cost_limit * anchor["cost"] if anchor else None)
                except (VmecError, RuntimeError) as error:  # no equilibrium on the way: try the next start
                    why.append(str(error))
                    continue
                if not self._fits(fit, field):
                    self.stats["boundary_evaluations"] += fit["nfev"]
                    fit = None  # the fit stalled away from the free boundary: try the next start
                    why.append("the fit stalled outside boundary_max_residual")
                    continue
                break
        if fit is None:
            return self._reject(key, "no three-term free boundary at this design point: " + "; ".join(why))
        self.stats["boundary_evaluations"] += fit["nfev"]
        self.stats["linearizations"] += fit.get("njev", 0)
        # how the fit ended; a saved boundary has no reason (taken as it is, or polished at another resolution)
        self._count(f"fit_{fit.get('reason', 'as_saved' if fit.get('_as_saved') else 'saved')}")
        state, mask, params_b = fit["aux"]
        sol = dict(fit, state=state, mask=mask, params=params_b)
        try:  # the polished fit's values: rows with solves of their own (a vacuum iota, say) can fail here too
            self._fit_jacobian(x, sol)
        except (VmecError, RuntimeError, TrialRejectedError) as error:
            return self._reject(key, str(error))
        if self.method.reject_unconverged and sol.get("polish_end") in UNCONVERGED_POLISH:
            # every accepted point is a converged free boundary: a fit its polish could not converge is no solution
            return self._reject(key, f"the trial's free boundary did not converge (polish: {sol['polish_end']})")
        if not np.all(np.isfinite(sol["values"])):  # a row whose own solve did not converge reports NaN
            return self._reject(key, "a row is not finite at this design point")
        if self._trust is not None and self.accepted is not None:
            reason = self._trust.model_violated(x, sol["values"], self.accepted.parameters,
                                                np.asarray(self.scales, dtype=float), self._linear, self._log)
            if reason is not None:
                return self._reject(key, reason)
        self._cache[key] = sol
        return sol

    def _seed_near(self, b, state):
        """The next equilibrium solves seeded from ``state``, certified at boundary ``b`` (``trial_near_seed``): the
        solver's hot restart from it, the model's first-order prediction only when it was made at ``b``."""
        lin = self.model._linearization
        if lin is not None and not np.array_equal(np.asarray(lin[0]), np.asarray(b)):
            self.model._linearization = None
        self.model._im._HOT_CACHE[self.model.cfg] = state

    def _fits(self, fit, field, limit=False):
        """Every interface residual of ``fit`` within ``limit`` (default ``boundary_max_residual``; ``None``: any)."""
        limit = self.boundary_max_residual if limit is False else limit
        if limit is None:
            return True
        state, _, params_b = fit["aux"]
        residual = self.model.boundary_residual(state, params_b, field)
        return max(residual.normal, residual.pressure, residual.sheet_current) <= limit

    def _reject(self, key, reason):
        self.stats["failed"] += 1
        kind = re.sub(r"[-+]?\d[\d.]*(e[-+]?\d+)?", "#", reason)[:200]  # the reason without its numbers
        self.stats["rejection_reasons"][kind] = self.stats["rejection_reasons"].get(kind, 0) + 1
        self._cache[key], self._rejections[key] = None, reason
        return None

    def _record(self, x):
        x = np.asarray(self._x(x), dtype=float)
        sol = self._solve(x)
        if sol is None:
            self.metadata["holder"]["failed_trials"] += 1
            raise TrialRejectedError(self._rejections[x.tobytes()])
        return sol

    def _fit_jacobian(self, x, sol):
        """``sol``'s Jacobian (cached until its gradients are) once its fit is polished (``method.polish``).

        The record's values become those of the polished state, so a value asked for after its gradient is that
        state's."""
        if "J" in sol:
            return sol["J"]
        if sol.get("_rebased", False) or sol.get("_as_saved", False) or not getattr(self.model, "has_rows", True):
            # After rebase/gauge_at_fit the boundary itself did not move; only the normal-subspace basis changed, so
            # refresh the exact Jacobian directly without running a redundant second polish.  The flag stays until
            # the linearization succeeded: a failed one must not leave the accepted fit to a polish that moves it.
            # A restart's saved boundary is taken as it is (_as_saved): the run that saved it polished it, and a
            # polish here slides it along the fit's flat directions (the restart test's values by 3e-4).
            # A model without rows (a fixed boundary, the current not solved in it) has no fit to polish either.
            xj = jnp.asarray(x)
            field = self.field(xj)
            extra = self._plasma_directions(sol["params"], xj) if self._plasma.size else None
            try:
                J, _, _, aux = self.model.linearize(sol["x"], sol["aux"], field, extra=extra)
            except RuntimeError as error:
                raise TrialRejectedError(str(error)) from error
            sol.pop("_rebased", None)
            sol.pop("_as_saved", None)
            state, mask, params = aux
            sol.update(aux=aux, state=state, mask=mask, params=params,
                       rows=np.asarray(self.model._rows(state, params, field)),
                       values=np.asarray(self._rows(state, params, xj)), J=J)
            sol.setdefault("radius", self.model._radius)
            self._last_exact_jacobian = np.asarray(J)  # the next trials' polish preconditioner, in the new basis
            self.stats["linearizations"] += 1
            return J
        if self.method.polish == "hybrid":
            return hybrid_polish(self, x, sol)
        return self._gauss_newton_polish(x, sol)

    def _gauss_newton_polish(self, x, sol):
        """The Gauss-Newton polish (:data:`GRADIENT_POLISH_ROUNDS`) and the Jacobian at its end."""
        model, xj = self.model, jnp.asarray(x)
        n_fit = model.x0.size  # boundary and bootstrap-current coordinates
        follow, held = model.labelling == "flat_arc", model._labels  # held: the accepted point's rows
        polish_tol = self.method.polish_tol
        tol = min(polish_tol, self.boundary_ftol)  # a tighter boundary_ftol tightens the convergence test

        def linearized():
            field = self.field(xj)  # with the label rows as they are now
            extra = self._plasma_directions(sol["params"], xj) if self._plasma.size else None
            try:
                J, _, _, aux = model.linearize(sol["x"], sol["aux"], field, extra=extra)
            except RuntimeError as error:  # no linearization at this state
                raise TrialRejectedError(str(error)) from error
            state, mask, params = aux
            sol.update(aux=aux, state=state, mask=mask, params=params,
                       rows=np.asarray(model._rows(state, params, field)),
                       values=np.asarray(self._rows(state, params, xj)))
            self.stats["linearizations"] += 1
            return J

        try:
            J = linearized()
            for _ in range(GRADIENT_POLISH_ROUNDS):
                if follow:  # the label rows set at this round's start, where they vanish (the same linearization)
                    model.set_label_rows(sol["x"], J)
                    J = linearized()
                sol["radius"] = model._radius  # the radius this round starts with: the trials near x start with it
                try:  # the fit continued from the Jacobian at the fit, to polish_tol
                    polished = model.solve_boundary(
                        self._params_at(xj), self.field(xj), x0=sol["x"], jacobian=J[:, :n_fit],
                        ftol=tol, max_nfev=self.boundary_max_nfev, slow_cost=1.0 - polish_tol)
                except (VmecError, RuntimeError):  # no polish: the fit's own Jacobian stands
                    break
                self.stats["boundary_evaluations"] += polished["nfev"]
                self.stats["linearizations"] += polished["njev"]
                if np.array_equal(polished["x"], sol["x"]):  # no step on its own Jacobian: J is the fit's, and stays
                    break
                self.stats["polish_gain"] = float(
                    1.0 - (polished["rows"] @ polished["rows"]) / (sol["rows"] @ sol["rows"]))
                sol.update(x=polished["x"], aux=polished["aux"])
                J = linearized()  # the gradient needs the Jacobian at the point it is taken at
                self._count("polish_rounds")
            else:
                self._count("polish_capped")  # still moving after the last round: a trial here may move a little
                sol["polish_end"] = "capped"
        finally:
            if follow and held is not None and model._labels is not held:  # the next trial fits under the
                model._labels, model._last_linearize = held, None  # accepted point's rows
        sol["J"] = J
        return J

    def _linearize(self, x, sol):
        """Every row's design gradient at ``sol`` (cached), at its polished fit (``method.gradient``)."""
        if "gradients" in sol:
            return sol["gradients"]
        if self.method.gradient == "exact":
            return exact_linearize(self, x, sol)
        return self._gauss_newton_linearize(x, sol)

    def _gauss_newton_linearize(self, x, sol):
        """The Gauss-Newton gradient: ``H = J_b^T J_b`` (plus the label rows' own curvature)."""
        model, xj = self.model, jnp.asarray(x)
        n_fit = model.x0.size  # boundary and bootstrap-current coordinates
        J = self._fit_jacobian(x, sol)
        J_b, J_p = J[:, :n_fit], J[:, n_fit:]
        state, params = sol["state"], sol["params"]
        params_bar = self._pullback(state, sol["mask"], params, xj, model.stored_bands(params, state, sol["mask"]))
        G_b, G_x = map(np.asarray, self._coordinates(params, jnp.asarray(sol["x"]), xj, params_bar))
        S = model.label_rows_curvature(sol["x"], params)
        gradients = np.asarray(self._direct(state, params, xj)) + G_x
        # The fit's response db = -response @ dr to a change dr of its rows (implicit function theorem).  The trials
        # near this point predict their boundary with the same matrix, so a trial's first-order change is the
        # gradient's (a different solve, as a minimum-norm least squares, moves the boundary differently along the
        # nearly flat directions, and rows that see them, as the coil-plasma clearance, then disagree with it).
        if S is None:
            Q, R = np.linalg.qr(J_b)
            response = np.linalg.solve(R, Q.T)
        else:  # nonlinear label rows: J^T J + sum g Hess g (their curvature; not the interface rows')
            response = np.linalg.solve(J_b.T @ J_b + S, J_b.T)
        lam = response.T @ G_b.T  # residual-space multipliers, a column per row
        gradients -= np.stack([np.asarray(self._field_vjp(state, params, xj, jnp.asarray(column), model._labels))
                               for column in lam.T])
        gradients[:, self._plasma] -= lam.T @ J_p
        self._anchor = dict(x=np.asarray(x, dtype=float).copy(), b=sol["x"], J_b=J_b, J_p=J_p, response=response,
                            state=state,
                            params=params, cost=0.5 * sol["rows"] @ sol["rows"], radius=sol.get("radius"))
        self._record_linearization(x, sol, gradients, None)
        sol["gradients"] = gradients
        sol.pop("J", None)
        return gradients

    def _value(self, x):
        return float(self._record(x)["values"][0])

    def _value_gradient(self, x):
        sol = self._record(x)
        gradients = self._linearize(x, sol)
        return float(sol["values"][0]), gradients[0].copy()

    def constraint_values(self, x):
        """The quantities' values, in their units."""
        return self._record(x)["values"][1:].copy()

    def constraint_jac(self, x):
        """The quantities' design gradients."""
        return self._linearize(x, self._record(x))[1:].copy()

    def nonlinear_constraint(self, lower, upper, *, scales=1.0):
        """Bound the quantities supplied to ``from_loss``, in their units (the trust region's constraint-model test
        reads these bounds)."""
        if self._trust is not None:
            self._trust.record_bounds(lower, upper, scales)
        return _nonlinear_constraint(self.constraint_values, self.constraint_jac, lower, upper, scales)

    def _box_bounds_active(self):
        """Whether the box goes to SLSQP as bounds now (``method.box_bounds``, at the accepted point's
        linearization)."""
        mode = self.method.box_bounds
        if mode is None or self._trust is None:
            return False
        return mode == "always" or self._trust.shaping_now(self._linear)

    def trust_bounds(self):
        """``(lower, upper)``: the trust box around the accepted point in the design's units, as SLSQP bounds on its
        step (``method.box_bounds``; slightly inside the box, which tests ``<=``), or ``None`` when not in use."""
        if self.accepted is None or not self._box_bounds_active():
            return None
        x, scales = self.accepted.parameters, np.asarray(self.scales, dtype=float)
        box = self._trust.box(self._linear, self._log) * (1.0 - 1e-9)
        return x - box * scales, x + box * scales

    def accept_x(self, x):
        """Promote an evaluated point after the optimizer accepts it and drop the other trials.

        The trust region is updated from the step.  With label rows they are set again at its fit, where they vanish;
        with the normal-subspace gauge its reference moves to the fit: no value of the point changes.  A candidate whose
        trial was rejected (SLSQP can ask for the gradient at one) raises
        :class:`~vmex.core.errors.TrialRejectedError`, which ends that SLSQP run; :func:`vmex.core.optimize.minimize`
        restarts it from the accepted point.  Returns ``True`` when SLSQP must restart from ``x`` (its box bounds
        moved, or a re-label changed the point's values): :class:`vmex.core.optimize.StatefulProblem`."""
        self._restart_optimizer = False
        x = np.asarray(self._x(x), dtype=float)
        key = x.tobytes()
        if key not in self._cache:
            raise ValueError("evaluate the candidate before accepting it")
        if self._cache[key] is None:
            raise TrialRejectedError("the optimizer accepted a rejected candidate: " + self._rejections.get(key, ""))
        if self._trust is not None and self.accepted is not None:
            before = self.accepted.parameters
            previous = self._cache.get(before.tobytes())
            self._trust.accepted_step(before, x, None if previous is None else float(previous["values"][0]),
                                      float(self._cache[key]["values"][0]), np.asarray(self.scales, dtype=float),
                                      self._linear, self._log)
        if self._box_bounds_active():
            self._restart_optimizer = True  # SLSQP's bounds are the box around the accepted point: renew them
        if self.model.labelling == "flat_arc":
            self._set_label_rows(x)
        self.accepted, self.accepted_step = _AcceptedPoint(x.copy()), self.accepted_step + 1
        self._cache = {key: self._cache[key]}
        if self.model.normal_subspace:
            every = int(self.method.relabel_every)
            if every > 0 and self.accepted_step % every == 0 and _normal_subspace.relabel(self, x):
                return self._restart_optimizer  # re-labelled: the reference is the gauge-free root, already rebased
            if not _normal_subspace.maybe_reset_gauge(self, x):
                _normal_subspace.rebase(self, x)
        return self._restart_optimizer

    def label_share(self, x):
        """The label rows' share of ``x``'s boundary-fit cost (0 without label rows, and where they were set)."""
        model = self.model
        if model._labels is None:
            return 0.0
        sol = self._record(x)
        r = np.asarray(model._rows(sol["state"], sol["params"], self.field(jnp.asarray(self._x(x)))))
        g = r[model._n_interface:model._n_interface + model._labels[0].shape[0]]
        return float(g @ g / (r @ r))

    def state(self, x):
        """``(state, params)`` of ``x``'s free boundary (``params`` the ``ImplicitParams`` it was solved at)."""
        sol = self._record(x)
        return sol["state"], sol["params"]

    def state_runtime(self, x):
        """``(state, runtime)`` of ``x``'s free boundary: the arguments of a ``loss(state, runtime)`` or of any
        :mod:`vmex.optimize` objective, evaluated there."""
        state, params = self.state(x)
        return state, self.model._im.runtime_from_params(params, self.model.cfg)

    def boundary_residual(self, x) -> BoundaryResidual:
        """The three interface conditions at ``x``'s free boundary."""
        sol = self._record(x)
        return self.model.boundary_residual(sol["state"], sol["params"], self.field(jnp.asarray(x)))

    def equilibrium_from_x(self, x, *, rtol=1e-6):
        """The free-boundary equilibrium of ``x`` as an ``Equilibrium`` (fixed-boundary solve on its boundary).

        The re-solve starts from the state of ``x`` the optimizer used; if it moves that state by more than ``rtol``
        (largest relative change of any field) a warning reports it, so the returned equilibrium never silently
        differs from the optimizer's.
        """
        from .optimize import solve_equilibrium

        sol = self._record(x)
        eq = solve_equilibrium(self.model._im.input_with_params(self.model.fixed, sol["params"]),
                               initial_state=sol["state"], hot_restart_m0="shift")
        moved = max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))
                          / max(float(np.max(np.abs(np.asarray(b)))), 1e-300))
                    for a, b in zip(jax.tree.leaves(eq.state), jax.tree.leaves(sol["state"])) if np.size(b))
        if not moved <= rtol:
            import warnings

            warnings.warn(f"the reporting re-solve moved the optimizer's state by {moved:.2e} (> {rtol:g})",
                          RuntimeWarning, stacklevel=2)
        return eq

    def close(self):
        """Drop the cached trials but the accepted one."""
        key = self.accepted.parameters.tobytes()
        self._cache = {k: v for k, v in self._cache.items() if k == key}


@dataclass(frozen=True)
class _AcceptedPoint:
    parameters: np.ndarray

