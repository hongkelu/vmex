"""The default method of the three-term single stage (``ThreeTermsMethod``): settings, step control, the exact
gradient's linear algebra and the hybrid polish's Krylov basis (fast), and on the small vacuum free boundary the
exact gradient against re-solved differences, an SLSQP step, and the hard labelling (``full``)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

jax.config.update("jax_enable_x64", True)

import vmex as vj  # noqa: E402
from vmex import optimize as opt  # noqa: E402
from vmex.core.errors import TrialRejectedError  # noqa: E402
from vmex.core.freeboundary_three_terms_gradient import low_rank_hessian, weak_subspace  # noqa: E402
from vmex.core.freeboundary_three_terms_polish import _bidiag_basis  # noqa: E402
from vmex.core.freeboundary_three_terms_problem import ThreeTermsFreeBoundaryProblem, ThreeTermsMethod  # noqa: E402
from vmex.core.freeboundary_three_terms_steps import TrustRegion  # noqa: E402
from tests.test_freeboundary_three_terms import SMALL, _scaled, _small_vacuum, needs_vc  # noqa: E402


def test_method_defaults_and_validation():
    """The defaults are the validated method; ``gauss_newton()`` the earlier one; bad choices raise."""
    method = ThreeTermsMethod()
    assert (method.gradient, method.polish, method.cold_fit) == ("exact", "hybrid", "lm_rounds")
    assert method.trust_region and method.trial_near_seed and (method.seed_gate, method.trial_gate) == (1e-3, 1e-2)
    assert method.shaping == (0.1, 3.0) and ThreeTermsMethod(shaping=None).shaping is None
    assert (method.trust_min, method.trust_max, method.refine_reuse, method.noise_from_fit) == (1e-2, 0.25, 1e-2, True)
    assert method.reject_unconverged  # a trial is accepted when its fit converges
    gn = ThreeTermsMethod.gauss_newton()
    assert (gn.gradient, gn.polish, gn.cold_fit, gn.trust_region, gn.merit, gn.refine_reuse) == (
        "gauss_newton", "gauss_newton", "trust_region", False, 0.0, None)
    assert ThreeTermsMethod.gauss_newton(polish="hybrid").polish == "hybrid"
    for bad in (dict(gradient="newton"), dict(polish="lbfgs"), dict(cold_fit="scipy"),
                dict(trust_min=0.1, trust_max=0.01), dict(shaping=(0.1,))):
        with pytest.raises(ValueError):
            ThreeTermsMethod(**bad)


def test_problem_progress_lines_go_through_emit():
    """``ThreeTermsMethod(verbose=True)`` writes the problem's progress lines through its ``emit`` (``from_loss``'s,
    ``emit_flushed`` by default), and a quiet method writes none."""
    import inspect

    from vmex.core.printing import emit_flushed

    for build in (ThreeTermsFreeBoundaryProblem.from_loss, ThreeTermsFreeBoundaryProblem.__init__):
        assert inspect.signature(build).parameters["emit"].default is emit_flushed
    lines = []
    problem = object.__new__(ThreeTermsFreeBoundaryProblem)
    problem.method, problem.emit = ThreeTermsMethod(verbose=True), lines.append
    problem._log("[trial] predicted boundary change 1.000e-03")
    problem.method = ThreeTermsMethod()
    problem._log("[trial] quiet")
    assert lines == ["[trial] predicted boundary change 1.000e-03"]


def _linear(values, gradients, noise=None, x=(0.0, 0.0)):
    return dict(x=np.asarray(x, dtype=float), values=np.asarray(values, dtype=float),
                jacobian=np.asarray(gradients, dtype=float), noise=None if noise is None else np.asarray(noise))


def test_trust_region_box_grows_shrinks_and_rejects_outside():
    """The box: floor, cap, doubling after a step within 25 % of its prediction, halving after one outside a
    factor 2, and a trial outside it rejected unsolved."""
    trust = TrustRegion(ThreeTermsMethod(trust_min=1e-2, trust_max=0.04))
    scales, at = np.ones(2), np.zeros(2)
    linear = _linear([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
    assert trust.box(linear) == 1e-2
    assert trust.outside([0.005, 0.0], at, scales, linear) is None
    assert "outside the trust box" in trust.outside([0.02, 0.0], at, scales, linear)
    # predicted decrease -g . dx = 0.01; actual 0.01: the box doubles from the larger of box and step
    trust.accepted_step(at, [-0.01, 0.0], 1.0, 0.99, scales, linear)
    assert trust.box(linear) == pytest.approx(0.02)
    trust.accepted_step(np.array([-0.01, 0.0]), [-0.03, 0.0], 0.99, 0.97,
                        scales, _linear([0.99, 0.0], [[1.0, 0.0], [0.0, 1.0]], x=(-0.01, 0.0)))
    assert trust.box(linear) == pytest.approx(0.04)  # capped
    # a step that gained 3x its prediction: halved
    trust.accepted_step(np.array([-0.03, 0.0]), [-0.04, 0.0], 0.97, 0.94, scales,
                        _linear([0.97, 0.0], [[1.0, 0.0], [0.0, 1.0]], x=(-0.03, 0.0)))
    assert trust.box(linear) == pytest.approx(0.02)


def test_trust_region_shaping_and_constraint_model():
    """The shaping box while the violation is large (no constraint-model test there), its cap falling with the
    violation, and a row beyond its linear model by more than ``merit`` of its scale (or of its noise, relative)."""
    trust = TrustRegion(ThreeTermsMethod(trust_min=1e-2, trust_max=0.04, shaping=(0.1, 3.0), merit=0.1))
    trust.record_bounds([0.0], [np.inf], [1.0])
    far = _linear([1.0, -0.5], [[1.0, 0.0], [0.0, 1.0]])  # row 0 violated by 0.5 >= 0.1: shaping
    assert trust.box(far) == pytest.approx(3.0)
    assert trust.model_violated([0.1, 0.0], [1.0, -2.0], np.zeros(2), np.ones(2), far) is None
    near = _linear([1.0, -0.05], [[1.0, 0.0], [0.0, 1.0]], noise=[0.0, 0.5])  # converging: the trust region again
    assert trust.box(near) == pytest.approx(0.04 + (3.0 - 0.04) * 0.5)  # resumed from the shaping box, capped
    trust.radius = 1e-2
    assert trust.box(near) == pytest.approx(1e-2)  # the trust region's own box below the cap
    trust.radius = 10.0
    assert trust.box(near) == pytest.approx(0.04 + (3.0 - 0.04) * 0.5)
    # predicted row value -0.05 + 0.01 = -0.04; actual -0.3: 0.26 beyond the model
    assert trust.model_violated([0.0, 0.01], [1.0, -0.3], np.zeros(2), np.ones(2), near) is not None
    relative = TrustRegion(ThreeTermsMethod(merit=0.1, merit_relative=True, shaping=None))
    relative.record_bounds([0.0], [np.inf], [0.01])
    # scale 0.01, noise 0.5: allowed 0.05 relative to the noise, so an excess of 0.03 passes
    assert relative.model_violated([0.0, 0.01], [1.0, -0.08], np.zeros(2), np.ones(2), near) is None
    strict = TrustRegion(ThreeTermsMethod(merit=0.1, merit_relative=False, shaping=None))
    strict.record_bounds([0.0], [np.inf], [0.01])
    assert strict.model_violated([0.0, 0.01], [1.0, -0.08], np.zeros(2), np.ones(2), near) is not None


def test_curvature_memo_rotates_converging_and_drops_while_shaping():
    """The weak-subspace curvature memo is rotated into a new normal-subspace basis that moved little, dropped where
    it moved (projection leak), and dropped while the trust region is shaping, at the last linearized point or the new
    one."""
    from types import SimpleNamespace

    from vmex.core.freeboundary_normal_subspace import _rotate_curvature_memo

    rng = np.random.default_rng(0)
    Q_old, _ = np.linalg.qr(rng.standard_normal((12, 5)))
    tilt, _ = np.linalg.qr(np.eye(5) + 1e-3 * rng.standard_normal((5, 5)))
    Q_new = Q_old @ tilt  # the same subspace, a slightly rotated basis
    memo = (rng.standard_normal((6, 3)), rng.standard_normal((6, 3)), rng.standard_normal((3, 4)))
    trust = TrustRegion(ThreeTermsMethod(shaping=(0.1, 3.0)))
    trust.record_bounds([0.0], [np.inf], [1.0])
    converging, shaping = np.array([1.0, -0.05]), np.array([1.0, -0.5])  # violation 0.05 < 0.1 <= 0.5

    def problem(linear_values):
        return SimpleNamespace(_curvature_memo=memo, _trust=trust, _linear=dict(values=linear_values))

    p = problem(converging)
    assert _rotate_curvature_memo(p, Q_old, Q_new, values=converging)
    np.testing.assert_allclose(Q_new @ p._curvature_memo[0][:5], Q_old @ memo[0][:5], atol=1e-12)
    np.testing.assert_array_equal(p._curvature_memo[2], memo[2])
    p = problem(converging)
    assert not _rotate_curvature_memo(p, Q_old, np.linalg.qr(rng.standard_normal((12, 5)))[0], values=converging)
    assert p._curvature_memo is None  # the subspace moved
    for last, new in ((shaping, converging), (converging, shaping)):
        p = problem(last)
        assert not _rotate_curvature_memo(p, Q_old, Q_new, values=new)
        assert p._curvature_memo is None  # shaping at either point: the next gradient measures it
    p = SimpleNamespace(_curvature_memo=memo, _trust=None, _linear=None)  # no trust region: never shaping
    assert _rotate_curvature_memo(p, Q_old, Q_new, values=shaping)


def test_relabel_values_change_and_cold_fit_values_converged_stop():
    """The re-label's values measure (the largest per-round relative change of any tracked quantity over the window)
    and cold_fit_in_rounds' ``values_converged`` hook: a fit ends after the round the hook accepts (reason
    ``"values converged"``, no final Jacobian), short of the full fit's cost."""
    from vmex.core.freeboundary_normal_subspace import _largest_round_change
    from vmex.core.freeboundary_three_terms_polish import cold_fit_in_rounds

    history = [[1.0, 2.0], [1.001, 2.0], [1.0015, 2.01], [1.0016, 2.01]]
    assert _largest_round_change(history[:3], 3) == (np.inf, None)
    change, j = _largest_round_change(history, 3)
    assert j == 1 and change == pytest.approx(0.01 / 2.01)

    class Rosenbrock:  # nonlinear rows: a fixed Jacobian stalls, so the fit takes several rounds
        x0, _radius = np.array([-1.2, 1.0]), None

        def evaluate(self, z, params, field):
            z = np.asarray(z, dtype=float)
            return np.array([1.0 - z[0], 10.0 * (z[1] - z[0] ** 2)]), None

        def linearize(self, z, aux, field):
            z = np.asarray(z, dtype=float)
            return np.array([[-1.0, 0.0], [-20.0 * z[0], 10.0]]), None, None, aux

    calls = []

    def values_converged(x, rows, aux):
        calls.append(np.array(x))
        return len(calls) >= 2

    kwargs = dict(ftol=1e-14, jacobian_ftol=1e-14, max_nfev=5, rounds=20)
    fit = cold_fit_in_rounds(Rosenbrock(), None, None, values_converged=values_converged, **kwargs)
    assert fit["reason"] == "values converged" and not fit["converged"] and fit["njev"] == len(calls) == 2
    named = cold_fit_in_rounds(Rosenbrock(), None, None, values_converged=lambda *a: "values converged at 1e-03",
                               **kwargs)
    assert named["reason"] == "values converged at 1e-03"  # the re-label's hook names its tolerance
    full = cold_fit_in_rounds(Rosenbrock(), None, None, **kwargs)
    assert not full["reason"].startswith("values converged") and full["njev"] > 2
    assert full["rows"] @ full["rows"] < fit["rows"] @ fit["rows"]


def test_weak_subspace_and_low_rank_hessian():
    """The weak directions are the scaled Jacobian's small singular directions at unit ESS length, and the
    low-rank Hessian is exact when the measured curvature lies in their span."""
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.standard_normal((8, 5)))
    V, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    J = U @ np.diag([1.0, 0.5, 0.2, 1e-3, 1e-4]) @ V.T
    scale = np.full(5, 2.0)
    W, sv = weak_subspace(J, scale, 0.1, 10)
    assert W.shape == (5, 2) and np.allclose(np.linalg.norm(W / scale[:, None], axis=0), 1.0)
    norms = np.linalg.norm(J, axis=0)
    assert np.allclose(sv, np.linalg.svd(J / norms, compute_uv=False))
    S_true = W @ np.diag([3.0, -1.0]) @ W.T
    H = low_rank_hessian(J, W, S_true @ W)
    np.testing.assert_allclose(H, J.T @ J + S_true, atol=1e-12)


def test_bidiag_basis_solves_the_least_squares():
    """The Golub-Kahan basis (full reorthogonalization) reaches the least-squares solution of a small system,
    and an early stop on a plateau keeps at least ``kmin`` vectors."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((20, 6))
    rhs = rng.standard_normal(20)
    W, Q = _bidiag_basis(lambda v: A @ v, lambda u: A.T @ u, rhs, 7)
    z = np.linalg.lstsq(W, rhs, rcond=None)[0]
    np.testing.assert_allclose(Q @ z, np.linalg.lstsq(A, rhs, rcond=None)[0], atol=1e-10)
    np.testing.assert_allclose(W, A @ Q, atol=1e-10)
    W2, Q2 = _bidiag_basis(lambda v: A @ v, lambda u: A.T @ u, rhs, 7, stop=0.5, kmin=3)
    assert 3 <= Q2.shape[1] <= 7 and np.allclose(W2, A @ Q2)


def _problem(config=None, method=None, **fit):
    """The one-coil-current design on the small vacuum free boundary (aspect ratio, mean iota as a quantity)."""
    inp, field = _small_vacuum()
    return ThreeTermsFreeBoundaryProblem.from_loss(
        inp, lambda state, runtime, x: opt.aspect_ratio(state, runtime), np.zeros(1),
        field_from_parameters=lambda x: _scaled(field, 1 + 0.05 * x[0]), quantities=(opt.mean_iota,),
        config=vj.ThreeTermsConfig(**SMALL) if config is None else config,
        method=ThreeTermsMethod() if method is None else method, **fit)


@needs_vc
@pytest.mark.full
def test_default_method_gradient_matches_resolved_differences_and_steps():
    """The default method (tangential hold, hybrid polish, exact gradient, trust region): the loss gradient and
    the constraint Jacobian against central differences of polished trials, one SLSQP step through ``minimize``,
    and accepting a point changes none of its values."""
    problem = _problem(boundary_ftol=1e-8)
    assert problem.model.labelling == "flat_arc" and problem.model.label_weight == 3e-2
    x0 = problem.x0
    value, grad = problem.value_and_grad(x0)
    jac = problem.constraint_jac(x0)
    assert problem.stats.get("curvature_evaluations", 0) > 0 or problem.stats.get("curvature_directions") == 0
    h = 2e-3  # inside the trust box (1e-2)
    fd = [(problem.fun(x0 + h) - problem.fun(x0 - h)) / (2 * h),
          (problem.constraint_values(x0 + h) - problem.constraint_values(x0 - h)) / (2 * h)]
    np.testing.assert_allclose(grad, fd[0], rtol=2e-3)
    np.testing.assert_allclose(jac[:, 0], fd[1], rtol=2e-3)
    assert problem._solve(x0 + 0.5) is None  # outside the trust box: rejected unsolved
    assert any("trust box" in reason for reason in problem.stats["rejection_reasons"])
    result = opt.minimize(problem, x0=x0, method="SLSQP", options=dict(maxiter=1),
                          constraints=[problem.nonlinear_constraint([0.0], [1.0])])
    assert result.accepted_steps == problem.accepted_step == 1 and result.fun <= value
    x = problem.accepted.parameters
    before = np.r_[problem.fun(x), problem.constraint_values(x)]
    assert max(vars(problem.boundary_residual(x)).values()) < 0.1
    problem.close()
    with pytest.raises(ValueError, match="evaluate the candidate"):
        problem.accept_x(x0 + 0.123)
    np.testing.assert_allclose(np.r_[problem.fun(x), problem.constraint_values(x)], before, rtol=1e-12)


@needs_vc
@pytest.mark.full
def test_accepting_a_rejected_candidate_is_a_rejected_trial():
    """SLSQP can ask for the gradient at a candidate whose trial was rejected: ``accept_x`` raises TrialRejectedError
    (``minimize`` then restarts from the accepted point) instead of an error that ends the run."""
    problem = _problem(method=ThreeTermsMethod(gradient="gauss_newton", polish="gauss_newton"))
    x = problem.x0 + 0.5
    assert problem._solve(x) is None
    with pytest.raises(TrialRejectedError, match="rejected candidate"):
        problem.accept_x(x)
    problem.close()


@needs_vc
@pytest.mark.full
def test_a_trial_whose_polish_does_not_converge_is_rejected(monkeypatch):
    """A trial is accepted when its free boundary converges: a polish that ends without converging (its rounds ran
    out while it still moved) rejects the trial, whatever its residuals, unless ``reject_unconverged`` is off."""
    import vmex.core.freeboundary_three_terms_problem as three_terms_problem

    problem = _problem()
    real = three_terms_problem.hybrid_polish

    def capped(problem_, x, sol):
        J = real(problem_, x, sol)
        sol["polish_end"] = "capped"
        return J

    monkeypatch.setattr(three_terms_problem, "hybrid_polish", capped)
    x0 = problem.x0
    assert problem._solve(x0 + 2e-3) is None
    assert any("did not converge (polish: capped)" in reason for reason in problem.stats["rejection_reasons"])
    problem.method = replace(problem.method, reject_unconverged=False)
    assert problem._solve(x0 + 3e-3) is not None  # the same polish, accepted without the convergence test
    problem.close()


@needs_vc
@pytest.mark.full
def test_normal_subspace_rebase_keeps_the_values_and_gradient_matches():
    """The normal-subspace gauge: exact 3D-normal displacement unknowns about the seed's own fit, a gradient that
    matches re-solved differences, and a rebase at an accepted point that moves neither the boundary nor any value."""
    problem = _problem(config=vj.ThreeTermsConfig(labelling="normal_subspace", **SMALL),
                       method=ThreeTermsMethod(trust_region=False, gauge_reset_residual=None,
                                               gauge_reset_label_ratio=None),
                       boundary_ftol=1e-8)
    model = problem.model
    assert model.normal_subspace and model._normal_subspace is not None
    # the normal-share cut keeps every direction of normal share >= label_normal_share: on this small case all of
    # them, so the gauge may keep the full count
    assert model.n_boundary <= model._normal_subspace["nb_full"]
    assert model._normal_subspace["state"]["cut"]["kept"] == model.n_boundary
    x0 = problem.x0
    _, grad = problem.value_and_grad(x0)
    h = 2e-3
    fd = (problem.fun(x0 + h) - problem.fun(x0 - h)) / (2 * h)
    np.testing.assert_allclose(grad, fd, rtol=5e-3)
    x = x0 + h
    values = np.r_[problem.fun(x), problem.constraint_values(x)]
    boundary = model._normal_subspace["to_b"](problem._cache[x.tobytes()]["x"])
    problem.accept_x(x)
    sol = problem._cache[x.tobytes()]
    np.testing.assert_allclose(sol["x"][:model.n_boundary], 0.0, atol=0.0)  # the reference is the accepted fit
    np.testing.assert_allclose(model._normal_subspace["to_b"](sol["x"]), boundary, rtol=1e-14, atol=1e-14)
    _, grad_after = problem.value_and_grad(x)  # re-linearized directly in the new coordinates (rotated curvature)
    np.testing.assert_allclose(np.r_[problem.fun(x), problem.constraint_values(x)], values, rtol=1e-8)
    fd_after = (problem.fun(x + h) - problem.fun(x - h)) / (2 * h)
    np.testing.assert_allclose(grad_after, fd_after, rtol=5e-3)
    problem.close()


@needs_vc
@pytest.mark.full
def test_normal_subspace_relabel_keeps_the_curvature_and_gradient_matches():
    """A re-label at an accepted point (``relabel_every=1``) rotates the earlier gradient's weak-subspace curvature
    into the re-labelled basis, as a rebase does, so ``curvature_every`` still applies; the next gradient, on that
    curvature, matches re-solved differences."""
    problem = _problem(config=vj.ThreeTermsConfig(labelling="normal_subspace", **SMALL),
                       method=ThreeTermsMethod(trust_region=False, gauge_reset_residual=None,
                                               gauge_reset_label_ratio=None, relabel_every=1),
                       boundary_ftol=1e-8)
    model = problem.model
    x0 = problem.x0
    problem.value_and_grad(x0)  # measures the curvature
    assert problem._curvature_memo is not None and problem.stats.get("curvature_evaluations", 0) > 0
    h = 2e-3
    x = x0 + h
    problem.fun(x)
    problem.accept_x(x)
    assert problem.stats["relabels"] == 1
    sol = problem._cache[x.tobytes()]
    np.testing.assert_allclose(sol["x"][:model.n_boundary], 0.0, atol=0.0)  # the reference is the re-labelled root
    assert problem._curvature_memo is not None  # rotated, not dropped
    assert problem._curvature_count % problem.method.curvature_every  # the next gradient may reuse it
    probes = problem.stats["curvature_evaluations"]
    _, grad_after = problem.value_and_grad(x)
    assert problem.stats["curvature_evaluations"] == probes  # the rotated curvature: no new probes
    fd_after = (problem.fun(x + h) - problem.fun(x - h)) / (2 * h)
    np.testing.assert_allclose(grad_after, fd_after, rtol=5e-3)
    problem.close()


@needs_vc
@pytest.mark.full
def test_a_restart_at_another_resolution_is_polished_and_relabelled():
    """A restart takes a boundary saved at the model's own resolution as it is; one saved at another resolution (a
    ladder's next rung) is no free boundary there, so it is polished and, under the normal-subspace gauge with
    ``relabel_every``, re-labelled: the start is the gauge-free root of the new resolution, as an accepted point is."""
    inp, field = _small_vacuum()
    method = ThreeTermsMethod(trust_region=False, gauge_reset_residual=None, gauge_reset_label_ratio=None,
                              relabel_every=1)

    def build(deck, **fit):
        return ThreeTermsFreeBoundaryProblem.from_loss(
            deck, lambda state, runtime, x: opt.aspect_ratio(state, runtime), np.zeros(1),
            field_from_parameters=lambda x: _scaled(field, 1 + 0.05 * x[0]), quantities=(opt.mean_iota,),
            config=vj.ThreeTermsConfig(labelling="normal_subspace", **SMALL), method=method, boundary_ftol=1e-8,
            **fit)

    first = build(inp)
    wout = first.equilibrium_from_x(first.x0).wout
    same = build(inp, boundary_start=wout)
    assert same.stats.get("fit_as_saved") == 1 and same.stats.get("fit_saved", 0) == 0
    assert same.stats.get("relabels", 0) == 0
    same.close()
    finer = build(inp.change_resolution(mpol=3, ntor=3), boundary_start=wout)
    assert finer.stats.get("fit_saved") == 1 and finer.stats.get("fit_as_saved", 0) == 0
    assert finer.stats["relabels"] == 1
    model, sol = finer.model, finer._cache[finer.x0.tobytes()]
    np.testing.assert_allclose(sol["x"][:model.n_boundary], 0.0, atol=0.0)  # the reference is the re-labelled root
    finer.close()
    first.close()


@needs_vc
@pytest.mark.full
def test_relabel_first_jacobian_from_the_accepted_fit_matches_a_full_linearization(monkeypatch):
    """The re-label's first Jacobian (every Fourier coordinate at the accepted fit) assembled from the accepted
    trial's gauge Jacobian and the gauge's complement directions equals a full linearization there, and so do the
    state responses that seed the round's evaluations."""
    import vmex.core.freeboundary_normal_subspace as ns_module

    config = vj.ThreeTermsConfig(labelling="normal_subspace", label_normal_share=0.5, **SMALL)  # some dropped
    method = ThreeTermsMethod(trust_region=False, gauge_reset_residual=None, gauge_reset_label_ratio=None,
                              relabel_every=1)
    problem = _problem(config=config, method=method, boundary_ftol=1e-8)
    model, x0 = problem.model, problem.x0
    assert model.n_boundary < model._normal_subspace["nb_full"]
    problem.value_and_grad(x0)
    x = x0 + 2e-3
    problem.fun(x)
    seen, seed = {}, ns_module._seed_relabel_jacobian

    def checked(model, old_sol, linearization, T, start, params, field):
        n = seed(model, old_sol, linearization, T, start, params, field)
        seen["n"] = n
        if n is not None:
            memo = model._last_linearize
            J, dz, _, aux = memo[2]
            model._last_linearize = model._linearization = None
            J_direct, dz_direct, _, _ = model.linearize(np.asarray(start, dtype=float), aux, field)
            seen["J"] = float(np.linalg.norm(J - J_direct) / np.linalg.norm(J_direct))
            seen["dz"] = max(float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / max(np.linalg.norm(np.asarray(b)),
                                                                                        1e-300))
                             for a, b in zip(jax.tree.leaves(dz), jax.tree.leaves(dz_direct)))
            model._last_linearize, model._linearization = memo, memo[3]
        return n

    monkeypatch.setattr(ns_module, "_seed_relabel_jacobian", checked)
    problem.accept_x(x)
    assert seen.get("n") is not None and seen["n"] > 0, seen
    assert seen["J"] < 1e-8 and seen["dz"] < 1e-8, seen
    assert problem.stats["relabel_jacobian_reuses"] == 1 and problem.stats["relabels"] == 1
    problem.close()


def test_config_replace_keeps_the_hold_settings():
    """``label_normal_share`` and ``label_weight`` survive ``replace`` and reach the model options."""
    config = replace(vj.ThreeTermsConfig(), label_weight=1e-2, label_normal_share=0.05)
    options = config.model_options()
    assert (options["labelling"], options["label_weight"], options["label_normal_share"]) == ("flat_arc", 1e-2, 0.05)
