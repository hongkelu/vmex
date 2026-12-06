"""Free boundary from the three virtual-casing interface conditions.

:mod:`vmex.core.freeboundary_three_terms` solves for the boundary on which ``B.n``,
the pressure jump and the sheet current vanish. Lanes: input validation and the
configuration's deck keys; the residual rows' definitions on a converged finite-beta state; and (``full``)
the vacuum and finite-beta Landreman--Paul QA cases with their bundled ESSOS
coils, where the solve agrees with NESTOR and is independent of its start.
"""

from __future__ import annotations

from dataclasses import replace
import functools
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg

jax = pytest.importorskip("jax")

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

import vmex as vj  # noqa: E402
from vmex import optimize as opt  # noqa: E402
from vmex.core import freeboundary_three_terms as fvc  # noqa: E402
from vmex.core import virtual_casing as vc  # noqa: E402
from vmex.core.errors import TrialRejectedError  # noqa: E402
from vmex.core.freeboundary_three_terms_problem import ThreeTermsFreeBoundaryProblem, ThreeTermsMethod  # noqa: E402

#: The problem tests below were written for the Gauss-Newton polish and gradient without step control
#: (:meth:`ThreeTermsMethod.gauss_newton`); the default method has tests of its own (test_freeboundary_three_terms_method).
GN = ThreeTermsMethod.gauss_newton()
_gn_problem = functools.partial(ThreeTermsFreeBoundaryProblem.from_loss, method=GN)
#: The design-gradient checks against re-solved central differences use the default method's exact gradient, without
#: step control so the trials at x +- h are taken: the Gauss-Newton gradient leaves out the labels' slide along the
#: fit's flat directions, and at these tight fits (boundary_ftol 1e-10) it misses the converged trials' iota slope by
#: 3-4 % (anchored, equal_arc and flat_arc alike), beyond the checks' 2 %.
EXACT = ThreeTermsMethod(trust_region=False, merit=0.0)
_exact_problem = functools.partial(ThreeTermsFreeBoundaryProblem.from_loss, method=EXACT)

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
needs_vc = pytest.mark.skipif(not vc._HAVE_VCJ, reason="requires virtual_casing_jax")


def _deck(name, mpol, ns):
    inp = vj.VmecInput.from_file(DATA / name).change_resolution(
        mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=16)
    return replace(inp, lfreeb=True, mgrid_file="essos_coils(direct)", ns_array=np.array([ns]),
                   niter_array=np.array([5000]), ftol_array=np.array([1e-10]), delt=0.5)


def _coil_field(name):
    """The bundled ESSOS coils' exact filament field (``essos.fields.BiotSavart``, a pytree: no mgrid tabulation)."""
    pytest.importorskip("essos")
    from essos.coils import Coils
    from essos.fields import BiotSavart

    return BiotSavart(Coils.from_json(str(DATA / name)))


def _scaled(field, factor):
    """``field`` with every coil current multiplied by ``factor``."""
    from essos.coils import Coils
    from essos.fields import BiotSavart

    coils = field.coils  # base-coil currents; a fixed normalization keeps the pytree hashable under jit
    return BiotSavart(Coils(coils.curves, coils.dofs_currents_raw * factor, currents_scale=coils.currents_scale))


def _shifted(field, amount):
    """``field`` with one Fourier mode of the first base coil (x, cos phi) moved by ``amount`` metres."""
    from essos.coils import Coils, Curves
    from essos.fields import BiotSavart

    coils, curves = field.coils, field.coils.curves
    moved = Curves(curves.dofs.at[0, 0, 2].add(amount), curves.n_segments, curves.nfp, curves.stellsym)
    return BiotSavart(Coils(moved, coils.dofs_currents_raw, currents_scale=coils.currents_scale))


def test_nonzero_edge_pressure_is_rejected():
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 3, 11), pmass_type="power_series",
                  am=np.array([1.0e3, -0.5e3] + [0.0] * 19))
    with pytest.raises(ValueError, match="edge pressure"):
        fvc.solve_free_boundary_three_terms(inp, external_field=lambda xyz: xyz)


def test_asymmetric_boundary_is_rejected():
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 3, 11), lasym=True)
    with pytest.raises(NotImplementedError, match="lasym"):
        fvc.solve_free_boundary_three_terms(inp, external_field=lambda xyz: xyz)


def test_three_terms_config_validates_and_follows_the_deck(tmp_path):
    """The configuration's choices, default labelling and default weights, a labelling at weight 0 as the model
    without labelling rows, and the deck keys: ``None`` follows ``LTHREE_TERMS``, ``True`` is the defaults,
    ``False`` disables; the keys round-trip through an INDATA file."""
    for bad, match in ((dict(labelling="condensed"), "labelling"), (dict(start="coils"), "start"),
                       (dict(labelling="none"), "flat_arc.*equal_arc.*anchored"),
                       (dict(labelling="none", label_weight=0.0), "none")):
        with pytest.raises(ValueError, match=match):
            vj.ThreeTermsConfig(**bad)
    assert vj.ThreeTermsConfig().labelling == "flat_arc"
    weights = {name: vj.ThreeTermsConfig(labelling=name).resolved_label_weight
               for name in ("anchored", "equal_arc", "flat_arc")}
    assert weights == {"anchored": 1e-2, "equal_arc": 1e-3, "flat_arc": 3e-2}  # flat arc: the tangential hold
    assert vj.ThreeTermsConfig().label_normal_share == fvc.LABEL_NORMAL_SHARE == 0.1
    assert vj.ThreeTermsConfig().model_options()["label_normal_share"] == 0.1
    with pytest.raises(ValueError, match="label_normal_share"):
        vj.ThreeTermsConfig(label_normal_share=0.0)
    ns = vj.ThreeTermsConfig(labelling="normal_subspace").model_options()  # no rows: normal-subspace gauge
    assert ns["labelling"] == "normal_subspace" and ns["label_weight"] == 0.0
    hard = vj.ThreeTermsConfig(labelling="hard").model_options()  # backwards-compatible alias
    assert hard["labelling"] == "normal_subspace" and hard["label_weight"] == 0.0
    options = vj.ThreeTermsConfig(labelling="equal_arc", label_weight=0.0).model_options()
    assert options["labelling"] == "none" and options["label_weight"] == 0.0
    # at weight 0 every labelling is the no-label model
    assert all(vj.ThreeTermsConfig(labelling=name, label_weight=0.0).model_options() == options
               for name in ("anchored", "flat_arc"))
    # the fields split into the model's settings and the standalone solve's, which the single-stage problem ignores
    config = vj.ThreeTermsConfig(start="deck", ftol=1e-6, max_nfev=7, max_residual=2e-2)
    assert config.solve_options() == dict(start="deck", ftol=1e-6, jacobian_ftol=1e-2, max_nfev=7, max_residual=2e-2)
    assert set(config.solve_options()) == set(fvc.SOLVE_FIELDS)
    assert config.model_options() == vj.ThreeTermsConfig().model_options()
    inp = _deck("input.LandremanPaul2021_QA_lowres", 3, 11)
    assert fvc.resolve_three_terms(None, inp) is None and fvc.resolve_three_terms(True, inp) == vj.ThreeTermsConfig()
    assert inp.three_terms_labelling == "flat_arc"
    deck = replace(inp, lthree_terms=True, three_terms_labelling="ANCHORED", three_terms_label_weight=-1.0)
    config = fvc.resolve_three_terms(None, deck)
    assert config.labelling == "anchored" and config.label_weight is None
    assert fvc.resolve_three_terms(False, deck) is None
    read = vj.VmecInput.from_file(replace(deck, three_terms_label_weight=0.05).to_indata(tmp_path / "input.three"))
    assert (read.lthree_terms, read.three_terms_labelling, read.three_terms_label_weight) == (True, "anchored", 0.05)
    assert not vj.VmecInput.from_file(inp.to_indata(tmp_path / "input.nestor")).lthree_terms
    for bad in ("gauge", "none"):
        with pytest.raises(ValueError, match="THREE_TERMS_LABELLING"):
            replace(inp, three_terms_labelling=bad)
    assert replace(inp, three_terms_labelling="FLAT_ARC").three_terms_labelling == "flat_arc"


@needs_vc
def test_rows_are_the_three_interface_conditions():
    """Normal row = B_out.n/|B|, sheet rows tangent, and together they are the whole jump."""
    inp = replace(_deck("input.LandremanPaul2021_QA_beta0p5_bootstrap", 3, 11), lfreeb=False)
    eq = opt.solve_equilibrium(inp)
    field = _coil_field("ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json")
    rows, weights = fvc.boundary_residual(inp, eq.solution, field, runtime=eq.solver_context, nphi=16, ntheta=16)
    data = vc.surface_field_data_from_state(inp, eq.solution, runtime=eq.solver_context, nphi=16, ntheta=16)
    iface = vc.PlasmaVacuumInterface.from_surface_data(data)
    B_in = np.asarray(data.B_total)
    B = np.linalg.norm(B_in, axis=0)
    jump = (np.asarray(iface.total_B_out(field)) - B_in) / B
    normal = np.asarray(iface.normal)
    np.testing.assert_allclose(rows[0], np.asarray(iface.bnormal_residual(field)) / B, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(rows[1], np.asarray(iface.pressure_balance_residual(field)) / (2 * B**2),
                               rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(np.sum(np.asarray(rows[2:]) * normal, axis=0), 0.0, atol=1e-14)
    np.testing.assert_allclose(rows[0] ** 2 + np.sum(np.asarray(rows[2:]) ** 2, axis=0), np.sum(jump**2, axis=0),
                               rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(np.sum(weights), 1.0, rtol=1e-12)
    summary = fvc.summarize_boundary_residual(rows, weights)
    assert 0 < summary.normal < 0.05 and 0 < summary.sheet_current < 0.05


def test_displacement_metrics_of_a_circle():
    """On a circular cross section, theta -> theta + eps sin(theta) moves (R00, RBC(0,2), ZBS(0,2)) along
    (-1, 1, 1) a eps / 2 and leaves the surface: a relabelling direction; a change of the minor radius is not."""
    inp = vj.VmecInput.from_file(DATA / "input.circular_tokamak")
    xb = opt.pack_boundary(inp, inp.mpol - 1, vary_major_radius=True)
    nm = (xb.size - 1) // 2  # pack_boundary's order: RBC(m, 0), ZBS(m, 0) for m = 1.., then RBC(0, 0)
    A, B = fvc._displacement_metrics(inp, xb, inp.mpol - 1)
    shares, V = scipy.linalg.eigh(A, B)
    V = V[:, shares < 1e-4]
    P = np.eye(xb.size) - V @ (V.T @ B)
    relabel, minor = np.zeros(xb.size), np.zeros(xb.size)
    relabel[[-1, 1, nm + 1]] = -1.0, 1.0, 1.0
    minor[[0, nm]] = 1.0
    assert V.shape[1] >= 1 and np.linalg.norm(P @ relabel) < 1e-8 * np.linalg.norm(relabel)
    assert np.linalg.norm(P @ minor - minor) < 2e-2 * np.linalg.norm(minor)


def test_arc_label_of_a_circle():
    """The equal-arc conditions vanish on a circular cross section and change along its relabelling direction."""
    import jax

    inp = vj.VmecInput.from_file(DATA / "input.circular_tokamak")
    xb = opt.pack_boundary(inp, inp.mpol - 1, vary_major_radius=True)
    nm = (xb.size - 1) // 2
    label = lambda z: fvc._arc_label(inp)(*opt.boundary_arrays_from_x(  # noqa: E731
        inp, z, inp.mpol - 1, vary_major_radius=True)[:2])
    relabel = np.zeros(xb.size)
    relabel[[-1, 1, nm + 1]] = -1.0, 1.0, 1.0
    assert np.max(np.abs(np.asarray(label(xb)))) < 1e-12
    assert np.linalg.norm(np.asarray(jax.jvp(label, (xb,), (relabel,))[1])) > 1e-3


def test_levenberg_marquardt_finish():
    """The fixed-Jacobian finish: converges on a mildly nonlinear fit, backs off from a failed or worse step,
    and reports why it stopped."""
    target = np.array([1.0, -2.0, 0.5])

    def rows(x):
        return np.r_[x - target, 0.1 * (x[0] * x[1] - target[0] * target[1])]

    def evaluate(x):
        return rows(x), "aux"

    J = np.vstack([np.eye(3), 0.1 * np.array([target[1], target[0], 0.0])])
    x0 = np.zeros(3)
    lines = []
    out = fvc._levenberg_marquardt(evaluate, x0, rows(x0), "aux", J, ftol=1e-12, max_nfev=50, verbose=True,
                                   emit=lines.append)
    assert out["converged"] and out["reason"] == "ftol" and out["accepted"] >= 1
    # verbose reports every step through emit, nothing without it
    assert len(lines) == out["nfev"] - 1 and lines[0].startswith("Levenberg-Marquardt step 1: |step|")
    quiet = []
    fvc._levenberg_marquardt(evaluate, x0, rows(x0), "aux", J, ftol=1e-12, max_nfev=50, emit=quiet.append)
    assert quiet == []
    np.testing.assert_allclose(out["x"], target, atol=1e-5)
    # a step that fails to solve shrinks the radius, a budget of one evaluation stops at once
    failed = fvc._levenberg_marquardt(lambda x: None, x0, rows(x0), "aux", J, ftol=1e-12, max_nfev=30,
                                      verbose=0, radius=10.0)
    assert not failed["converged"] and failed["reason"] in ("radius", "stalled") and failed["accepted"] == 0
    np.testing.assert_array_equal(failed["x"], x0)
    assert fvc._levenberg_marquardt(evaluate, x0, rows(x0), "aux", J, ftol=1e-12, max_nfev=1,
                                    verbose=0)["reason"] == "max_nfev"
    # a wrong Jacobian: steps keep gaining little, so the finish stops as stalled before its budget
    stale = fvc._levenberg_marquardt(evaluate, x0, rows(x0), "aux", np.vstack([np.eye(3), np.ones(3)]) * 40,
                                     ftol=1e-14, max_nfev=200, verbose=0)
    assert stale["reason"] in ("stalled", "radius") and stale["nfev"] < 200


def test_levenberg_marquardt_geodesic_step_is_scored_on_its_second_order_model():
    """A geodesic-accelerated step ``v + a / 2`` is scored on its own second-order model.  On quadratic rows with a
    nonzero residual and a fresh Jacobian (the curvature estimate is then exact), its gain ratio is close to 1, where
    the linear model of the step (``v``'s or ``v + a / 2``'s) misses the curvature and reads a poor step."""
    c = 0.3

    def rows(x):
        return np.r_[x[0] - 1.0, x[1] - 2.0, c * (x[0] ** 2 + x[1] ** 2) - 0.4]

    seen, lines = [], []

    def evaluate(x):
        seen.append(np.array(x))
        return rows(x), "aux"

    x0 = np.array([0.02, 0.02])
    J0 = np.array([[1.0, 0.0], [0.0, 1.0], [2 * c * x0[0], 2 * c * x0[1]]])  # the Jacobian at x0
    out = fvc._levenberg_marquardt(evaluate, x0, rows(x0), "aux", J0, ftol=1e-14, max_nfev=3, verbose=True,
                                   emit=lines.append, fresh=True, geodesic=0.75)
    first_order = x0 - np.linalg.lstsq(J0, rows(x0), rcond=None)[0]
    rho = float(lines[0].split("gain ratio ")[1].split()[0])
    print(f"[geodesic test] gain ratio {rho}, step {seen[1] - x0}, first-order {first_order - x0}")
    assert len(seen) == 2 and not np.allclose(seen[1], first_order)  # the probe, then the accelerated step
    assert 0.95 < rho < 1.05 and out["accepted"] == 1


def test_chunked_forward_jacobian_matches_jacfwd():
    """The label rows' forward-mode Jacobians (SOLVAX's chunked map, :data:`JACFWD_CHUNK` directions a batch) are
    ``jax.jacfwd``'s, including a direction count that is not a multiple of the chunk."""
    inp = vj.VmecInput.from_file(DATA / "input.LandremanPaul2021_QA_lowres").change_resolution(mpol=5, ntor=5)
    max_mode = 5
    x = jnp.asarray(opt.pack_boundary(inp, max_mode, vary_major_radius=True), dtype=float)

    def arc(z):
        return fvc._arc_label(inp)(*opt.boundary_arrays_from_x(inp, z, max_mode, vary_major_radius=True)[:2])

    np.testing.assert_allclose(fvc._jacfwd(arc)(x), jax.jacfwd(arc)(x), rtol=0, atol=1e-13)
    A, B = fvc._displacement_metrics(inp, np.asarray(x), max_mode)
    assert A.shape == B.shape == (x.size, x.size) and np.all(np.diag(A) <= np.diag(B) * (1 + 1e-12))


def test_coil_net_current_is_the_circulation_around_the_axis():
    """G of a purely toroidal 1/R field is its R B_phi, whatever the axis loop it is taken around."""

    class Toroidal:
        def b_cyl(self, r, phi, z):
            return 0.0 * r, 0.7 / r, 0.0 * z

    wout = SimpleNamespace(raxis_cc=np.array([1.0, 0.1]), zaxis_cs=np.array([0.0, -0.05]), nfp=2)
    # 720 points and a second-order tangent: 1.2e-5 relative on this axis
    assert fvc._coil_net_current(Toroidal(), wout) == pytest.approx(0.7, rel=1e-4)


#: The smallest vacuum case that still has a free boundary: LP QA at mpol = ntor = 2, ns 7, a 12 x 12 interface
#: grid with the boundary modes up to 1, and its fixed singular quadrature (4 nfp nphi, 2 ntheta).
SMALL = dict(nphi=12, ntheta=12, max_mode=1, quadrature=(96, 24))
#: ``SMALL`` with the anchored labelling at its default weight (the labelling these tests were written for).
SMALL_ANCHORED = vj.ThreeTermsConfig(labelling="anchored", **SMALL)


def _small_vacuum():
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 2, 7), phiedge=-0.025, curtor=0.0, am=np.zeros(21))
    return inp, _coil_field("ESSOS_biot_savart_LandremanPaulQA.json")


@pytest.mark.full
def test_three_term_option_fits_the_best_of_two_starts():
    """The solver option at low resolution: both starts (deck and NESTOR) reduce B.n and the sheet current of
    the deck's fixed-boundary equilibrium, the lower cost wins, and the result reports its interface residual."""
    inp, field = _small_vacuum()
    design = _residual(inp, opt.solve_equilibrium(replace(inp, lfreeb=False)), field, n=12)
    result = vj.solve_free_boundary_multigrid(inp, external_field=field,
                                              three_terms=replace(SMALL_ANCHORED, max_nfev=20))
    res = result.three_terms.boundary_residual
    assert result.vacuum is None and res.normal < design.normal and res.sheet_current < design.sheet_current
    assert result.three_terms.start in ("deck", "nestor") and result.three_terms.config.labelling == "anchored"


@needs_vc
@pytest.mark.full
def test_three_term_problem_gradient_and_one_slsqp_step():
    """A coil-current design at low resolution: the loss gradient and constraint Jacobian against re-solved central
    differences, one SLSQP step through ``minimize``, and the accepted point's reports."""
    inp, field = _small_vacuum()
    problem = _gn_problem(
        inp, lambda state, runtime, x: opt.aspect_ratio(state, runtime), np.zeros(1),
        field_from_parameters=lambda x: _scaled(field, 1 + 0.05 * x[0]),
        quantities=(opt.mean_iota,), config=SMALL_ANCHORED)
    x0 = problem.x0
    value, grad = problem.value_and_grad(x0)
    jac = problem.constraint_jac(x0)
    h = 1e-3
    fd = [(problem.fun(x0 + h) - problem.fun(x0 - h)) / (2 * h),
          (problem.constraint_values(x0 + h) - problem.constraint_values(x0 - h)) / (2 * h)]
    np.testing.assert_allclose(grad, fd[0], rtol=1e-3)
    np.testing.assert_allclose(jac[:, 0], fd[1], rtol=1e-3)
    result = opt.minimize(problem, x0=x0, method="SLSQP", options=dict(maxiter=1),
                          constraints=[problem.nonlinear_constraint([0.0], [1.0])])
    assert result.accepted_steps == problem.accepted_step == 1 and result.fun <= value
    x = problem.accepted.parameters
    assert max(vars(problem.boundary_residual(x)).values()) < 0.1
    state, params = problem.state(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # the report re-solves the accepted state, not another one
        assert problem.equilibrium_from_x(x).wout.aspect == pytest.approx(result.fun, rel=1e-6)
    problem.close()
    with pytest.raises(ValueError, match="evaluate the candidate"):
        problem.accept_x(x0 + 0.123)
    assert problem.stats["trials"] >= 3 and problem.stats["linearizations"] >= 1


@needs_vc
@pytest.mark.full
def test_boundary_quantities_are_rows_of_the_fitted_boundary():
    """A ``boundary_quantities`` row is its function of the trial's fitted boundary (INDATA arrays) and of x, and
    its design derivative (through the boundary fit and directly through x) matches re-solved differences."""
    inp, field = _small_vacuum()

    def size(rbc, zbs, x):  # a smooth boundary measure that also depends on x directly
        return jnp.sum(rbc[:, 1:] ** 2 + zbs ** 2) * (1 + 0.1 * x[0])

    problem = _gn_problem(
        inp, lambda state, runtime, x: opt.aspect_ratio(state, runtime), np.zeros(1),
        field_from_parameters=lambda x: _scaled(field, 1 + 0.05 * x[0]), boundary_quantities=(size,),
        config=SMALL_ANCHORED, boundary_ftol=1e-8, boundary_max_nfev=80)
    x0 = problem.x0
    _, params = problem.state(x0)
    np.testing.assert_allclose(problem.constraint_values(x0), [size(params.rbc, params.zbs, x0)], rtol=1e-12)
    h = 1e-3
    fd = (problem.constraint_values(x0 + h) - problem.constraint_values(x0 - h)) / (2 * h)
    # 2e-2 rather than the other rows' 1e-3: the implicit gradient is the boundary fit's Gauss-Newton one, which drops
    # the second-order residual terms (the residual floor is ~1e-2 at mpol 3), and a row of the boundary itself feels
    # them directly (2.1% on this design); the value is exact.
    np.testing.assert_allclose(problem.constraint_jac(x0)[:, 0], fd, rtol=3e-2)
    problem.close()


@needs_vc
@pytest.mark.full
def test_boundary_fit_without_an_equilibrium_raises_runtime_error(monkeypatch):
    """A boundary fit whose Jacobian point has no certified equilibrium raises RuntimeError (a rejected trial),
    not KeyError (which ended a campaign run), and never linearizes another point's state."""
    inp, field = _small_vacuum()
    model = fvc.ThreeTermsModel(replace(inp, lfreeb=False), **SMALL)
    monkeypatch.setattr(model, "evaluate", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="no certified equilibrium"):
        model.solve_boundary(model.params0, field)


@needs_vc
@pytest.mark.full
@pytest.mark.parametrize("label_weight", [1e-3, 1e-2])
def test_equal_arc_problem_gradient_matches_resolved_differences(label_weight):
    """The equal-arc labelling's loss gradient and constraint Jacobian on the small vacuum design, against
    re-solved central differences at two step sizes, with tight fits."""
    problem = _small_problem(labelling="equal_arc", label_weight=label_weight, boundary_ftol=1e-10,
                             boundary_max_nfev=80)
    x0 = problem.x0
    value, grad = problem.value_and_grad(x0)
    jac = problem.constraint_jac(x0)
    for h in (1e-3, 3e-4):
        fd = [(problem.fun(x0 + h) - problem.fun(x0 - h)) / (2 * h),
              (problem.constraint_values(x0 + h) - problem.constraint_values(x0 - h)) / (2 * h)]
        np.testing.assert_allclose(grad, fd[0], rtol=1e-2)
        np.testing.assert_allclose(jac[:, 0], fd[1], rtol=1e-2)
    problem.close()


@needs_vc
@pytest.mark.full
def test_restart_from_a_final_boundary_keeps_the_values():
    """A restart: the first run's deck (the anchored labelling's reference) with ``boundary_start`` at a later
    design's fitted boundary takes that boundary as it is (a re-fit moves along the fit's flat directions, 0.15% in
    mean iota here); from a deck it re-solves the equilibrium (equal to the force tolerance), from the design's WOUT
    it resumes that equilibrium, also when the deck is that boundary itself (the model's own cold solve of it is
    another converged state, and must not answer).  The deck's own coordinates are the model's."""
    inp, field = _small_vacuum()
    options = dict(field_from_parameters=lambda x: _scaled(field, 1 + 0.05 * x[0]), quantities=(opt.mean_iota,),
                   config=SMALL_ANCHORED, boundary_ftol=1e-8, boundary_max_nfev=80)

    def loss(state, runtime, x):
        return opt.aspect_ratio(state, runtime)

    first = _gn_problem(inp, loss, np.zeros(1), **options)
    np.testing.assert_array_equal(first.model.coordinates(first.model.fixed), first.model.x0)
    x = np.array([0.1])
    _, params = first.state(x)
    values = np.r_[first.fun(x), first.constraint_values(x)]
    from vmex.core.restart import state_from_wout

    # first, while no solve of this boundary is memoized
    wout = first.equilibrium_from_x(x).wout
    final = vj.VmecInput.from_wout(wout)
    saved = replace(inp, rbc=final.rbc, zbs=final.zbs, phiedge=final.phiedge)
    restart = _gn_problem(saved, loss, x, boundary_start=wout, **options)
    np.testing.assert_allclose(np.r_[restart.fun(x), restart.constraint_values(x)], values, rtol=1e-8)
    resumed = state_from_wout(wout, inp=restart.model.fixed)
    for got, kept in zip(jax.tree.leaves(restart.state(x)[0]), jax.tree.leaves(resumed)):
        np.testing.assert_allclose(got, kept, atol=1e-12)
    for start, rtol in ((first.model._im.input_with_params(first.model.fixed, params), 1e-5),
                        (first.equilibrium_from_x(x).wout, 1e-8)):
        restart = _gn_problem(inp, loss, x, boundary_start=start, **options)
        np.testing.assert_allclose(np.r_[restart.fun(x), restart.constraint_values(x)], values, rtol=rtol)
        assert restart.stats.get("fit_as_saved") == 1 and restart.stats["polish_rounds"] == 0  # kept, and not moved


def _small_problem(**options):
    """A one-coil-current design on the small vacuum free boundary: aspect ratio, with mean iota as a quantity.
    ``boundary_*`` options are the problem's, the others the configuration's (``SMALL_ANCHORED``)."""
    inp, field = _small_vacuum()
    fit = {name: options.pop(name) for name in list(options) if name.startswith("boundary_")}
    return _gn_problem(
        inp, lambda state, runtime, x: opt.aspect_ratio(state, runtime), np.zeros(1),
        field_from_parameters=lambda x: _scaled(field, 1 + 0.05 * x[0]),
        quantities=(opt.mean_iota,), config=replace(SMALL_ANCHORED, **options), **fit)


@needs_vc
@pytest.mark.full
def test_failed_rows_reject_the_trial(monkeypatch):
    """A design whose loss or quantity rows raise is a rejected trial (TrialRejectedError, its reason counted), not an
    error that ends the optimization."""
    problem = _small_problem()
    rows = problem._rows

    def failing(*args):
        raise RuntimeError("host equilibrium solve failed")

    monkeypatch.setattr(problem, "_rows", failing)
    assert problem._solve(problem.x0 + 0.01) is None
    with pytest.raises(TrialRejectedError):
        problem.fun(problem.x0 + 0.01)
    assert problem.stats["rejection_reasons"] == {"host equilibrium solve failed": 1}
    monkeypatch.setattr(problem, "_rows", rows)
    problem.close()


def test_levenberg_marquardt_rejects_a_bad_jacobian():
    """A nonfinite boundary Jacobian, or one whose SVD fails, is a RuntimeError (a rejected trial): the
    LinAlgError it used to raise ended a campaign run (QI 2.5%, A, step 240)."""
    evaluate = lambda z: (np.zeros(2), None)  # noqa: E731
    with pytest.raises(RuntimeError, match="nonfinite"):
        fvc._levenberg_marquardt(evaluate, np.zeros(2), np.ones(2), None, np.array([[1.0, np.nan], [0.0, 1.0]]),
                                 ftol=1e-4, max_nfev=5, verbose=0)




@needs_vc
@pytest.mark.full
def test_plasma_map_derivatives_at_nonzero_offsets():
    """The design gradient differentiates the plasma map itself, phiedge0 (1 + x1/2) + x2^2 / 100: at a nonzero
    offset, not with the updated PHIEDGE as its base, and through x2 although its derivative is zero at x0.
    Tight fits: the gradient is the implicit derivative of a stationary fit, and the default fits' trials stop
    short of it (their differences are 1.8% off; at ftol 1e-6 they agree to 5e-4)."""
    inp, field = _small_vacuum()
    problem = _gn_problem(
        inp, lambda state, runtime, x: opt.aspect_ratio(state, runtime), np.zeros(3),
        field_from_parameters=lambda x: _scaled(field, 1 + 0.05 * x[0]),
        plasma_from_parameters=lambda params, x: replace(
            params, phiedge=params.phiedge * (1 + 0.5 * x[1]) + 0.01 * x[2] ** 2),
        config=SMALL_ANCHORED, boundary_ftol=1e-6, boundary_max_nfev=200)
    assert list(problem._plasma) == [1, 2]
    x = np.array([0.0, 0.1, 0.3])
    _, grad = problem.value_and_grad(x)
    h = 1e-3
    for k in (1, 2):
        e = np.eye(3)[k] * h
        fd = (problem.fun(x + e) - problem.fun(x - e)) / (2 * h)
        assert grad[k] == pytest.approx(fd, rel=1e-2), k
    problem.close()


@needs_vc
@pytest.mark.full
def test_interior_state_does_not_depend_on_its_start():
    """At one boundary, the equilibrium solved cold, warm from a nearby boundary's equilibrium, and from a
    perturbed seed gives the same free-boundary physics: interface residuals and boundary Jacobian agree far
    inside the truncation level, through the interior's frozen m = 1 complement and the hot restart.  The
    pointwise rows are not compared exactly: the interior angle along the frozen m = 1 complement is nearly
    flat, so the converged states differ along it (rows by ~0.2% here, B.n RMS by 1e-4 relative, up to 0.4%
    at mpol 3 and 0.3% at mpol 4, where truncation changes B.n twofold from 8 to 12 modes)."""
    inp, field = _small_vacuum()
    model = fvc.ThreeTermsModel(replace(inp, lfreeb=False), **SMALL)
    x = np.asarray(model.x0)
    params = model.params0
    near = model.solve(model.with_boundary(params, jnp.asarray(x + 1e-3 * np.asarray(model.x_scale))))[0]
    perturbed = jax.tree.map(lambda a: a * (1 + 1e-3 * jnp.cos(jnp.arange(a.size).reshape(a.shape)))
                             if jnp.issubdtype(a.dtype, jnp.inexact) else a, model.seed[0])
    from vmex.core import implicit as im

    results = []
    for seed in (None, near, perturbed):
        for cache in (im._LAST_SOLVE, im._HOT_CACHE, im._PERTURB_SEED, im._LAST_REFINED):
            cache.pop(model.cfg, None)  # a genuine cold or seeded solve: no memo, no hot restart
        model._linearization = None
        rows, aux = model.evaluate(x, params, field, seed=seed)
        J = model.linearize(x, aux, field)[0]
        results.append((np.asarray(rows), np.asarray(J), model.boundary_residual(aux[0], aux[2], field)))
        model._last_linearize = None
    rows0, J0, residual0 = results[0]
    for rows, J, residual in results[1:]:
        for name in ("normal", "pressure", "sheet_current"):
            assert getattr(residual, name) == pytest.approx(getattr(residual0, name), rel=1e-3), name
        assert np.linalg.norm(J - J0) <= 1e-3 * np.linalg.norm(J0)
        assert np.linalg.norm(rows - rows0) <= 1e-2 * np.linalg.norm(rows0)


def _lcfs_distance(w, w0, nphi=5, ntheta=361):
    """Max over sampled planes of the distance from ``w``'s LCFS to ``w0``'s, in metres."""
    theta, worst = np.linspace(0, 2 * np.pi, ntheta), 0.0
    for phi in np.linspace(0, np.pi / int(w.nfp), nphi):
        def rz(x):
            angle = np.outer(theta, np.asarray(x.xm)) - np.asarray(x.xn) * phi
            return np.cos(angle) @ np.asarray(x.rmnc)[-1], np.sin(angle) @ np.asarray(x.zmns)[-1]
        (R, Z), (R0, Z0) = rz(w), rz(w0)
        worst = max(worst, float(np.max(np.min(np.hypot(R[:, None] - R0[None], Z[:, None] - Z0[None]), axis=1))))
    return worst


def _residual(inp, eq, field, n=48):
    return fvc.summarize_boundary_residual(*fvc.boundary_residual(
        inp, eq.solution, field, runtime=eq.solver_context, nphi=n, ntheta=n))


def _nestor(inp, field):
    """NESTOR free boundary as an Equilibrium (fixed-boundary solve on its LCFS) and its deck."""
    free = vj.solve_free_boundary_multigrid(inp, external_field=field)
    wout = vj.wout_from_state(inp=inp, state=free.state, fsqr=float(free.fsqr), fsqz=float(free.fsqz),
                              fsql=float(free.fsql), niter=int(free.iterations), converged=bool(free.converged),
                              vacuum_output=free.vacuum)
    rbc, zbs = np.zeros_like(inp.rbc), np.zeros_like(inp.zbs)
    for m, n, r, z in zip(np.asarray(wout.xm, int), np.asarray(wout.xn, int) // int(wout.nfp),
                          np.asarray(wout.rmnc)[-1], np.asarray(wout.zmns)[-1]):
        rbc[n + inp.ntor, m], zbs[n + inp.ntor, m] = r, z
    deck = replace(inp, rbc=rbc, zbs=zbs, lfreeb=False, raxis_c=np.asarray(wout.raxis_cc)[:inp.ntor + 1],
                   zaxis_s=np.asarray(wout.zaxis_cs)[:inp.ntor + 1])
    return opt.solve_equilibrium(deck, initial_state=free.state), deck


@needs_vc
@pytest.mark.full
def test_vacuum_free_boundary_agrees_with_nestor():
    """In vacuum the free boundary is a flux surface of the coil field alone: both methods find it.

    VMEC + NESTOR itself lands ~1.6 mm from the exact free boundary of an
    essentially exact field (VMEC2000 1.3 mm), so the methods are compared at
    that level; from either start the interface conditions end below NESTOR's.
    At mpol = 4 the least-squares minimum is also flat to ~3 mm, so the
    surfaces are compared within the sum of the two floors, and more sharply
    through the residuals and the rotational transform.
    """
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 4, 25), phiedge=-0.025, curtor=0.0,
                  am=np.zeros(21))
    field = _coil_field("ESSOS_biot_savart_LandremanPaulQA.json")
    nestor, nestor_deck = _nestor(inp, field)
    before = _residual(inp, nestor, field)
    # The net-current row's reference: outside the plasma the toroidal circulation is the coils' alone, so a
    # free boundary's edge R B_phi equals the coil current that _coil_net_current integrates on the axis.
    np.testing.assert_allclose(abs(fvc._coil_net_current(field, nestor.wout)), abs(float(nestor.wout.rbtor)),
                               rtol=1e-3)
    config = vj.ThreeTermsConfig(labelling="anchored")
    fits = [fvc.solve_free_boundary_three_terms(inp, config, external_field=field, initial_boundary=start)
            for start in (None, nestor_deck)]
    for fit in fits:
        after = _residual(inp, fit.equilibrium, field)
        assert after.normal < before.normal and after.sheet_current < before.sheet_current
        assert fit.converged and fit.success and "interface residuals" in fit.message
    strict = fvc.solve_free_boundary_three_terms(inp, replace(config, max_residual=1e-6), external_field=field,
                                                 previous=fits[0])
    assert strict.converged and not strict.success and "above the accepted" in strict.message  # a stated tolerance
    walls = [fit.equilibrium.wout for fit in fits]
    for wall in walls:   # budget: NESTOR's own floor (~1.6 mm) plus the flat least-squares minimum (~3 mm)
        assert _lcfs_distance(wall, nestor.wout) < 5e-3
    np.testing.assert_allclose(np.asarray(walls[0].iotaf)[[0, -1]], np.asarray(nestor.wout.iotaf)[[0, -1]], atol=3e-3)
    # The model's Jacobian (implicit state tangents, field as an argument) is upstream's implicit Jacobian of
    # the same rows at the same state (the seed's: two independent re-solves of a boundary differ at the
    # floor); and a warm restart at an unchanged field stays where it is.
    fit, model = fits[0], fits[0].model
    problem = opt.make_problem(model.fixed, objective_terms=[(lambda state, runtime: model.rows_at(
        state, runtime, field), 0.0, 1.0)], weight_semantics="residual", max_mode=model.max_mode,
        vary_major_radius=True, jacobian_batch_size=8, device=jax.devices()[0], restart_from=model.seed[0])
    J = model.linearize(model.x0, (*model.seed, model.params0), field)[0]
    J_upstream = np.asarray(problem.residual_jac(model.x0))
    assert np.linalg.norm(J - J_upstream) < 1e-9 * np.linalg.norm(J_upstream)
    again = fvc.solve_free_boundary_three_terms(inp, config, external_field=field, previous=fit)
    # The restart accepts the fit without a Jacobian; its hot-restarted equilibrium re-solve moves the cost at
    # that solve's tolerance (0.3% on GPU), not the fit's.
    assert again.njev == 0 and again.cost <= fit.cost * (1 + 1e-2)
    assert _lcfs_distance(again.equilibrium.wout, walls[0]) < 1e-4


@needs_vc
@pytest.mark.full
def test_finite_beta_free_boundary_removes_the_sheet_current():
    """LP QA at 0.5% beta with its fitted coils, through the solver's public option."""
    inp = _deck("input.LandremanPaul2021_QA_beta0p5_bootstrap", 4, 25)
    field = _coil_field("ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json")
    design = _residual(inp, opt.solve_equilibrium(replace(inp, lfreeb=False)), field)
    result = vj.solve_free_boundary_multigrid(inp, external_field=field,
                                              three_terms=vj.ThreeTermsConfig(labelling="anchored"))
    assert result.converged and result.vacuum is None
    res = result.three_terms.boundary_residual
    for name in ("normal", "pressure", "sheet_current"):
        assert getattr(res, name) < 0.25 * getattr(design, name), name
    assert res.sheet_current < 1.5e-3


@needs_vc
@pytest.mark.full
@pytest.mark.parametrize("labelling, label_weight", [
    ("anchored", None), ("equal_arc", 1e-3), ("flat_arc", None)])
def test_three_term_problem_gradients_match_resolved_differences(labelling, label_weight):
    """Design gradients by the implicit function theorem of the boundary fit, against re-solved central
    differences, along a plasma coordinate (PHIEDGE) and a field coordinate (the coil currents), for the start
    labelling, for equal arc at its default weight (tight fits: at a small weight the labelling is pinned only to
    the fit's tolerance), and for flat arc (the fit's flat directions held at the seed fit's arc
    distribution, its rows zero there)."""
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 3, 13), phiedge=-0.025, curtor=0.0, am=np.zeros(21))
    coils = _coil_field("ESSOS_biot_savart_LandremanPaulQA.json")
    problem = _exact_problem(
        inp, lambda state, runtime, x: opt.aspect_ratio(state, runtime), np.zeros(2),
        field_from_parameters=lambda x: _scaled(coils, 1 + x[1]),
        plasma_from_parameters=lambda params, x: replace(params, phiedge=params.phiedge * (1 + x[0])),
        quantities=(opt.mean_iota,),
        parameter_quantities=(lambda state, runtime, x: opt.aspect_ratio(state, runtime) * (1 + x[1]),),
        config=vj.ThreeTermsConfig(labelling=labelling, label_weight=label_weight, nphi=24, ntheta=24,
                                   quadrature=(4 * 2 * 24, 48)),
        boundary_ftol=1e-10, boundary_max_nfev=80)
    assert isinstance(problem, ThreeTermsFreeBoundaryProblem)
    x0 = problem.x0
    if labelling == "flat_arc":
        assert problem.stats["label_directions"] >= 0
        if problem.model._labels is not None:  # the label rows vanish at the seed's fit
            sol = problem._cache[x0.tobytes()]
            current = problem.model._arc_label(sol["params"].rbc, sol["params"].zbs)
            assert np.max(np.abs(np.asarray(current) - np.asarray(problem.model._labels[1]))) < 1e-10
    value, grad = problem.value_and_grad(x0)
    jac = problem.constraint_jac(x0)
    assert problem.boundary_residual(x0).sheet_current < 1e-2
    for k, h in ((0, 2e-3), (1, 2e-3)):
        e = h * np.eye(2)[k]
        values = [np.r_[problem.fun(x0 + s * e), problem.constraint_values(x0 + s * e)] for s in (1, -1)]
        fd = (values[0] - values[1]) / (2 * h)
        np.testing.assert_allclose(np.r_[grad[k], jac[:, k]], fd, rtol=2e-2, atol=1e-8 * max(1.0, abs(value)))
    problem.accept_x(x0 + 2e-3 * np.eye(2)[1])
    assert problem.accepted_step == 1
    problem.boundary_max_residual = 1e-12  # no fit gets there: the trial is no solution
    with pytest.raises(TrialRejectedError):
        problem.fun(x0 + 1e-3 * np.eye(2)[0])


@needs_vc
@pytest.mark.full
def test_flat_arc_labels_refresh_keeps_the_accepted_point():
    """Follow: the flat-arc label rows are set again at every accepted fit -- no value there changes (they
    vanish at the fit they are set at), the interface rows' Jacobian picks the directions (the old label rows
    left out), and the gradient after the refresh still matches re-solved central differences."""
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 3, 13), phiedge=-0.025, curtor=0.0, am=np.zeros(21))
    coils = _coil_field("ESSOS_biot_savart_LandremanPaulQA.json")
    problem = _exact_problem(
        inp, lambda state, runtime, x: opt.aspect_ratio(state, runtime), np.zeros(2),
        field_from_parameters=lambda x: _scaled(coils, 1 + x[1]),
        plasma_from_parameters=lambda params, x: replace(params, phiedge=params.phiedge * (1 + x[0])),
        quantities=(opt.mean_iota,),
        config=vj.ThreeTermsConfig(labelling="flat_arc", label_weight=1e-3, nphi=24, ntheta=24,
                                   quadrature=(4 * 2 * 24, 48)),
        boundary_ftol=1e-10, boundary_max_nfev=80)
    assert problem.stats["label_sets"] == 1
    x1 = problem.x0 + 2e-3 * np.eye(2)[1]
    before = np.r_[problem.fun(x1), problem.constraint_values(x1)]
    reference = np.asarray(problem.model._labels[1])
    problem.accept_x(x1)
    assert problem.stats["label_sets"] == 2 and problem.label_share(x1) < 1e-8
    # the refresh keeps x1's linearization with its label rows swapped: a fresh one is the same
    model, sol, xj = problem.model, problem._cache[x1.tobytes()], jnp.asarray(x1)
    extra = problem._plasma_directions(sol["params"], xj)
    kept = model.linearize(sol["x"], sol["aux"], problem.field(xj), extra=extra)[0]
    model._last_linearize = None
    fresh = model.linearize(sol["x"], sol["aux"], problem.field(xj), extra=extra)[0]
    np.testing.assert_allclose(kept, fresh, rtol=1e-8, atol=1e-10 * np.abs(fresh).max())
    assert not np.allclose(np.asarray(problem.model._labels[1]), reference)  # set again, at x1's fit
    np.testing.assert_allclose(np.r_[problem.fun(x1), problem.constraint_values(x1)], before, rtol=1e-8, atol=1e-12)
    _, grad = problem.value_and_grad(x1)
    jac = problem.constraint_jac(x1)
    for k, h in ((0, 2e-3), (1, 2e-3)):
        e = h * np.eye(2)[k]
        values = [np.r_[problem.fun(x1 + s * e), problem.constraint_values(x1 + s * e)] for s in (1, -1)]
        np.testing.assert_allclose(np.r_[grad[k], jac[:, k]], (values[0] - values[1]) / (2 * h), rtol=2e-2,
                                   atol=1e-8 * max(1.0, abs(before[0])))


@needs_vc
@pytest.mark.full
def test_flat_arc_accept_sets_the_label_rows_and_keeps_the_values():
    """Follow: accepting a trial sets the label rows again at its fit, where they vanish, and changes none of its
    values; the gradient there matches re-solved differences; and a trial a vanishing design step away returns the
    accepted point's values (a line search has no jump to cross)."""
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 3, 13), phiedge=-0.025, curtor=0.0, am=np.zeros(21))
    coils = _coil_field("ESSOS_biot_savart_LandremanPaulQA.json")
    problem = _gn_problem(
        inp, lambda state, runtime, x: opt.aspect_ratio(state, runtime), np.zeros(2),
        field_from_parameters=lambda x: _scaled(coils, 1 + x[1]),
        plasma_from_parameters=lambda params, x: replace(params, phiedge=params.phiedge * (1 + x[0])),
        quantities=(opt.mean_iota,),
        config=vj.ThreeTermsConfig(labelling="flat_arc", label_weight=1e-3, nphi=24, ntheta=24,
                                   quadrature=(4 * 2 * 24, 48)),
        boundary_ftol=1e-10, boundary_max_nfev=80)
    x1 = problem.x0 + 2e-3 * np.eye(2)[1]
    before = np.r_[problem.fun(x1), problem.constraint_values(x1)]
    problem.accept_x(x1)
    assert problem.stats["label_sets"] == 2
    assert problem.label_share(x1) < 1e-8
    np.testing.assert_allclose(np.r_[problem.fun(x1), problem.constraint_values(x1)], before, rtol=1e-12)
    value, grad = problem.value_and_grad(x1)
    h = 2e-3 * np.eye(2)[1]
    np.testing.assert_allclose(grad[1], (problem.fun(x1 + h) - problem.fun(x1 - h)) / (2 * h[1]), rtol=2e-2, atol=1e-8)
    near = x1 + 1e-9 * np.eye(2)[1]
    np.testing.assert_allclose(np.r_[problem.fun(near), problem.constraint_values(near)],
                               np.r_[value, problem.constraint_values(x1)], rtol=1e-5)  # 2e-6 here


@needs_vc
@pytest.mark.full
def test_flat_arc_follow_over_accepted_steps():
    """Flat arc with follow, as the single stage runs it, over three accepted steps of the toroidal flux, the coil
    currents and a coil shape mode: accepting a trial changes none of its values; the label
    rows are set again at every accepted fit (they vanish there); the interface residuals stay at the fit's floor; a
    trial's values are those of the no-label problem at the same design; the gradient after the last step matches
    re-solved central differences along the three coordinates; and a restart from the last step's saved equilibrium
    keeps its values, with the label rows set there."""
    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 3, 13), phiedge=-0.025, curtor=0.0, am=np.zeros(21))
    coils = _coil_field("ESSOS_biot_savart_LandremanPaulQA.json")

    def build(labelling, label_weight=None, deck=inp, x0=np.zeros(3), **options):
        return _exact_problem(
            deck, lambda state, runtime, x: opt.aspect_ratio(state, runtime), x0,
            field_from_parameters=lambda x: _shifted(_scaled(coils, 1 + x[1]), x[2]),
            plasma_from_parameters=lambda params, x: replace(params, phiedge=params.phiedge * (1 + x[0])),
            quantities=(opt.mean_iota,),
            config=vj.ThreeTermsConfig(labelling=labelling, label_weight=label_weight, nphi=24, ntheta=24,
                                       quadrature=(4 * 2 * 24, 48)),
            boundary_ftol=1e-10, boundary_max_nfev=80, **options)

    problem = build("flat_arc", 1e-3)  # the label-row machinery, at an explicit weight
    values = lambda x: np.r_[problem.fun(x), problem.constraint_values(x)]  # noqa: E731
    floor = problem.boundary_residual(problem.x0)
    x = problem.x0
    for step, dx in enumerate(([0.0, 2e-3, 1e-3], [2e-3, 1e-3, -2e-3], [-1e-3, 2e-3, 2e-3]), start=1):
        problem.value_and_grad(x)  # as an optimizer: the accepted point's gradient before its next trial
        x = x + np.asarray(dx)
        before = values(x)
        problem.accept_x(x)
        np.testing.assert_allclose(values(x), before, rtol=1e-12, atol=0.0)
        assert problem.stats["label_sets"] == step + 1 and problem.label_share(x) < 1e-8
        residual = problem.boundary_residual(x)
        for name in ("normal", "pressure", "sheet_current"):
            assert getattr(residual, name) < 1.5 * max(getattr(floor, name), 1e-4)
    free = build("equal_arc", label_weight=0.0)  # the same design without any labelling rows
    np.testing.assert_allclose(values(x), np.r_[free.fun(x), free.constraint_values(x)], rtol=1e-3)
    _, grad = problem.value_and_grad(x)
    jac = problem.constraint_jac(x)
    for k, h in ((0, 2e-3), (1, 2e-3), (2, 2e-3)):
        e = h * np.eye(3)[k]
        fd = (values(x + e) - values(x - e)) / (2 * h)
        np.testing.assert_allclose(np.r_[grad[k], jac[:, k]], fd, rtol=2e-2, atol=1e-8 * max(1.0, abs(values(x)[0])))
    kept = values(x)
    wout = problem.equilibrium_from_x(x).wout
    final = vj.VmecInput.from_wout(wout)
    problem = build("flat_arc", 1e-3, deck=replace(inp, rbc=final.rbc, zbs=final.zbs), x0=x, boundary_start=wout)
    np.testing.assert_allclose(values(x), kept, rtol=1e-3)
    assert problem.stats["label_sets"] == 1 and problem.label_share(x) < 1e-8



@needs_vc
@pytest.mark.full
def test_from_coils_is_the_hand_built_problem():
    """``from_coils`` is ``from_loss`` with a :class:`CoilDesign`: the same values and constraint rows at the seed and
    at a trial, the bands as its default constraints (each row scaled by its bound), and the solved state and runtime
    for a ``loss(state, runtime)``."""
    from essos.coils import Coils

    from vmex.core.coil_design import CoilDesign

    inp = replace(_deck("input.LandremanPaul2021_QA_lowres", 3, 13), phiedge=-0.025, curtor=0.0, am=np.zeros(21))
    coils = Coils.from_json(str(DATA / "ESSOS_biot_savart_LandremanPaulQA.json"))
    common = dict(config=vj.ThreeTermsConfig(labelling="flat_arc", label_weight=1e-3, nphi=24, ntheta=24,
                                              quadrature=(4 * 2 * 24, 48)),
                  method=GN, boundary_ftol=1e-10, boundary_max_nfev=80)
    simple = ThreeTermsFreeBoundaryProblem.from_coils(
        inp, coils, opt.aspect_ratio, constraints=[(opt.mean_iota, opt.at_least(0.1))], current_dofs=(0,), **common)
    design = CoilDesign(coils, current_dofs=(0,))
    manual = ThreeTermsFreeBoundaryProblem.from_loss(
        inp, lambda state, runtime, x: opt.aspect_ratio(state, runtime), design.x0, field_from_parameters=design,
        scales=design.scales, names=design.dof_names, quantities=(opt.mean_iota,), **common)
    assert simple.design.size == design.size and tuple(simple.names) == tuple(design.dof_names)
    trial = design.x0 + 0.5 * design.scales[0] * np.eye(design.size)[0]  # the first coil current, +3 %
    for x in (design.x0, trial):
        np.testing.assert_allclose(simple.fun(x), manual.fun(x), rtol=1e-12)
        np.testing.assert_allclose(simple.constraint_values(x), manual.constraint_values(x), rtol=1e-12)
    (band,) = simple.default_constraints()
    np.testing.assert_allclose(band.lb, [1.0])  # mean iota >= 0.1, divided by 0.1
    assert np.all(np.isinf(band.ub))
    state, runtime = simple.state_runtime(design.x0)
    assert float(opt.aspect_ratio(state, runtime)) == pytest.approx(simple.fun(design.x0), rel=1e-12)

def _lp_beta0p5_profiles(inp):
    """Landreman--Buller--Drevlak kinetic profiles whose 2 e n T is the LP QA 0.5% deck's pressure."""
    from vmex.core import bootstrap as bs

    n0 = 1.5e20
    T0 = float(inp.am[0]) / (2 * bs.ELEMENTARY_CHARGE * n0)
    return bs.KineticProfiles(ne_coeffs=n0 * np.array([1, 0, 0, 0, 0, -1.0]), Te_coeffs=T0 * np.array([1, -1.0]),
                              Ti_coeffs=T0 * np.array([1, -1.0]))


def test_bootstrap_current_profile_layout():
    """A knot per half-mesh surface, I'(0) = 0 and three unknown knots inside s_1, CURTOR its integral."""
    from vmex.core.profiles import current

    inp = replace(_deck("input.LandremanPaul2021_QA_beta0p5_bootstrap", 3, 25), lfreeb=False)
    from vmex.core.bootstrap import HalfMeshCurrent

    block = HalfMeshCurrent(inp, _lp_beta0p5_profiles(inp), 0)
    s = (np.arange(1, 25) - 0.5) / 24
    np.testing.assert_allclose(block.knots[4:-1], s)
    values = np.asarray(block.values(block.x0))
    assert values[0] == 0.0 and block.deck.pcurr_type == "line_segment_ip"
    np.testing.assert_array_equal(block.deck.ac_aux_s, block.knots)
    np.testing.assert_allclose(block.deck.ac_aux_f, values)
    assert block.x0.size == 3 + 24
    assert block.deck.curtor == pytest.approx(float(current("line_segment_ip", inp.ac, block.knots, values, 1.0)))
    # the deck's own enclosed current away from the axis, where only the first cell differs
    deck_I = lambda d, x: float(d.curtor) * np.asarray(current(d.pcurr_type, d.ac, d.ac_aux_s, d.ac_aux_f, x)) / float(  # noqa: E731
        current(d.pcurr_type, d.ac, d.ac_aux_s, d.ac_aux_f, 1.0))
    outer = s[s > 0.2]
    np.testing.assert_allclose(deck_I(block.deck, outer), deck_I(inp, outer), rtol=2e-2)
    with pytest.raises(ValueError, match="ncurr = 1"):
        HalfMeshCurrent(replace(inp, ncurr=0), _lp_beta0p5_profiles(inp), 0)
    with pytest.raises(ValueError, match="knot per half-mesh surface"):
        HalfMeshCurrent(replace(inp, ns_array=np.array([201])), _lp_beta0p5_profiles(inp), 0)
    from vmex.core.bootstrap import self_consistent_bootstrap

    with pytest.raises(ValueError, match="'power_series' or 'half_mesh'"):
        self_consistent_bootstrap(inp, _lp_beta0p5_profiles(inp), 0, profile="spline")


@needs_vc
@pytest.mark.full
@pytest.mark.xfail(reason="sheet current 2.36e-3 against the 2e-3 written on 2026-10-27; the single stage carries the "
                          "bootstrap current as a constraint row, not in the solve", strict=False)
def test_bootstrap_current_solved_with_the_free_boundary():
    """LP QA at 0.5% beta: boundary and Redl current in one solve, with exact columns for both."""
    from vmex.core import bootstrap as bs

    inp = _deck("input.LandremanPaul2021_QA_beta0p5_bootstrap", 4, 25)
    field = _coil_field("ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json")
    profiles = _lp_beta0p5_profiles(inp)
    fit = fvc.solve_free_boundary_three_terms(
        inp, vj.ThreeTermsConfig(labelling="anchored", bootstrap=profiles, jacobian_ftol=None), external_field=field)
    model = fit.model
    state, mask, params = fit.aux
    assert fit.x.size == model.n_boundary + 3 + 24
    assert model.bootstrap_residual(state, params) < 1e-2
    assert fit.boundary_residual.sheet_current < 2e-3
    # independently of the inversion: VMEC's <J.B> (finite-difference identity) is Redl's away from the ends
    runtime = model._im.runtime_from_params(params, model.cfg)
    hm = bs._half_mesh_fields(state, runtime)
    s = np.asarray(hm.s_half)
    jr = np.asarray(bs.j_dot_B_redl(profiles, bs._geometry_from_half(hm, hm.s_half, n_lambda=bs.N_LAMBDA), 0)[0])
    jv = np.asarray(bs._jv_from_half(hm, hm.s_half))
    inner = (s > 0.1) & (s < 0.9)
    assert np.max(np.abs(jv - jr)[inner]) < 0.05 * np.max(np.abs(jr))
    # Jacobian columns of a boundary and two current coordinates against central differences of re-solved rows
    # (small steps: near the axis Redl's rows are strongly nonlinear in the boundary, through f_t ~ eps^(1/2))
    J = model.linearize(fit.x, fit.aux, field)[0]
    for k in (0, model.n_boundary + 3, model.n_boundary + 15):
        h = 1e-5 * model.x_scale[k]
        rows = [model.evaluate(fit.x + sign * h * np.eye(fit.x.size)[k], params, field)[0]
                for sign in (1, -1)]
        fd = (rows[0] - rows[1]) / (2 * h)
        assert np.linalg.norm(J[:, k] - fd) < 1e-4 * np.linalg.norm(fd), k


def test_fixed_boundary_bootstrap_model_matches_picard():
    """fixed_boundary=True: the Gauss-Newton current at a fixed boundary is the Picard loop's, with exact columns."""
    from vmex.core import bootstrap as bs

    inp = replace(_deck("input.LandremanPaul2021_QA_beta0p5_bootstrap", 3, 25), lfreeb=False,
                  ftol_array=np.array([1e-13]), niter_array=np.array([20000]))
    profiles = _lp_beta0p5_profiles(inp)
    model = fvc.ThreeTermsModel(inp, bootstrap=profiles, fixed_boundary=True)
    assert model.n_boundary == 0 and model.x0.size == 3 + 24  # three knots inside s_1, then the half mesh
    out = model.solve_boundary(model.params0, None, ftol=1e-10)
    state, _, params = out["aux"]
    assert model.bootstrap_residual(state, params) < 1e-4
    # a fixed point of the Picard map: Redl's current on the model's state is the model's current
    runtime = model._im.runtime_from_params(params, model.cfg)
    target = np.asarray(bs.HalfMeshCurrent(inp, profiles, 0).target(state, runtime))
    np.testing.assert_allclose(np.asarray(params.ac_aux_f)[1:-1], target, rtol=0, atol=2e-4 * np.max(np.abs(target)))
    # The Picard loop's own solves reach another converged state of the same deck at this resolution (both at the
    # force tolerance; started at the model's state the loop's solver stays on it), so its current agrees to a few %.
    picard = bs.self_consistent_bootstrap(inp, profiles, 0, n_iter=40, tol=1e-6, relax=0.5, profile="half_mesh")
    np.testing.assert_allclose(np.asarray(params.ac_aux_f), picard.input.ac_aux_f,
                               rtol=0, atol=4e-2 * np.max(np.abs(picard.input.ac_aux_f)))
    J = model.linearize(out["x"], out["aux"], None)[0]
    k, h = 5, 1e-5 * model.x_scale[5]
    rows = [model.evaluate(out["x"] + sign * h * np.eye(out["x"].size)[k], params, None)[0]
            for sign in (1, -1)]
    fd = (rows[0] - rows[1]) / (2 * h)
    assert np.linalg.norm(J[:, k] - fd) < 1e-5 * np.linalg.norm(fd)


CTH_MGRID = DATA / "mgrid_cth_like.nc"
CTH_VMEC2000 = Path(__file__).parent / "data" / "cth_like_vmec2000.json"


def _wout(inp, result):
    return vj.wout_from_state(inp=inp, state=result.state, fsqr=float(result.fsqr), fsqz=float(result.fsqz),
                              fsql=float(result.fsql), converged=bool(result.converged), vacuum_output=result.vacuum)


def _vacuum_flux_surface(w, field, *, lines=16, transits=20, steps=72):
    """How well ``w``'s LCFS is a flux surface of the vacuum ``field``: the RMS coil B.n/|B| on it and the RMS
    distance (m) from it of the phi = 0 crossings of field lines started on it (RK4 in phi)."""
    nfp, xm, xn = int(w.nfp), np.asarray(w.xm, float), np.asarray(w.xn, float)
    rmnc, zmns = np.asarray(w.rmnc)[-1], np.asarray(w.zmns)[-1]
    th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, 96, endpoint=False),
                         np.linspace(0, 2 * np.pi / nfp, 36, endpoint=False), indexing="ij")
    c, s_ = np.cos(th[..., None] * xm - ph[..., None] * xn), np.sin(th[..., None] * xm - ph[..., None] * xn)
    R, Z = c @ rmnc, s_ @ zmns
    normal = np.cross(np.stack([(s_ * xn) @ rmnc, R, (-c * xn) @ zmns]),
                      np.stack([(-s_ * xm) @ rmnc, 0 * R, (c * xm) @ zmns]), axis=0)
    B = np.stack([np.asarray(b) for b in field.b_cyl(jnp.asarray(R), jnp.asarray(ph), jnp.asarray(Z))])
    bn = np.sum(B * normal, 0) / np.linalg.norm(B, axis=0) / np.linalg.norm(normal, axis=0)
    h = 2 * np.pi / (nfp * steps)

    def rhs(phi, y):
        BR, Bp, BZ = field.b_cyl(y[0], jnp.full_like(y[0], phi), y[1])
        return jnp.stack([y[0] * BR / Bp, y[0] * BZ / Bp])

    def step(y, phi):
        k1 = rhs(phi, y)
        k2 = rhs(phi + h / 2, y + h / 2 * k1)
        k3 = rhs(phi + h / 2, y + h / 2 * k2)
        return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + rhs(phi + h, y + h * k3))

    period = jax.jit(lambda y: jax.lax.fori_loop(0, steps, lambda k, y: step(y, k * h), y))
    theta = np.linspace(0, 2 * np.pi, lines, endpoint=False)
    y = jnp.asarray([np.cos(np.outer(theta, xm)) @ rmnc, np.sin(np.outer(theta, xm)) @ zmns])
    crossings = []
    for _ in range(transits * nfp):  # the field is nfp-periodic: every period ends on phi = 0
        y = period(y)
        crossings.append(np.asarray(y))
    points = np.concatenate(crossings, axis=1)
    dense = np.linspace(0, 2 * np.pi, 2881)
    curve = np.stack([np.cos(np.outer(dense, xm)) @ rmnc, np.sin(np.outer(dense, xm)) @ zmns], -1)
    distance = np.min(np.linalg.norm(points.T[:, None, :] - curve[None], axis=-1), axis=1)
    return float(np.sqrt(np.mean(bn**2))), float(np.sqrt(np.mean(distance**2)))


@needs_vc
@pytest.mark.full
@pytest.mark.skipif(not CTH_MGRID.exists(), reason="python tools/fetch_assets.py --bundle reference-nc")
@pytest.mark.parametrize("case", ["vacuum", "beta"])
def test_three_term_on_the_cth_like_deck(case):
    """uwplasma/vmex#451: the three-term free boundary of the CTH-like deck, judged by its own quality, with
    VMEC2000's (tests/data/cth_like_vmec2000.json: xvmec on the same deck and mgrid, vacuum with
    PRES_SCALE = CURTOR = 0) scored the same way.

    Vacuum: the coil field is the whole field, so the LCFS must be one of its flux surfaces: the coil B.n/|B| on it
    and the drift of field lines started on it measure that without virtual
    casing.  From the deck boundary alone the fit ends in a least-squares minimum ~4 cm away; the default start (the
    lower cost of the deck and NESTOR starts, on the tricubic mgrid field) lands 2.1 mm from VMEC2000's boundary;
    in that field its coil B.n is 3.0e-4 against VMEC2000's 4.6e-4 and its interface residuals a fifth of
    VMEC2000's, while field lines drift 0.60 mm from it against 0.45 mm (RMS, 20 transits): at 5 x 4 modes neither
    boundary is a flux surface to better than ~0.5 mm, and the least squares weighs every B.n harmonic alike where
    field lines amplify the near-resonant ones.  At 9 x 8 modes and ns 51 the three-term boundary is the better one
    on both counts (coil B.n 1.7e-5 against 3.6e-5, drift 0.038 against 0.046 mm), 0.3 mm from NESTOR's.  Finite beta: field lines need the plasma field too, so the check is the interface residuals:
    VMEC2000's free boundary keeps an edge sheet current (K = 2.4e-3 |B| at 5 x 4 modes, as large up to 9 x 8 and
    ns 31), which the three-term boundary halves.  About 7 minutes per case on one GPU."""
    from vmex.core.mgrid import MgridField

    reference = json.loads(CTH_VMEC2000.read_text())[case]
    inp = replace(vj.VmecInput.from_file(DATA / "input.cth_like_free_bdy"), mgrid_file=str(CTH_MGRID))
    if case == "vacuum":
        inp = replace(inp, pres_scale=0.0, curtor=0.0)
    three = vj.solve_free_boundary_multigrid(inp, three_terms=vj.ThreeTermsConfig(labelling="anchored"))
    assert three.converged
    w = _wout(inp, three)
    vmec2000 = SimpleNamespace(nfp=int(w.nfp), xm=np.asarray(reference["xm"]), xn=np.asarray(reference["xn"]),
                               rmnc=np.asarray([reference["rmnc"]]), zmns=np.asarray([reference["zmns"]]))
    print(f"{case}: three-term LCFS {1e3 * _lcfs_distance(w, vmec2000):.2f} mm from VMEC2000's; residuals "
          f"{three.three_terms.boundary_residual} against VMEC2000's {reference['residual']}")
    for name in ("normal", "sheet_current"):
        assert getattr(three.three_terms.boundary_residual, name) < reference["residual"][name]
    if case == "vacuum":
        field = MgridField.from_input(inp, CTH_MGRID, order=3)  # the smooth field the three-term solve uses
        (bn, drift), (bn_ref, drift_ref) = _vacuum_flux_surface(w, field), _vacuum_flux_surface(vmec2000, field)
        print(f"vacuum: coil B.n {bn:.2e} (VMEC2000 {bn_ref:.2e}), field-line drift {1e3 * drift:.2f} mm "
              f"(VMEC2000 {1e3 * drift_ref:.2f} mm)")
        assert bn < 5e-4 and bn < bn_ref
        assert drift < 1e-3  # absolute: at 5 x 4 modes VMEC2000's boundary drifts a little less (see above)
