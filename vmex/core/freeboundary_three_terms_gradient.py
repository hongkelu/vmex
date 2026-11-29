"""The exact design gradient of the converged three-term boundary fit, with the fit's curvature on its weak subspace.

A trial of :class:`~vmex.core.freeboundary_three_terms_problem.ThreeTermsFreeBoundaryProblem` is its boundary fit
polished to its root, a function of the design alone.  Its design gradient by the implicit function theorem of the
fit's stationarity ``F(b, x) = J^T r = 0`` is

    dh/dx = h_x - mu^T F_x,   H mu = h_b,   H = J^T J + S,   S = sum_i r_i Hess_b r_i,
    F_x = J^T r_x + M_x,      M_x = sum_i r_i d^2 r_i / db dx.

The Gauss-Newton gradient (the problem's ``gradient="gauss_newton"``) drops ``S`` and ``M_x``.  The fit is a
large-residual least squares (the full Hessian of its cost is 0.2-1.8 times ``J^T J`` along its eigenvectors), and
along its weak, mostly tangential directions ``S`` and ``M_x`` are not small against ``J^T J``: the Gauss-Newton
gradient missed gate-converged trials by 3.6 % (mpol 3) to 14.6 % (mpol 5) in the iota row of a small QA case, the
gradient here by 0.03-0.2 %.  At production designs (8 x 8 modes, X-point, QA, QH) it agrees with central differences
of gate-converged trials to 1e-8 or better in the objective.

Both terms are measured on the weak subspace ``W`` of the fit: the right singular vectors of the column-scaled
boundary Jacobian below ``tau`` of the largest (at most ``kmax``), each scaled to unit length in the ESS-scaled norm.
Along every direction ``w``, with ``rbar`` the fit's rows held fixed,

- ``S w = d/de [J(b + e w)^T rbar]`` and ``w^T M_x = d/de [d/dx (rbar . r(b + e w, x))]``

by central differences of one reverse pass of ``rbar . r`` each, at the states of ``b +- eps w``: with
``predicted_probes`` the first-order states of the fit's own linearization (no equilibrium solve), else solved.  A
fixed absolute probe step on small high-mode coefficients made the curvature wrong; the ESS-relative step does not.
Then ``S ~ P S + S P - P S P`` and ``M_x ~ P M_x`` (``P = W W^+``).  The curvature changes slowly along an
optimization: it is measured at every ``curvature_every``-th gradient point and reused in between.

The same linear algebra gives the next trials their start, the exact first-order boundary change
``db = -H^-1 (J^T dr + P M_x dx)`` (Gauss-Newton starts took 21-31 polish rounds a trial at mpol 5, these 1-5), and
each value's valley noise: how far it can move over the boundaries the polish's boundary-error gate cannot tell from
this root, ``sqrt(4 gate cost G_i |H|^-1 G_i^T)``.  ``|H|`` is ``H`` with its eigenvalues' magnitudes: along a
direction of negative curvature the cost changes by ``|lambda| t^2 / 2`` just the same.  (With ``H^-1`` itself the
quadratic form went negative wherever such a direction dominated it, and the noise of the objective and 8 of 12 rows
clipped to 0 in a long tokamak-start run.)  The gate in that bound is the nominal one (the polish may stop anywhere
within it), but the fit is usually much closer to its root: with ``noise_from_fit`` (the default) the measured
distance sets it, the cost a full Newton step on ``|H|`` would still remove, ``delta = g^T |H|^-1 g / 2`` with
``g = J_b^T r`` (gate ``delta / (2 cost)``, at most the nominal one).  A value then differs from its root's by at most
``sqrt(2 delta G_i |H|^-1 G_i^T)`` (Cauchy-Schwarz in the ``|H|`` metric).  The polish's own stopping tests do not
measure this: it ends when its best step gains under 2 %, and its LSQR gain covers only the 20-30 stiff Krylov
directions.  With the tangential hold, trial values reproduce their linear predictions to 2-3 digits, and the nominal
bound overstated the Mercier rows' noise (0.065-0.079 at 8 x 8).  The trust region's constraint-model test reads the
noise.
"""

from __future__ import annotations

import time

import numpy as np

import jax
import jax.numpy as jnp


def weak_subspace(J_b, scale, tau, kmax):
    """The fit's weak directions: ``(W, sv)``.

    ``W`` (boundary coordinates, one column per direction) are the right singular vectors of the column-scaled
    ``J_b`` below ``tau`` of the largest singular value, the ``kmax`` weakest at most, each of unit length in the
    ESS-scaled norm (``scale``); ``sv`` the scaled singular values."""
    norms = np.linalg.norm(J_b, axis=0)
    norms[norms == 0.0] = 1.0
    _, sv, Vt = np.linalg.svd(J_b / norms, full_matrices=False)
    weak = np.flatnonzero(sv / sv[0] < tau)[-kmax:]
    if weak.size == 0:
        return np.zeros((J_b.shape[1], 0)), sv
    W = np.linalg.qr((Vt[weak] / norms).T)[0]
    return W / np.linalg.norm(W / scale[:, None], axis=0), sv


def curvature_probes(problem, x, b, rbar, W, eps, predicted):
    """``(S W, W^T M_x)`` by central differences of one reverse pass of ``rbar . r`` at the states of ``b +- eps w``.

    ``predicted``: the states are first-order predictions from the model's linearization at ``b`` (when it is the
    current one), otherwise each probe solves its equilibrium.  A probe whose equilibrium fails raises
    ``RuntimeError``.  The model's linearization memo is left as it was."""
    model, xj = problem.model, jnp.asarray(x)
    n_fit, k = model.x0.size, W.shape[1]
    if getattr(problem, "_rows_pullback", None) is None:
        problem._rows_pullback = jax.jit(lambda state, mask, params, cot, field: model.pullback(
            model.rows, state, mask, params, cot, field))
    field, labels, params = problem.field(xj), model._labels, problem._params_at(xj)
    SW, GW = np.zeros((n_fit, k)), np.zeros((k, x.size))
    saved = (model._linearization, model._last_linearize, model._radius)
    try:
        for j in range(k):
            parts = []
            for sign in (1.0, -1.0):
                bj = b + sign * eps * W[:, j]
                if predicted and saved[0] is not None and np.array_equal(saved[0][0], b):
                    x_ref, state0, mask, dz = saved[0]
                    probe_params = model.with_boundary(params, jnp.asarray(bj))
                    state = model._predict(state0, mask, dz, jnp.asarray(bj - x_ref), probe_params)
                else:
                    got = model.evaluate(bj, params, field)
                    if got is None:
                        raise RuntimeError("no equilibrium on a curvature probe")
                    _, (state, mask, probe_params) = got
                bar = problem._rows_pullback(state, mask, probe_params, jnp.asarray(rbar)[None], field)
                gb, gx = map(np.asarray, problem._coordinates(probe_params, jnp.asarray(bj), xj, bar))
                gx = gx[0] + np.asarray(problem._field_vjp(state, probe_params, xj, jnp.asarray(rbar), labels))
                parts.append((gb[0], gx))
            SW[:, j] = (parts[0][0] - parts[1][0]) / (2 * eps)
            GW[j] = (parts[0][1] - parts[1][1]) / (2 * eps)
    finally:
        model._linearization, model._last_linearize, model._radius = saved
    problem._count("curvature_evaluations", 2 * k)
    return SW, GW


def low_rank_hessian(J_b, V, SV):
    """``J^T J + P S + S P - P S P`` (``P = V V^+``, the orthogonal projector on the directions ``V``), with ``S V``
    measured, symmetrized."""
    Vp = np.linalg.pinv(V)
    SP = SV @ Vp
    S = SP + SP.T - V @ (Vp @ SV) @ Vp
    return J_b.T @ J_b + 0.5 * (S + S.T)


def checked_pullback(problem, state, mask, params, xj):
    """Every value row's ``ImplicitParams`` adjoint at ``state``.

    A non-finite adjoint is solved again on a rebuilt factorization, then on the in-program one: a 12 x 12 "large
    system" factorization once gave NaN for the objective and 8 of 11 rows at a point where another run's was
    finite."""
    model = problem.model

    def finite(tree):
        return all(bool(np.all(np.isfinite(np.asarray(leaf)))) for leaf in jax.tree.leaves(tree))

    params_bar = problem._pullback(state, mask, params, xj, model.stored_bands(params, state, mask))
    if finite(params_bar):
        return params_bar
    problem._count("pullback_retries")
    problem._log("[gradient] the values' adjoint is not finite: solved again on a rebuilt factorization")
    params_bar = problem._pullback(state, mask, params, xj, model.stored_bands(params, state, mask))
    if finite(params_bar):
        return params_bar
    problem._log("[gradient] still not finite: solved on the in-program factorization")
    return problem._pullback(state, mask, params, xj, None)


def _assemble(problem, state, params, xj, G_x, J_p, lam):
    """``h_x + G_x - lam^T r_x``: the direct part, the plasma parameters' adjoint part and the residual multipliers'
    field and plasma-parameter terms."""
    gradients = np.asarray(problem._direct(state, params, xj)) + G_x
    gradients -= np.stack([np.asarray(problem._field_vjp(state, params, xj, jnp.asarray(column),
                                                          problem.model._labels)) for column in lam.T])
    gradients[:, problem._plasma] -= lam.T @ J_p
    return gradients


def exact_linearize(problem, x, sol):
    """Every row's design gradient at the polished ``sol`` with the curvature on the fit's weak subspace.

    Sets the problem's anchor (``response`` and ``mixed``: the exact first-order start of the next trials) and its
    last linearization (values, scaled gradients and valley noise) for the trust region.  A non-finite gradient is
    never handed to the optimizer: the culprits are logged and the gradient is taken on the Gauss-Newton Hessian; if
    that is not finite either, ``RuntimeError``."""
    if "gradients" in sol:
        return sol["gradients"]
    t0 = time.time()
    method, model, xj = problem.method, problem.model, jnp.asarray(x)
    n_fit, nb = model.x0.size, model.n_boundary
    J = problem._fit_jacobian(x, sol)
    J_b, J_p = np.asarray(J[:, :n_fit]), np.asarray(J[:, n_fit:])
    state, params = sol["state"], sol["params"]
    params_bar = checked_pullback(problem, state, sol["mask"], params, xj)
    G_b, G_x = map(np.asarray, problem._coordinates(params, jnp.asarray(sol["x"]), xj, params_bar))
    b = np.asarray(sol["x"], dtype=float)
    rbar = np.asarray(sol["rows"], dtype=float)
    W, _ = weak_subspace(J_b[:, :nb], model.x_scale[:nb], method.curvature_tau, method.curvature_kmax)
    W = np.vstack([W, np.zeros((n_fit - nb, W.shape[1]))])  # boundary directions only
    memo, count = problem._curvature_memo, problem._curvature_count
    if memo is not None and count % method.curvature_every and memo[0].shape == W.shape:
        W, SW, GW = memo  # an earlier gradient point's curvature (it changes slowly)
    else:
        SW, GW = curvature_probes(problem, x, b, rbar, W, method.curvature_eps, method.predicted_probes)
        bad = ~(np.all(np.isfinite(SW), axis=0) & np.all(np.isfinite(GW), axis=1))
        if bad.any():  # a probe failed: its direction keeps the Gauss-Newton part only
            problem._log(f"[gradient] {int(bad.sum())} of {W.shape[1]} curvature probes not finite: set to zero")
            SW, GW = SW.copy(), GW.copy()
            SW[:, bad], GW[bad] = 0.0, 0.0
            problem._count("curvature_bad_probes", int(bad.sum()))
        problem._curvature_memo = (W, SW, GW)
    problem._curvature_count = count + 1
    k = W.shape[1]
    H = low_rank_hessian(J_b, W, SW)
    mu = np.linalg.solve(H, G_b.T)  # (n_fit, rows)
    lam = J_b @ mu  # residual-space multipliers of the J^T r_x part
    WtW = W.T @ W
    gradients = _assemble(problem, state, params, xj, G_x, J_p, lam)
    gradients -= np.linalg.solve(WtW, W.T @ mu).T @ GW  # the mixed term on W: mu^T P M_x
    if not np.all(np.isfinite(gradients)):
        # SLSQP stops at once on a NaN ("Inequality constraints incompatible"): name the culprit, then Gauss-Newton
        parts = {"G_b": G_b, "G_x": G_x, "J_b": J_b, "S W": SW, "W^T M_x": GW, "mu": mu}
        problem._log("[gradient] not finite; not finite in: "
                     + (", ".join(name for name, v in parts.items() if not np.all(np.isfinite(v)))
                        or "none of its parts") + "; retried on the Gauss-Newton Hessian")
        problem._count("curvature_nonfinite")
        H = J_b.T @ J_b
        H += 1e-12 * np.trace(H) / n_fit * np.eye(n_fit)
        SW, GW = np.zeros_like(SW), np.zeros_like(GW)
        problem._curvature_memo = None
        mu = np.linalg.solve(H, G_b.T)
        lam = J_b @ mu
        gradients = _assemble(problem, state, params, xj, G_x, J_p, lam)
        if not np.all(np.isfinite(gradients)):
            raise RuntimeError("the design gradient is not finite at an accepted point")
    # trial starts: db = -H^-1 (J^T dr + P M_x dx); the problem's start subtracts response @ dr and mixed @ dx
    response = np.linalg.solve(H, J_b.T)
    mixed = np.linalg.solve(H, W @ np.linalg.solve(WtW, GW)) if method.exact_starts and k else None
    problem._anchor = dict(x=np.asarray(x, dtype=float).copy(), b=sol["x"], J_b=J_b, J_p=J_p, response=response,
                           mixed=mixed, state=state, params=params, cost=0.5 * rbar @ rbar, radius=sol.get("radius"))
    # each value's valley noise on |H| (scaled coordinates)
    D = model.x_scale[:n_fit]
    lam_s, U_s = np.linalg.eigh(D[:, None] * H * D[None, :])
    proj = U_s.T @ (D[:, None] * G_b.T)
    lam_floor = np.maximum(np.abs(lam_s), 1e-15 * np.abs(lam_s).max())
    quad = np.sum(proj ** 2 / lam_floor[:, None], axis=0)
    cost, gate = 0.5 * float(rbar @ rbar), problem._gate
    if method.noise_from_fit and J_b.shape[0] == rbar.size and cost > 0:
        # the fit's measured distance to its root instead of the nominal gate (module docstring)
        gproj = U_s.T @ (D * (J_b.T @ rbar))
        delta = 0.5 * float(np.sum(gproj ** 2 / lam_floor))
        gate = float(min(gate, max(delta / (2.0 * cost), 1e-16)))
    noise = np.sqrt(np.maximum(4.0 * gate * cost * quad, 0.0))
    problem._record_linearization(x, sol, gradients, noise)
    sol["gradients"] = gradients
    sol.pop("J", None)
    problem.stats["curvature_directions"] = k
    problem._log(f"[gradient] exact: {k} weak directions, scaled H smallest/largest "
                 f"{lam_s[0] / lam_s[-1]:.2e}; valley noise: objective {noise[0]:.2e}, rows "
                 + " ".join(f"{n:.1e}" for n in noise[1:])
                 + f" (gate {gate:.1e}, nominal {problem._gate:.0e}); {time.time() - t0:.0f} s")
    return gradients
