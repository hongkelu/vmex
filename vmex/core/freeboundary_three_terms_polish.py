"""The hybrid polish of a three-term trial, and the cold fit in rounds of Levenberg-Marquardt steps.

Polish (``polish="hybrid"`` of :class:`~vmex.core.freeboundary_three_terms_problem.ThreeTermsMethod`)
    Every trial's warm fit is polished before its values are used.  The Gauss-Newton polish takes a fresh exact
    Jacobian each round (one virtual-casing tangent per boundary coordinate: 40 s at 8 x 8 modes, 77 s at 12 x 12,
    155 s at 16 x 16) and crawls along the fit's flat valley.  The hybrid polish instead takes preconditioned LSQR
    rounds on the exact Jacobian *products* (one tangent solve and push for ``J v``, one reverse pass for
    ``J^T u``), preconditioned by the SVD of the last exact Jacobian (the previous accepted point's, so free; the
    first point takes one), and one exact Jacobian at the polished point, which the gradient needs anyway:

    1. Each round builds a Golub-Kahan basis (full reorthogonalization) of the preconditioned least squares, at most
       ``hybrid_krylov_iterations`` vectors, ended early once two iterations in a row each lower the residual by
       less than ``hybrid_krylov_stop`` (after ``hybrid_krylov_min``), and takes its least-squares step, halved up to
       three times.  A step is taken only if it gains what every step of the fit must, ``1 - LM_SLOW_COST`` (2 %):
       a round that takes any decrease creeps along the valley, a little further at each re-evaluation, and the
       values then jump at zero design step (Mercier -0.03 to -0.83 at steps 1e-2 to 1e-12 in one run); with the
       threshold the polish ends at a point it does not move from.
    2. The polish ends when the boundary error ``(B.n, p, K)`` changed by less than the gate (relative) in
       ``gate_rounds`` rounds in a row, each round's own linear model also expecting less than the gate (an early
       Krylov stop or a stale preconditioner is not a settled point), or when a round takes no step.  A round with
       no step on the previous point's preconditioner is retried once on this point's own exact Jacobian; a polish
       whose cost fell below ``hybrid_refresh`` of where its preconditioner was taken is judged again on a fresh one
       (at most ``hybrid_max_refresh`` times): one polish otherwise moved B.n by -40 % and called itself settled.
    3. Finish on the exact Jacobian with up to ``hybrid_finish_rounds`` Levenberg-Marquardt fits (at most
       ``hybrid_finish_nfev`` evaluations each) stopping on the trials' own rule (steps gaining under 2 % stall),
       the Jacobian retaken where one moved the point.  The LSQR rounds settle the strong directions and leave the
       weak ones unresolved; without the finish the next trial's warm fit moved along them and the values jumped at
       zero step (vacuum iota -4.06e-4 at a design step of 4.7e-9 in 59 of 63 tiny trials).  A finish to a tighter
       rule crawls along the valley instead (0.07 % an evaluation), and each re-evaluation crawls on.  With the
       trials' rule the value jump at zero step fell from 4.8e-3 to 6e-9 and trials ran 3.5x faster.

    The label rows are not reset inside the hybrid polish: they are the accepted point's, set again at every
    accepted point.  Its rows are those under the polish's own field, so that with label rows they match the
    products (a solve made before the label rows were set has fewer rows).

Cold fit (``cold_fit="lm_rounds"``)
    The fit without a Jacobian (the seed's) as rounds of Levenberg-Marquardt steps on one fresh Jacobian each,
    instead of SciPy's trust region with a fresh Jacobian at every step: a round ends when its steps stall (the
    Jacobian is stale), the next starts on a fresh Jacobian there.  2-4 times fewer Jacobians.
"""

from __future__ import annotations

import time

import numpy as np

import jax
import jax.numpy as jnp

from . import freeboundary_three_terms as _fb
from .errors import TrialRejectedError
from .printing import emit_flushed


def _bidiag_basis(A, AT, rhs, k, stop=0.0, kmin=10):
    """Golub-Kahan bidiagonalization with full reorthogonalization: ``(W, Q)``, the right basis ``Q`` (n x m) LSQR
    searches and ``W = A Q``.  ``stop`` > 0 ends it once two iterations in a row each lower the least-squares
    residual ``min |W z - rhs|`` by less than that fraction (after ``kmin`` iterations)."""
    u = rhs / np.linalg.norm(rhs)
    nr, last, slow = np.linalg.norm(rhs), np.inf, 0
    v = AT(u)
    v /= np.linalg.norm(v)
    Us, Qs, Ws = [u], [v], []
    for _ in range(k - 1):
        Av = A(v)
        if not np.all(np.isfinite(Av)):  # a failed tangent solve: the basis ends at the last finite product
            if len(Ws) == 0:
                raise FloatingPointError("non-finite Jacobian product")
            return np.column_stack(Ws), np.column_stack(Qs[:len(Ws)])
        Ws.append(Av)
        if stop > 0:
            Wm = np.column_stack(Ws)
            res = np.linalg.norm(Wm @ np.linalg.lstsq(Wm, rhs, rcond=1e-12)[0] - rhs) / nr
            slow = slow + 1 if res > (1.0 - stop) * last else 0
            last = min(last, res)
            if slow >= 2 and len(Ws) >= kmin:  # the least-squares residual has plateaued
                return Wm, np.column_stack(Qs)
        u = Av - sum((w @ Av) * w for w in Us)
        u /= np.linalg.norm(u)
        Us.append(u)
        v = AT(u)
        v = v - sum((q @ v) * q for q in Qs)
        nv = np.linalg.norm(v)
        if nv < 1e-14:
            break
        v = v / nv
        Qs.append(v)
    Ws.append(A(Qs[-1]))
    return np.column_stack(Ws[:len(Qs)]), np.column_stack(Qs)


def _products(problem, x, sol):
    """``(JV, JTU)``: the exact Jacobian products at the solution's equilibrium, batched over columns: ``J V``
    (rows x m) and ``J^T U`` (boundary part, n_fit x m)."""
    model, xj = problem.model, jnp.asarray(x)
    state, mask, params = sol["aux"]
    b = np.asarray(sol["x"], dtype=float)
    n_fit = model.x0.size
    field = problem.field(xj)
    group = jax.tree.map(lambda a: a[:n_fit], model.boundary_directions(params, b))
    bands = model.exact_bands(params, state, mask)
    im, cfg = model._im, model.cfg
    if im._large_bands(cfg.resolution.ns, len(im._active_state_fields(cfg)) * int(mask.R_cos.shape[1]),
                       state.R_cos.dtype):
        return _host_band_products(problem, x, sol, group, bands, field, n_fit)
    if getattr(problem, "_hybrid_pullback", None) is None:
        problem._hybrid_pullback = jax.jit(lambda st, mk, p, cot, fld, bd: model.pullback(
            model.rows, st, mk, p, cot, fld, bands=bd))

    def JV(V):
        d = jax.tree.map(lambda a: jnp.tensordot(jnp.asarray(V.T), a, axes=1), group)
        dz = model._tangents(params, state, mask, d, bands)
        return np.asarray(model._push_rows(state, mask, params, dz, d, field)).T

    def JTU(U):
        bar = problem._hybrid_pullback(state, mask, params, jnp.asarray(U.T), field, bands)
        gb, _ = problem._coordinates(params, jnp.asarray(b), xj, bar)
        return np.asarray(gb).T[:n_fit]
    return JV, JTU


def _host_band_products(problem, x, sol, group, bands, field, n_fit):
    """``(JV, JTU)`` of :func:`_products` for a system whose factorization and the rows' tangent or reverse pass do
    not fit the GPU together (20 x 20 on 101 surfaces with a 64-point interface grid: an 11 GiB factorization).
    The factorization waits in host memory and is on the device only for each product's linear solve; the rows'
    pushes and reverse passes run without it (``model.pullback_rows`` then ``model.pullback_adjoint``)."""
    model, xj = problem.model, jnp.asarray(x)
    state, mask, params = sol["aux"]
    b = np.asarray(sol["x"], dtype=float)
    device = jax.tree.leaves(state)[0].sharding
    host = jax.device_get(bands)
    del bands
    model._im._LAST_BANDS.pop(model.cfg, None)  # its device copy: the next evaluation refactors anyway
    if getattr(problem, "_host_band_programs", None) is None:
        problem._host_band_programs = (
            jax.jit(lambda st, p, cot, fld: model.pullback_rows(model.rows, st, p, cot, fld)),
            jax.jit(model.pullback_adjoint))
    rows_back, adjoint = problem._host_band_programs

    def on_device(fn):
        resident = jax.device_put(host, device)
        try:
            return jax.block_until_ready(fn(resident))
        finally:
            del resident

    def JV(V):
        d = jax.tree.map(lambda a: jnp.tensordot(jnp.asarray(V.T), a, axes=1), group)
        dz = on_device(lambda bd: model._tangents(params, state, mask, d, bd))
        return np.asarray(model._fitting_push(state, mask, params, dz, d, field)).T

    def JTU(U):
        state_bars, params_bars = jax.block_until_ready(rows_back(state, params, jnp.asarray(U.T), field))
        bar = on_device(lambda bd: adjoint(state, mask, params, state_bars, params_bars, bd))
        gb, _ = problem._coordinates(params, jnp.asarray(b), xj, bar)
        return np.asarray(gb).T[:n_fit]
    return JV, JTU


def exact_jacobian(problem, x, sol):
    """The exact Jacobian at the solution, ``sol`` updated to its state, rows and values; kept as the next polish's
    preconditioner."""
    model, xj = problem.model, jnp.asarray(x)
    field = problem.field(xj)
    extra = problem._plasma_directions(sol["params"], xj) if problem._plasma.size else None
    try:
        J, _, _, aux = model.linearize(sol["x"], sol["aux"], field, extra=extra)
    except RuntimeError as error:
        raise TrialRejectedError(str(error)) from error
    state, mask, params = aux
    sol.update(aux=aux, state=state, mask=mask, params=params, rows=np.asarray(model._rows(state, params, field)),
               values=np.asarray(problem._rows(state, params, xj)))
    problem.stats["linearizations"] += 1
    sol["J"] = problem._last_exact_jacobian = np.asarray(J)
    return sol["J"]


def hybrid_polish(problem, x, sol):
    """``sol`` polished (module docstring) and its exact Jacobian, cached in ``sol["J"]``."""
    if "J" in sol:
        return sol["J"]
    t0 = time.time()
    method, model, xj = problem.method, problem.model, jnp.asarray(x)
    n_fit = model.x0.size
    params, field = problem._params_at(xj), problem.field(xj)
    D = np.asarray(model.x_scale[:n_fit], dtype=float)
    gate, need = problem._gate, method.gate_rounds

    def error(aux):
        res = model.boundary_residual(aux[0], aux[2], field)
        return np.array([res.normal, res.pressure, res.sheet_current])

    e0 = error(sol["aux"])
    e_start = e0.copy()
    r = np.asarray(model._rows(sol["aux"][0], sol["aux"][2], field), dtype=float)  # under this polish's field
    sol["rows"] = r
    J_prev = problem._last_exact_jacobian
    if J_prev is None or J_prev.shape[0] != r.size:  # the first point (or new rows): one exact Jacobian here
        J_prev = exact_jacobian(problem, x, sol)
        sol.pop("J", None)  # the polish's own is taken at its end
        r, e0 = np.asarray(sol["rows"], dtype=float), error(sol["aux"])
    krylov, unmet, quiet, n, why = 0, 0, 0, 0, "capped"
    refresh, rebuilt, refreshes, c_prec, fresh_here = False, True, 0, 0.5 * r @ r, False
    JV = JTU = A = AT = None
    for n in range(1, method.hybrid_rounds + 1):
        # the last round's products hold its point's block factorization (``_products``): dropped before this
        # round factors its own, or two factorizations are alive at once (16 x 16 on 151 surfaces: 2 x 9 GiB)
        JV = JTU = A = AT = None
        if refresh:  # far from where the preconditioner was taken, or no step on it: this point's own Jacobian
            J_prev = exact_jacobian(problem, x, sol)
            sol.pop("J", None)
            r, e0 = np.asarray(sol["rows"], dtype=float), error(sol["aux"])
            refreshes, refresh, quiet, unmet, rebuilt, fresh_here = refreshes + 1, False, 0, 0, True, True
            problem._count("polish_preconditioner_refreshes")
        if rebuilt:
            rebuilt, c_prec = False, 0.5 * r @ r
            _, S, Vt = np.linalg.svd(np.asarray(J_prev)[:, :n_fit] * D[None, :], full_matrices=False)
            keep = S > method.hybrid_svd_cut * S[0]
            S, V = S[keep], Vt[keep].T
        JV, JTU = _products(problem, x, sol)
        A = lambda y: JV((D * (V @ (np.ravel(y) / S)))[:, None])[:, 0]  # noqa: E731
        AT = lambda u: (V.T @ (D * JTU(np.ravel(u)[:, None])[:, 0])) / S  # noqa: E731
        try:
            Wk, Qk = _bidiag_basis(A, AT, -r, method.hybrid_krylov_iterations, stop=method.hybrid_krylov_stop,
                                   kmin=method.hybrid_krylov_min)
            zk = np.linalg.lstsq(Wk, -r, rcond=1e-12)[0]
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            # the point keeps what the rounds so far reached (and gets its exact Jacobian below)
            problem._log(f"[polish] round {n}: {exc}; the polish ends here")
            problem._count("polish_linalg_failures")
            why, n = "linear algebra failed", n - 1
            break
        JV = JTU = A = AT = None  # the step is known: its trials' refinements need the room (20 x 20: 11 GiB)
        krylov += Qk.shape[1]
        gain = 1.0 - np.linalg.norm(Wk @ zk + r) / max(np.linalg.norm(r), 1e-300)  # the round's model's expectation
        step = D * (V @ ((Qk @ zk) / S))
        b0, c0, moved = np.asarray(sol["x"], dtype=float), 0.5 * r @ r, False
        for halving in range(4):
            trial = b0.copy()
            trial[:n_fit] += step * 0.5 ** halving
            got = model.evaluate(trial, params, field)
            problem.stats["boundary_evaluations"] += 1
            if got is not None and 0.5 * np.sum(np.asarray(got[0]) ** 2) < _fb.LM_SLOW_COST * c0:
                state, mask, prm = got[1]
                sol.update(x=trial, aux=got[1], state=state, mask=mask, params=prm, rows=np.asarray(got[0]))
                r, moved, fresh_here = np.asarray(got[0], dtype=float), True, False
                break
        if not moved:
            if refreshes == 0 and n < method.hybrid_rounds:
                refresh = True  # no step on the previous point's Jacobian: once more on this point's own
                continue
            why, n = "no step", n - 1
            break
        e1 = error(sol["aux"])
        small = np.all(np.abs(e1 - e0) <= gate * e0)
        unmet = unmet + 1 if small and gain > gate else 0  # the model's gain not delivered: 3 in a row end it
        quiet = quiet + 1 if small and (gain <= gate or unmet >= 3) else 0
        e0 = e1
        problem._count("polish_rounds")
        stale = refreshes < method.hybrid_max_refresh and 0.5 * r @ r < method.hybrid_refresh * c_prec
        if stale and (quiet >= need or 0.5 * r @ r < method.hybrid_refresh ** 2 * c_prec):
            refresh = True  # settled on a stale preconditioner, or moved very far: judge again on a fresh one
            continue
        if quiet >= need:
            why = "boundary error settled"
            break
    JV = JTU = A = AT = None  # the last round's factorization, before the exact Jacobian factors its own
    t1 = time.time()
    if fresh_here:  # the last refresh was taken at this very point: it is the point's exact Jacobian
        state, mask, prm = sol["aux"]
        sol.update(state=state, mask=mask, params=prm, rows=np.asarray(model._rows(state, prm, field)),
                   values=np.asarray(problem._rows(state, prm, xj)), J=np.asarray(J_prev))
        J = sol["J"]
    else:
        J = exact_jacobian(problem, x, sol)
    finished = 0
    tol = min(method.polish_tol, problem.boundary_ftol)
    for _ in range(method.hybrid_finish_rounds):
        b0 = np.asarray(sol["x"], dtype=float)
        c0 = 0.5 * float(np.sum(np.asarray(sol["rows"], dtype=float) ** 2))
        try:
            done = model.solve_boundary(params, field, x0=b0, jacobian=J[:, :n_fit], ftol=tol,
                                        max_nfev=method.hybrid_finish_nfev, slow_cost=_fb.LM_SLOW_COST)
        except Exception as exc:  # noqa: BLE001 (a failed finishing round keeps the polished point)
            problem._log(f"[polish] finishing round failed: {str(exc)[:120]}")
            break
        problem.stats["boundary_evaluations"] += done["nfev"]
        if np.array_equal(done["x"], b0) or 0.5 * float(np.sum(np.asarray(done["rows"]) ** 2)) >= c0:
            break
        sol.update(x=done["x"], aux=done["aux"], rows=np.asarray(done["rows"]))
        J = exact_jacobian(problem, x, sol)
        finished += 1
    problem._count("polish_finish_rounds", finished)
    sol["polish_end"] = why  # "boundary error settled" / "no step" (converged), "capped" / "linear algebra failed"
    e1 = error(sol["aux"])
    problem._log(f"[polish] hybrid: {n} LSQR rounds ({why}, {krylov} Krylov iterations, {refreshes} preconditioner "
                 f"refreshes, {finished} finishing), {t1 - t0:.0f} s, exact Jacobians {time.time() - t1:.0f} s; "
                 f"B.n/p/K {e_start[0]:.4e} {e_start[1]:.4e} {e_start[2]:.4e} -> "
                 f"{e1[0]:.4e} {e1[1]:.4e} {e1[2]:.4e}")
    return J


def cold_fit_in_rounds(model, params, field, *, x0=None, ftol=1e-4, jacobian_ftol=1e-2, max_nfev=60,
                       slow_cost=None, rounds=40, verbose=False, emit=emit_flushed, log=None, refresh_gain=None,
                       carry="last", geodesic=None, values_converged=None):
    """The cold fit of ``model`` (no Jacobian given) as rounds of Levenberg-Marquardt steps (module docstring).

    At most ``rounds`` fresh Jacobians; the fit ends at ``jacobian_ftol`` (a round that converged) or when a round takes
    no step, then reused-Jacobian steps go on to ``ftol`` on the last Jacobian (fresh where the last round moved).
    ``refresh_gain``, ``carry`` and ``geodesic`` go to every round (:func:`_levenberg_marquardt`; off and ``"last"`` by
    default); a round ended by ``refresh_gain`` is not a converged one. ``values_converged(x, rows, aux)``, called after
    every round that moved, ends the fit there when it returns true (no final Jacobian or finishing steps); the reason
    is the string it returns (e.g. ``"values converged at 1e-03"``), or ``"values converged"``, and is not the cost's
    convergence. ``verbose`` reports every Levenberg-Marquardt step through
    ``emit``; ``log``, if given, receives the fit's one-line summary (``[cold fit] ...``). Returns
    :meth:`~vmex.core.freeboundary_three_terms.ThreeTermsModel.solve_boundary`'s dictionary."""
    t0 = time.time()
    slow_cost = _fb.LM_SLOW_COST if slow_cost is None else slow_cost
    x = np.asarray(model.x0 if x0 is None else x0, dtype=float)
    first = model.evaluate(x, params, field)
    if first is None:
        raise RuntimeError("the cold-fit start has no certified equilibrium")
    r, aux = first
    nfev, njev, moved, J = 1, 0, False, None
    for _ in range(rounds):
        J, _, _, aux = model.linearize(x, aux, field)
        njev += 1
        out = _fb._levenberg_marquardt(lambda z: model.evaluate(z, params, field), x, r, aux, J,
                                       ftol=max(ftol, jacobian_ftol), max_nfev=max_nfev, verbose=verbose, emit=emit,
                                       radius=model._radius, fresh=True, slow_cost=slow_cost,
                                       refresh_gain=refresh_gain, carry=carry, geodesic=geodesic)
        model._radius = out["radius"]
        nfev += out["nfev"] - 1
        moved = not np.array_equal(out["x"], x)
        x, r, aux = np.asarray(out["x"], dtype=float), out["rows"], out["aux"]
        if out["converged"] or not moved:
            break
        hit = values_converged(x, r, aux) if values_converged is not None else False
        if hit:  # no final Jacobian, no finishing steps; a string names the tolerance the values converged at
            reason = hit if isinstance(hit, str) else "values converged"
            if log is not None:
                log(f"[cold fit] {njev} Jacobians, {nfev} evaluations, {time.time() - t0:.0f} s, cost "
                    f"{0.5 * r @ r:.6e}: {reason}")
            return dict(out, x=x, rows=r, aux=aux, jacobian=J, nfev=nfev, njev=njev, converged=False, reason=reason)
    if moved:
        J = model.linearize(x, aux, field)[0]
        njev += 1
    fine = _fb._levenberg_marquardt(lambda z: model.evaluate(z, params, field), x, r, aux, J, ftol=ftol,
                                    max_nfev=max_nfev, verbose=verbose, emit=emit, radius=model._radius,
                                    slow_cost=slow_cost,
                                    geodesic=geodesic)
    model._radius = fine["radius"]
    if log is not None:
        log(f"[cold fit] {njev} Jacobians, {nfev + fine['nfev'] - 1} evaluations, {time.time() - t0:.0f} s, cost "
            f"{0.5 * fine['rows'] @ fine['rows']:.6e}")
    return dict(fine, jacobian=J, nfev=nfev + fine["nfev"] - 1, njev=njev)
